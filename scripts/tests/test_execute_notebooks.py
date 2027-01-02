import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
from nbclient import NotebookClient
import nbformat
from PIL import Image
import psutil


REPOSITORY = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/notebook_execution"
TOOLS = ("generate_notebooks.py", "notebook_execution.py", "notebook_kernel.py", "notebook_series.py",
         "notebook_webm.py", "tutorial_catalog.py", "guide_catalog.py")
sys.path.insert(0, str(REPOSITORY))
from scripts.generate_notebooks import build_bundle, catalog_entries
from scripts.guide_catalog import read_effective_catalog
from scripts.notebook_reuse import stage
from scripts.tutorial_catalog import read_catalog
RENDERER = os.environ.get("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")
ATOL = 1e-12
RTOL = 1e-12


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repository = self.root / "repository"
        scripts = self.repository / "scripts"
        scripts.mkdir(parents=True)
        for name in TOOLS:
            shutil.copyfile(REPOSITORY / "scripts" / name, scripts / name)
        self.script = scripts / TOOLS[0]
        self.output = self.root / "published"
        self.generated = self.root / "generated"
        self.bundle = self.output / "tutorial/step-1"
        self.catalog = self.repository / "site/catalog/catalog.json"
        catalog = read_catalog(REPOSITORY)
        by_id = {entry["id"]: entry for entry in catalog["entries"]}
        self.step = self.runnable(by_id["step-1"], "examples/step1/step1.py",
                                  (FIXTURE / "step1.py").read_text())
        self.gallery = self.runnable(by_id["MCMC-Laplace"], "examples/gallery/MCMC-Laplace/driver.py",
                                     '# %% [markdown]\n# # Gallery\n# %% id="value"\nprint(12)\n')
        check = {"cell": "report", "name": "mean_square", "expected": 4.25, "atol": ATOL, "rtol": RTOL}
        self.step["run_profile"].update(
            execution={"args": ["--label", "short run"], "checks": [check]},
            full={"args": ["--label", "full reference"], "checks": [{**check, "expected": 17.0}]},
        )
        self.step["expected_outputs"] = [{"cell": cell, "kind": kind} for cell, kind in
                                         (("result", "text"), ("report", "table"),
                                          ("report", "math"), ("figure", "image"))]
        for name, target in (("measurements.py", "measurements.py"),
                             ("samples.txt", "data/samples.txt")):
            path = f"examples/shared/{name}"
            self.write(path, (FIXTURE / name).read_text())
            self.step["inputs"].append({"path": path, "target": target, "attribution": "Synthetic"})
        self.write_catalog()

    def runnable(self, entry, path, source):
        self.write(path, source)
        return {**entry, "python": path, "status": "implemented", "inputs": [],
                "run_profile": {"command": f"python {Path(path).name}"}, "expected_outputs": []}

    def write(self, name, contents):
        path = self.repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    def write_catalog(self):
        self.write(self.catalog.relative_to(self.repository),
                   json.dumps({"schema_version": 1, "entries": [self.step, self.gallery]}))

    def cli(self, *args, output=None, failure=None):
        env = {**os.environ, "GITHUB_TOKEN": "fixture-must-not-leak", "DISPLAY": ":1",
               "VTK_DEFAULT_OPENGL_WINDOW": RENDERER, "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run(
            [sys.executable, "-B", str(self.script), *args, "--output", str(output or self.output)],
            cwd=self.root, env=env, text=True, capture_output=True, timeout=100,
        )
        self.assertEqual(result.returncode, 1 if failure else 0, result.stdout + result.stderr)
        if failure:
            self.assertIn(failure, result.stderr)
        kernel_path = str(self.script.with_name("notebook_kernel.py"))
        self.assertFalse(any(kernel_path in (p.info["cmdline"] or [])
                             for p in psutil.process_iter(["cmdline"])), "kernel leaked")
        return result

    def inspect_saved(self, notebook):
        outputs = {cell.id: cell.outputs for cell in notebook.cells if cell.cell_type == "code"}
        self.assertIn("short run: 4.25 m²", "".join(o.text for o in outputs["result"]))
        table = next(o.data["text/html"] for o in outputs["report"] if "text/html" in o.data)
        self.assertIn("<caption>Mean square [m²]</caption>", table)
        self.assertIn("<td>4.25</td>", table)
        latex = next(o.data["text/latex"] for o in outputs["report"] if "text/latex" in o.data)
        self.assertIn(r"\langle f^2 \rangle", latex)
        figure = next(o for o in outputs["figure"] if "image/png" in o.data)
        with Image.open(BytesIO(base64.b64decode(figure.data["image/png"]))) as image:
            self.assertEqual(image.size, (320, 240))
            self.assertTrue(any(low != high for low, high in image.convert("RGB").getextrema()))
        return figure

    def test_single_guide_executes_and_checks_in_a_fresh_kernel(self):
        path = "examples/guides/measure/measure.py"
        self.write(path, '# %% [markdown] id="intro"\n# # Measure\n# %% id="value"\nprint(12)\n')
        schema = "site/catalog/guides.schema.json"
        self.write(schema, (REPOSITORY / schema).read_text())
        guide = {"id": "measure", "route": "guides/measure", "source": path, "status": "published",
                 "title": "Measure", "description": "Guide fixture", "inputs": [], "related": ["step-1"],
                 "run_profile": {"command": "python measure.py"},
                 "expected_outputs": [{"cell": "value", "kind": "text"}]}
        self.write("site/scripts/tutorial-guides.json", json.dumps({"schema_version": 1, "entries": [guide]}))
        self.cli("--guide", "measure", "--execute")
        self.cli("--guide", "measure", "--execute", "--check")
        notebook = nbformat.read(self.output / "guide/measure/measure.ipynb", as_version=4)
        self.assertEqual(notebook.cells[1].id, "value")
        self.assertEqual(notebook.cells[1].outputs[0].text, "12\n")
        self.assertFalse((self.output / "tutorial").exists())

    def test_generated_and_executed_outputs_and_offline_rerun(self):
        self.cli("--step", "1", output=self.generated)
        generated = self.generated / "tutorial/step-1"
        converted_manifest = json.loads((generated / "manifest.json").read_bytes())
        self.assertEqual(converted_manifest["stage"], "converted")
        self.assertNotIn("execution", converted_manifest)
        self.cli("--step", "1", "--execute")
        self.cli("--step", "1", "--execute", "--check")
        manifest = json.loads((self.bundle / "manifest.json").read_bytes())
        schema = json.loads((REPOSITORY / "site/catalog/executed-manifest.schema.json").read_bytes())
        jsonschema.validate(manifest, schema)
        self.assertEqual(manifest["execution"]["profile"], "short")
        self.assertEqual(manifest["execution"]["checks"], [{
            "cell": "report", "name": "mean_square", "expected": 4.25, "actual": 4.25,
            "atol": ATOL, "rtol": RTOL,
        }])
        for record in ("source", "inputs", "run_profile", "entry"):
            self.assertEqual(manifest[record], converted_manifest[record])
        names = {path.relative_to(self.bundle).as_posix() for path in self.bundle.rglob("*") if path.is_file()}
        self.assertEqual(names, {"step1.py", "step1.ipynb", "manifest.json", "data/samples.txt", "measurements.py"})
        saved_bytes = (self.bundle / "step1.ipynb").read_bytes()
        published = nbformat.reads(saved_bytes.decode(), as_version=4)
        saved_outputs = json.dumps([cell.get("outputs") for cell in published.cells])
        for private in ("example-password", "synthetic-token", "fixture-must-not-leak",
                        "notebook-run-", "remove this metadata"):
            self.assertFalse(private in saved_outputs, f"saved output contains {private}")
        self.assertNotIn("widgets", published.metadata)
        generated_nb = nbformat.read(generated / "step1.ipynb", as_version=4)
        self.assertEqual([cell.id for cell in generated_nb.cells], [cell.id for cell in published.cells])
        self.assertTrue(all(not cell.get("outputs") for cell in generated_nb.cells))
        figure = self.inspect_saved(published)
        self.assertEqual(figure.metadata["image/png"]["caption"], "Sampled scalar field [m]")
        self.assertTrue(figure.metadata["image/png"]["alt"])

        independent = shutil.copytree(self.bundle, self.root / "offline")
        env = {**os.environ, "VTK_DEFAULT_OPENGL_WINDOW": RENDERER, "PYVISTA_OFF_SCREEN": "true",
               "LIBGL_ALWAYS_SOFTWARE": "true", "IPYTHONDIR": str(self.root / "ipython"),
               "JUPYTER_RUNTIME_DIR": str(self.root / "runtime"),
               "MPLCONFIGDIR": str(self.root / "matplotlib"), "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        rerun = NotebookClient(published, allow_errors=False, timeout=30, record_timing=False,
                               shutdown_kernel="immediate").execute(cwd=str(independent), env=env)
        self.inspect_saved(rerun)
        self.assertEqual((self.bundle / "step1.ipynb").read_bytes(), saved_bytes)
        result = subprocess.run([sys.executable, "step1.py"], cwd=independent, env=env, text=True,
                                capture_output=True, timeout=30, check=True)
        self.assertIn("short run: 4.25 m²", result.stdout)

    def test_plain_final_expression_displays_an_image(self):
        self.write(self.gallery["python"],
                   '# %% [markdown]\n# # Plot\n# %% id="figure"\n'
                   'from PIL import Image\n'
                   'image = Image.new("RGB", (4, 4))\n'
                   'image.putpixel((1, 1), (255, 0, 0))\nimage\n')
        self.cli("--gallery", "MCMC-Laplace", "--execute")
        notebook = nbformat.read(self.output / "gallery/mcmc-laplace/driver.ipynb", as_version=4)
        self.assertEqual(len(notebook.cells), 2)
        figure = notebook.cells[1].outputs[0]
        self.assertEqual(figure.output_type, "execute_result")
        self.assertIn("image/png", figure.data)
        self.assertEqual(figure.metadata["image/png"]["alt"], "Figure from cell figure")

    def test_plain_script_requires_a_visible_result(self):
        self.write(self.gallery["python"],
                   '# %% [markdown]\n# # Missing result\n# %%\nanswer = 42\n')
        self.cli("--gallery", "MCMC-Laplace", "--execute", failure="no visible notebook results")

    def test_full_and_gallery_selections(self):
        self.cli("--step", "1", "--execute", "--profile", "full")
        self.cli("--step", "1", "--execute", "--profile", "full", "--check")
        self.cli("--step", "1", "--execute", "--check", failure="stale execution profile")
        manifest = json.loads((self.bundle / "manifest.json").read_bytes())
        self.assertEqual(manifest["execution"]["profile"], "full")
        self.assertEqual(manifest["execution"]["checks"][0]["actual"], 17.0)
        self.cli("--gallery", "MCMC-Laplace", "--execute")
        self.cli("--gallery", "MCMC-Laplace", "--execute", "--check")
        self.cli("--gallery", "MCMC-Laplace", "--execute", "--profile", "full",
                 failure="no full reference profile declared")
        self.cli("--all", "--execute")
        self.cli("--all", "--execute", "--check")

    def test_stale_and_stripped_outputs_rejected_without_writing(self):
        self.cli("--step", "1", "--execute")
        saved = self.bundle / "step1.ipynb"
        manifest_path = self.bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        notebook = nbformat.read(saved, as_version=4)
        next(cell for cell in notebook.cells if cell.id == "figure").outputs = []
        nbformat.write(notebook, saved)
        self.cli("--step", "1", "--execute", "--check", failure="changed step1.ipynb digest")
        manifest["notebook"]["sha256"] = hashlib.sha256(saved.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        before = saved.read_bytes(), manifest_path.read_bytes()
        self.cli("--step", "1", "--execute", "--check", failure="cell figure: missing expected image output")
        self.assertEqual((saved.read_bytes(), manifest_path.read_bytes()), before)
        self.write("examples/shared/samples.txt", "2 4")
        self.cli("--step", "1", "--execute", "--check", failure="changed data/samples.txt")
        self.assertEqual((saved.read_bytes(), manifest_path.read_bytes()), before)

    def test_failed_runs_do_not_publish(self):
        for body, limit, failure in (
            ('assert False, "bad fixture assertion"', 30, "cell failure: AssertionError: bad fixture assertion"),
            ('from IPython.display import display\n'
             'display({"application/vnd.jupyter.widget-view+json": {"model_id": "widget"}}, raw=True)',
             30, "cell failure: widget-only output"),
            ("import time\ntime.sleep(10)", 4, "cell failure: timeout after 4 s"),
        ):
            with self.subTest(failure=failure):
                self.step["run_profile"]["execution"] = {"timeout_seconds": limit}
                self.step["expected_outputs"] = []
                self.write(self.step["python"], '# %% [markdown]\n# # Failure\n# %% id="failure"\n' + body + "\n")
                self.write_catalog()
                self.cli("--all", "--execute", failure=f"tutorial/step-1: {failure}")
                self.assertFalse(self.output.exists())

    def test_bad_measurement_is_rejected(self):
        self.step["run_profile"]["execution"]["checks"][0]["expected"] = 4.0
        self.write_catalog()
        self.cli("--step", "1", "--execute", failure="cell report: numerical check mean_square got 4.25")
        self.assertFalse(self.output.exists())


LINKED_SOURCE = '''# %% [markdown] id="intro"
# # Example lesson
#
# ## Show the result
# %% id="result"
print(42)
'''


class GuideLinksTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.repository = self.root / "repository"
        self.write("site/catalog/catalog.json", '{"schema_version": 1, "entries": []}')
        self.native = self.write("examples/native/lesson/example.py", LINKED_SOURCE)
        self.write("examples/guides/quick-solve/guide.py", LINKED_SOURCE)
        self.configure("native/lesson#show-the-result")

    def write(self, name, contents):
        path = self.repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def configure(self, target):
        self.write("examples/guides/quick-solve/notebook.json",
                   json.dumps({"order": 10, "related": [target]}))

    def test_requires_existing_tutorial_and_stable_section(self):
        catalog = read_effective_catalog(self.repository)
        guide = next(entry for entry in catalog["entries"] if entry["collection"] == "guide")
        target, = guide["related_links"]
        self.assertTrue(target["worked"])
        notebook = nbformat.reads(build_bundle(guide, self.repository)["guide.ipynb"].decode(),
                                  as_version=4)
        self.assertIn("## See it in a tutorial", notebook.cells[0].source)
        self.assertIn("https://dealii.github.io/py-dealii/native-tutorials/lesson/#show-the-result",
                      notebook.cells[0].source)

        self.native.write_text(LINKED_SOURCE.replace("Show the result", "Display the result"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing section show-the-result"):
            read_effective_catalog(self.repository)
        self.configure("native/lesson#notebook-result")
        read_effective_catalog(self.repository)
        self.native.unlink()
        with self.assertRaisesRegex(ValueError, "unknown related chapter native/lesson"):
            read_effective_catalog(self.repository)

    def test_link_change_rebinds_prose_without_executing_either_notebook(self):
        seed = self.root / "seed"
        original = catalog_entries(self.repository, {"published"})
        stage(original, self.repository, seed, runtime_id="guide-link-test")

        self.configure("native/lesson#notebook-result")
        updated = catalog_entries(self.repository, {"published"})
        rebuilt = self.root / "rebuilt"
        with patch("scripts.notebook_reuse.execute_bundle", side_effect=AssertionError("unexpected execution")):
            self.assertEqual(stage(updated, self.repository, rebuilt, seed=seed, runtime_id="guide-link-test"), [])
        relative = Path("guide/quick-solve/guide.ipynb")
        before = nbformat.read(seed / relative, as_version=4)
        after = nbformat.read(rebuilt / relative, as_version=4)
        self.assertIn("#notebook-result", after.cells[0].source)
        self.assertEqual(before.cells[1].outputs, after.cells[1].outputs)
        native = Path("native/lesson/example.ipynb")
        self.assertEqual((seed / native).read_bytes(), (rebuilt / native).read_bytes())



if __name__ == "__main__":
    unittest.main()
