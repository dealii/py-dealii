import copy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_notebooks as generator
from tutorial_catalog import read_catalog


STEP = '''# %% [markdown] id="introduction"
# # A mesh with café coordinates
#
# The series is $\\sum_i x_i$ and its gradient is
#
# $$
# \\nabla f(x) = 2x.
# $$

# %% id="result"
from pathlib import Path

if __name__ != "__main__":
    raise RuntimeError("The converter imported the tutorial")
marker = """literal line:
# %% [raw]
"""
print(Path("data/mesh.txt").read_text(encoding="utf-8").strip())

# %% [markdown]
# The result uses the original mesh.

# %%
assert marker.startswith("literal")
'''

GALLERY = '''# %% [markdown]
# # A Gallery example
# Solve for $u$.
# %%
print("Laplace")
'''


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repository = self.root / "repository"
        self.catalog_path = self.repository / generator.CATALOG
        self.catalog_path.parent.mkdir(parents=True)
        self.script = self.repository / "scripts/generate_notebooks.py"
        self.script.parent.mkdir()
        shutil.copyfile(generator.__file__, self.script)
        shutil.copyfile(generator.REPOSITORY / "scripts/guide_catalog.py", self.script.with_name("guide_catalog.py"))
        shutil.copyfile(Path(generator.__file__).with_name("tutorial_catalog.py"),
                        self.script.with_name("tutorial_catalog.py"))
        catalog = read_catalog(generator.REPOSITORY)
        by_id = {entry["id"]: entry for entry in catalog["entries"]}
        self.step = self.runnable(by_id["step-1"], "examples/step1/step1.py", STEP)
        self.gallery = self.runnable(
            by_id["MCMC-Laplace"], "examples/gallery/MCMC-Laplace/driver.py", GALLERY
        )
        self.gallery["status"] = "published"
        self.planned = {**by_id["step-6"], "status": "planned", "python": None}
        self.catalog = {"schema_version": 1, "entries": [self.step, self.gallery, self.planned]}
        self.input = "examples/shared/mesh.txt"
        self.write(self.input, "mesh café\n")
        self.step["inputs"] = [
            {"path": self.input, "target": "data/mesh.txt", "attribution": "Synthetic mesh"}
        ]
        self.output = self.root / "downloads"
        self.write_catalog()

    def runnable(self, entry, path, source):
        self.write(path, source)
        return {
            **entry,
            "python": path,
            "status": "implemented",
            "inputs": [],
            "run_profile": {"command": f"python {Path(path).name}"},
        }

    def write(self, name, contents):
        path = self.repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def write_catalog(self):
        self.catalog_path.write_text(json.dumps(self.catalog), encoding="utf-8")

    def cli(self, *args, output=None, success=True):
        result = subprocess.run(
            [sys.executable, "-B", str(self.script), *args, "--output", str(output or self.output)],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0 if success else 1, result.stdout + result.stderr)
        return result

    @staticmethod
    def tree(folder):
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    def test_preserve_authored_links_to_the_pinned_tutorial(self):
        upstream = self.step["upstream"]
        chapter, pinned_source = upstream["documentation"], upstream["source"]
        links = f"[Original tutorial]({chapter}) · [C++ example]({pinned_source})"
        script = f"# %% [markdown]\n# # Example\n#\n# {links}\n\n# %%\nprint(1)\n"
        intro = generator.convert(self.step, script).cells[0].source.splitlines()
        self.assertTrue(intro[2].startswith(links))
        self.assertEqual(intro[2].count(chapter), 1)
        self.assertEqual(intro[2].count(pinned_source), 1)
        self.assertEqual(intro[2].count(upstream["program"]), 1)

    def test_guide_cli_is_conversion_only_and_preserves_cell_ids(self):
        root = generator.REPOSITORY
        schema = "site/catalog/guides.schema.json"
        self.write(schema, (root / schema).read_text())
        guide = {"id": "measure", "route": "guides/measure", "title": "Measure", "description": "A fixture",
                 "status": "published", "source": "examples/guides/measure/check.py", "related": ["step-1"],
                 "inputs": [{"path": self.input, "target": "data/mesh.txt", "attribution": "Synthetic"}],
                 "run_profile": {"command": "python check.py"}, "expected_outputs": []}
        source = self.write(guide["source"], '# %% [markdown] id="intro"\n# # Measure\n'
                            '# %% id="value"\nraise AssertionError("conversion ran the guide")\n')

        def register(*entries):
            self.write(generator.GUIDES, json.dumps({"schema_version": 1, "entries": entries}))

        register(guide)
        self.cli("--guide", "measure")
        bundle = self.output / "guide/measure"
        notebook = nbformat.read(bundle / "check.ipynb", as_version=4)
        self.assertEqual([cell.id for cell in notebook.cells], ["intro", "value"])
        self.assertEqual(notebook.cells[0].source, "# Measure")
        self.assertEqual(notebook.cells[1].outputs, [])
        self.assertEqual((bundle / "check.py").read_bytes(), source.read_bytes())
        self.cli("--guide", "measure", "--check")
        source.write_text(source.read_text().replace('# %% id="value"',
                          '# %% [markdown] id="context"\n# Context\n# %% id="value"'))
        self.cli("--guide", "measure")
        notebook = nbformat.read(bundle / "check.ipynb", as_version=4)
        self.assertEqual([cell.id for cell in notebook.cells], ["intro", "context", "value"])

        register(guide, {**guide, "id": "another"})
        self.assertIn("duplicate guide ID or route", self.cli("--guide", "measure", success=False).stderr)
        register(guide)
        (self.repository / self.input).unlink()
        self.assertIn("missing file", self.cli("--guide", "measure", success=False).stderr)
        source.write_text(source.read_text().replace('# %% id="value"', '# %%'))
        self.assertIn("guide cells require an explicit ID", self.cli("--guide", "measure", success=False).stderr)

    def test_discover_native_and_guide_without_registry(self):
        source = '# %% [markdown]\n# # One-file lesson\n# %%\nprint("verified value", 42)\n'
        native = self.write("examples/native/lesson/solve.py", source)
        guide = self.write("examples/guides/lesson/use.py", source)
        self.write("examples/guides/lesson/helper.py", "raise RuntimeError('not a percent script')\n")
        self.cli("--native", "lesson")
        self.cli("--guide", "lesson")
        notebook = nbformat.read(self.output / "native/lesson/solve.ipynb", as_version=4)
        self.assertEqual(notebook.cells[0].source, "# One-file lesson")
        self.assertTrue((self.output / "guide/lesson/use.ipynb").is_file())
        self.cli("--all")
        self.cli("--all", "--check")

        native.write_text(source.replace("One-file lesson", "Edited lesson"))
        self.cli("--all", "--check", success=False)
        self.cli("--all")
        self.cli("--all", "--check")
        self.write("examples/guides/lesson/duplicate.py", source)
        self.assertIn("multiple primary percent scripts", self.cli("--all", success=False).stderr)
        (guide.parent / "duplicate.py").unlink()
        guide.rename(guide.with_name("renamed.py"))
        native.unlink()
        self.cli("--all", "--check", success=False)
        self.cli("--all", output=self.root / "fresh")
        self.assertFalse((self.root / "fresh/native/lesson").exists())
        self.assertTrue((self.root / "fresh/guide/lesson/renamed.ipynb").is_file())

    def test_detect_unsafe_inputs_and_resolve_related_sections(self):
        source = '# %% [markdown]\n# # Local lesson\n# %% id="result"\nprint(42)\n'
        self.write("examples/native/lesson/solve.py", source)
        self.write("examples/guides/guide/use.py", source)
        options = "examples/guides/guide/notebook.json"
        self.write(options, json.dumps({"related": ["native/lesson#notebook-result"],
                                        "legacy_source": "docs/tutorials/guide.md",
                                        "route": "tutorials/guide"}))
        entry = next(entry for entry in generator.catalog_entries(self.repository, None)
                     if entry["collection"] == "guide")
        self.assertEqual(entry["related_links"][0]["route"], "native-tutorials/lesson")
        self.assertEqual(entry["related_links"][0]["section"], "notebook-result")
        self.assertEqual(entry["route"], "tutorials/guide")
        self.assertFalse((self.repository / entry["legacy_source"]).exists())
        self.cli("--guide", "guide")
        self.write(options, json.dumps({"inputs": [
            {"path": "examples/shared/../mesh.txt", "target": "mesh.txt", "attribution": "Fixture"},
        ]}))
        self.assertIn("invalid input", self.cli("--guide", "guide", success=False).stderr)

    def test_select_convert_reproduce_and_run_staged_source(self):
        self.cli("--step", "1")
        self.cli("--step", "1", "--check")
        self.assertFalse((self.output / "gallery").exists())
        self.cli("--gallery", "MCMC-Laplace")
        another = self.root / "another"
        self.cli("--all", output=another)
        self.cli("--all", "--check", output=another)
        self.assertEqual(self.tree(self.output), self.tree(another))
        self.assertEqual(sorted(p.name for p in (another / "tutorial").iterdir()), ["step-1"])

        step = another / "tutorial/step-1"
        manifest = json.loads((step / "manifest.json").read_bytes())
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["stage"], "converted")
        self.assertEqual(manifest["entry"], {"collection": "tutorial", "id": "step-1", "slug": "step-1"})
        self.assertEqual(manifest["run_profile"], self.step["run_profile"])
        for record in [manifest["source"], manifest["notebook"], *manifest["inputs"]]:
            self.assertEqual(record["sha256"], hashlib.sha256((step / record["path"]).read_bytes()).hexdigest())
            if "repository_path" in record:
                self.assertEqual((step / record["path"]).read_bytes(),
                                 (self.repository / record["repository_path"]).read_bytes())
        self.assertEqual(manifest["inputs"][0]["attribution"], "Synthetic mesh")

        notebook = nbformat.read(step / "step1.ipynb", as_version=nbformat.NO_CONVERT)
        nbformat.validate(notebook)
        self.assertEqual(notebook.nbformat, 4)
        self.assertEqual(notebook.metadata.kernelspec.name, "python3")
        self.assertEqual([cell.cell_type for cell in notebook.cells], ["markdown", "code", "markdown", "code"])
        self.assertEqual([cell.id for cell in notebook.cells], ["introduction", "result", "cell-3", "cell-4"])
        intro = notebook.cells[0].source.splitlines()
        self.assertEqual(intro[0], "# A mesh with café coordinates")
        self.assertIn("[Original C++ tutorial]", intro[2])
        self.assertIn(self.step["upstream"]["documentation"], intro[2])
        self.assertIn(self.step["upstream"]["source"], intro[2])
        self.assertIn(r"The series is $\sum_i x_i$ and its gradient is", intro)
        self.assertIn(r"\nabla f(x) = 2x.", intro)
        self.assertIn("# %% [raw]", notebook.cells[1].source)
        for cell in notebook.cells[1::2]:
            self.assertEqual(cell.outputs, [])
            self.assertIsNone(cell.execution_count)

        gallery = nbformat.read(another / "gallery/mcmc-laplace/driver.ipynb", as_version=4)
        self.assertIn("[Original Code Gallery entry]", gallery.cells[0].source)
        self.assertIn(self.gallery["upstream"]["documentation"], gallery.cells[0].source)
        self.assertIn(self.gallery["upstream"]["source"], gallery.cells[0].source)

        staged = shutil.copytree(step, self.root / "independent")
        result = subprocess.run([sys.executable, "-I", "step1.py"], cwd=staged,
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "mesh café")
        imported = subprocess.run(
            [sys.executable, "-c", "import step1"], cwd=staged, capture_output=True, text=True
        )
        self.assertNotEqual(imported.returncode, 0)
        self.assertIn("The converter imported the tutorial", imported.stderr)

    def test_callable_step6_keeps_canonical_path_and_ids_after_edit(self):
        entry = self.runnable(self.planned, "examples/step6/step6.py", GALLERY)
        bundle = generator.build_bundle(entry, self.repository)
        self.assertEqual(set(bundle), {"step6.py", "step6.ipynb", "manifest.json"})
        self.assertEqual(generator.bundle_path(entry).as_posix(), "tutorial/step-6")
        before = generator.convert(entry, GALLERY)
        after = generator.convert(entry, GALLERY.replace("Laplace", "Poisson"))
        self.assertEqual([cell.id for cell in before.cells], [cell.id for cell in after.cells])
        invalid = {**entry, "python": "examples/step-6/step-6.py"}
        with self.assertRaisesRegex(ValueError, "canonical source"):
            generator.build_bundle(invalid, self.repository)

    def test_malformed_cells(self):
        cases = [
            (GALLERY.replace("[markdown]", "[raw]"), "malformed percent cell header"),
            (GALLERY.replace("# Solve", "Solve"), "invalid syntax"),
            (GALLERY.replace("# Solve for $u$.", "print('wrong cell')"), "must be Python comments"),
            (GALLERY.replace("# # A Gallery example", "# Title"), "level-one title"),
            (GALLERY.replace('print("Laplace")', "if True:"), "expected an indented block"),
            (GALLERY.replace('print("Laplace")', "# no code"), "nonempty code cell"),
            (GALLERY.replace("# %%\n", '# %% id="cell-1"\n'), "duplicate cell ID"),
            ("x = 0\n" + GALLERY, "start the script with a percent cell"),
            ('# %%\nprint(0)\n' + GALLERY, "first cell must be Markdown"),
        ]
        for source, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    generator.convert(self.gallery, source)
        self.write(self.step["python"], "# %% [raw]\n")
        result = self.cli("--step", "1", success=False)
        self.assertIn("examples/step1/step1.py:1: malformed percent cell header", result.stderr)
        self.assertFalse(self.output.exists())

    def test_unknown_planned_and_missing_inputs(self):
        self.assertIn("unknown tutorial entry step-999", self.cli("--step", "999", success=False).stderr)
        self.assertIn("unknown gallery entry mcmc-laplace",
                      self.cli("--gallery", "mcmc-laplace", success=False).stderr)
        self.assertIn("step-6: entry is planned", self.cli("--step", "6", success=False).stderr)
        (self.repository / self.input).unlink()
        self.assertIn(f"missing file {self.input}", self.cli("--all", success=False).stderr)
        self.assertFalse(self.output.exists())

    def test_check_reports_stale_missing_and_unexpected_artifacts_without_writes(self):
        missing = self.cli("--all", "--check", success=False)
        self.assertIn("missing tutorial/step-1/step1.ipynb", missing.stderr)
        self.assertFalse(self.output.exists())
        self.cli("--all")
        bundle = self.output / "tutorial/step-1"
        (bundle / "step1.ipynb").write_bytes(b"stale")
        (bundle / "data/mesh.txt").unlink()
        (bundle / "obsolete.txt").write_bytes(b"old")
        self.catalog["entries"].remove(self.gallery)
        self.write_catalog()
        before = self.tree(self.output)
        modified = {path: (self.output / path).stat().st_mtime_ns for path in before}
        stale = self.cli("--all", "--check", success=False)
        for message in (
            "changed tutorial/step-1/step1.ipynb",
            "missing tutorial/step-1/data/mesh.txt",
            "unexpected tutorial/step-1/obsolete.txt",
            "unexpected gallery/mcmc-laplace/manifest.json",
        ):
            self.assertIn(message, stale.stderr)
        self.assertEqual(before, self.tree(self.output))
        self.assertEqual(modified, {path: (self.output / path).stat().st_mtime_ns for path in before})

    def test_unsafe_paths_and_bundle_collisions(self):
        cases = (
            ("path", "examples/../private.txt", "unsafe relative path"),
            ("path", "site/private.txt", "path under examples"),
            ("target", "../escape", "unsafe relative path"),
            ("target", "/etc/passwd", "unsafe relative path"),
            ("target", "manifest.json/child", "conflicting input target"),
            ("target", "step1.ipynb", "conflicting input target"),
        )
        for field, value, diagnostic in cases:
            with self.subTest(field=field, value=value):
                entry = copy.deepcopy(self.step)
                entry["inputs"][0][field] = value
                with self.assertRaisesRegex(ValueError, diagnostic):
                    generator.build_bundle(entry, self.repository)
        with self.assertRaisesRegex(ValueError, "invalid collection or slug"):
            generator.build_bundle({**self.step, "slug": "../escape"}, self.repository)
        other = self.root / "outside"
        other.mkdir()
        file = other / "mesh.txt"
        file.write_bytes(b"outside")
        input_file = self.repository / self.input
        input_file.unlink()
        input_file.symlink_to(file)
        with self.assertRaisesRegex(ValueError, "resolves outside examples"):
            generator.build_bundle(self.step, self.repository)
        input_file.unlink()
        self.write(self.input, "mesh\n")
        self.output.mkdir()
        (self.output / "tutorial").symlink_to(other, target_is_directory=True)
        rejected = self.cli("--all", success=False)
        self.assertIn("expected an output directory without a symlink", rejected.stderr)
        self.assertEqual(list(other.iterdir()), [file])
        self.assertFalse((self.output / "gallery").exists())

    def test_cli_help(self):
        result = self.cli("--help")
        for option in ("--step", "--gallery", "--all", "--output", "--check"):
            self.assertIn(option, result.stdout)

    def test_path_selection(self):
        module = runpy.run_path(str(generator.REPOSITORY / ".github/notebook_generation_changes.py"))
        affects = module["affects_notebook_generation"]
        for filename in (
            generator.CATALOG,
            self.step["python"],
            self.gallery["python"],
            self.input,
            "scripts/generate_notebooks.py",
            "scripts/notebook_execution.py",
            "scripts/notebook_kernel.py",
            "scripts/requirements-notebook-execution.txt",
            "scripts/tests/test_execute_notebooks.py",
            "scripts/tests/fixtures/notebook_execution/samples.txt",
            "site/catalog/executed-manifest.schema.json",
            ".github/workflows/notebook-generation.yml",
        ):
            self.assertTrue(affects({filename}, self.repository), filename)
        for filename in ("runtime/pyproject.toml", "examples/unrelated/data.txt", "README.md"):
            self.assertFalse(affects({filename}, self.repository), filename)


if __name__ == "__main__":
    unittest.main()
