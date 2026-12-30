"""Exercise the image's catalog projection with the notebook execution fixture."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nbformat

from notebook_downloads import stage_downloads, trusted_downloads, verify_downloads
from smoke_notebooks import rerun
from scripts.tutorial_catalog import CATALOG, PINS, read_catalog


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "scripts/tests/fixtures/notebook_execution"


class ImageDownloadsTest(unittest.TestCase):
    def test_add_remove_reuse_and_reject_stale_bundles(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        repository = work / "source"
        template = repository / "notebooks/Start.ipynb"
        template.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "notebooks/Start.ipynb", template)
        catalog = repository / CATALOG
        catalog.parent.mkdir(parents=True)
        # Resolve chapter status in the empty fixture tree.
        shutil.copyfile(ROOT / CATALOG, catalog)
        shutil.copyfile(ROOT / PINS, repository / PINS)
        entries = read_catalog(repository)["entries"]
        by_id = {entry["id"]: entry for entry in entries}
        step = {**by_id["step-1"], "status": "implemented", "python": "examples/step1/step1.py",
                "expected_outputs": [{"cell": "figure", "kind": "image"}]}
        step["run_profile"] = {"command": "python step1.py", "execution": {"checks": [
            {"cell": "report", "name": "mean_square", "expected": 4.25, "atol": 1e-12, "rtol": 1e-12}
        ]}}
        step["inputs"] = [{"path": f"examples/step1/{name}", "target": target, "attribution": "Synthetic"}
                          for name, target in (("measurements.py", "measurements.py"),
                                               ("samples.txt", "data/samples.txt"))]
        step_dir = repository / "examples/step1"
        shutil.copytree(FIXTURE, step_dir)
        gallery = {**by_id["MCMC-Laplace"], "status": "published",
                   "python": "examples/gallery/MCMC-Laplace/demo.py",
                   "run_profile": {"command": "python demo.py"},
                   "expected_outputs": [{"cell": "report", "kind": "text"}]}
        source = repository / gallery["python"]
        source.parent.mkdir(parents=True)
        source.write_text('# %% [markdown]\n# # Gallery fixture\n# %% id="report"\nprint(12)\n')

        def set_catalog(*entries):
            catalog.write_text(json.dumps({"schema_version": 1, "entries": entries}))

        set_catalog(step, by_id["step-2"])
        first = work / "first"
        self.assertEqual(stage_downloads(repository, first), "tutorial/step-1/step1.ipynb")
        self.assertEqual(verify_downloads(repository, first), [(step, Path("step1.ipynb"))])
        bundle = first / "downloads/tutorial/step-1"
        saved = (bundle / "step1.ipynb").read_bytes()
        rerun(step, bundle, Path("step1.ipynb"))
        self.assertEqual((bundle / "step1.ipynb").read_bytes(), saved)

        runtime_id = work / "current-id"
        runtime_id.write_text("same runtime")
        (first / "runtime-id").write_text("different runtime")
        self.assertIsNone(trusted_downloads(first, runtime_id))
        shutil.copyfile(runtime_id, first / "runtime-id")

        set_catalog(step, gallery)
        added = work / "added"
        cache = trusted_downloads(first, runtime_id)
        self.assertEqual(cache, first / "downloads")
        self.assertEqual(stage_downloads(repository, added, cache), "gallery/mcmc-laplace/demo.ipynb")
        self.assertEqual((added / "downloads/tutorial/step-1/step1.ipynb").read_bytes(), saved)
        verify_downloads(repository, added)
        start = nbformat.read(added / "Start.ipynb", as_version=4)
        index = next(cell.source for cell in start.cells if cell.id == "catalog-index")
        self.assertIn("(downloads/tutorial/step-1/step1.ipynb)", index)
        self.assertIn("(downloads/gallery/mcmc-laplace/demo.ipynb)", index)
        self.assertNotIn("step-2", index)
        intro = nbformat.read(bundle / "step1.ipynb", as_version=4).cells[0].source
        self.assertIn(step["upstream"]["documentation"], intro)
        self.assertIn(step["upstream"]["source"], intro)

        set_catalog(step)
        removed = work / "removed"
        with patch("scripts.notebook_reuse.execute_bundle", side_effect=AssertionError("unexpected execution")):
            stage_downloads(repository, removed, added / "downloads")
        verify_downloads(repository, removed)
        self.assertFalse((removed / "downloads/gallery").exists())
        self.assertNotIn("downloads/gallery/", (removed / "Start.ipynb").read_text())

        (removed / "downloads/tutorial/step-1/data/samples.txt").write_text("0 0\n")
        with self.assertRaisesRegex(ValueError, "changed data/samples.txt"):
            verify_downloads(repository, removed)
        (step_dir / "samples.txt").write_text("1 3\n")
        step["run_profile"]["execution"]["checks"][0]["expected"] = 5.0
        set_catalog(step)
        changed = work / "changed"
        stage_downloads(repository, changed, added / "downloads")
        verify_downloads(repository, changed)
        manifest = json.loads((changed / "downloads/tutorial/step-1/manifest.json").read_bytes())
        self.assertEqual(manifest["execution"]["checks"][0]["actual"], 5.0)


if __name__ == "__main__":
    unittest.main()
