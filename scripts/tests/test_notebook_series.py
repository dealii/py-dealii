"""Independent serial and selection tests for time-series publication."""

import base64
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import nbformat
import numpy as np
from PIL import Image


REPOSITORY = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/notebook_execution/time_series.py"
sys.path.insert(0, str(REPOSITORY))
from scripts import notebook_series
from scripts.generate_notebooks import build_bundle, stage as check_stage
from scripts.notebook_execution import execute_bundle, verify_bundle
from scripts.notebook_reuse import stage


def moving_grid(root, *, mpi=False, args=()):
    python = "examples/native/moving-grid/time_series.py"
    source = root / python
    source.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURE, source)
    profile = {
        "command": "mpiexec -n 2 python time_series.py --mpi" if mpi else "python time_series.py",
        "execution": {"timeout_seconds": 55, "args": [*(["--mpi"] if mpi else []), *args]},
        "time_series": {"pvd": "output/result.pvd", "scalar": "pressure", "association": "point",
                        "title": "Moving pressure field", "time_unit": "s", "markers": [[.5, .5]]},
    }
    if mpi:
        profile["mpi"] = {"ranks": 2}
    return {"collection": "native", "id": "native/moving-grid", "slug": "moving-grid",
            "status": "published", "python": python, "inputs": [], "expected_outputs": [],
            "run_profile": profile}


def verify_motion(test, executed, ranks):
    manifest = json.loads(executed["manifest.json"])
    schema = REPOSITORY / "site/catalog/executed-manifest.schema.json"
    jsonschema.validate(manifest, json.loads(schema.read_text(encoding="utf-8")))
    series = manifest["time_series"]
    test.assertEqual(series["times"], [0., .2, 1.3])
    test.assertEqual(series["bounds"], [0., 0., 0., ranks + .4, 1., 0.])
    test.assertEqual(series["scalar_range"], [0., 4. + ranks])
    test.assertEqual([frame["index"] for frame in series["stills"]], [0, 1, 2])
    test.assertEqual(executed[series["video"]][:4], bytes.fromhex("1a45dfa3"))
    test.assertIn(series["pvd"], executed)
    notebook = nbformat.reads(executed["time_series.ipynb"].decode(), as_version=4)
    target = next(cell for cell in notebook.cells if cell.id == series["cell"])
    text = ''.join(output.text for output in target.outputs if output.output_type == "stream")
    test.assertEqual(text, f"Accepted 3 states from {ranks} rank(s)\n")
    rendered = target.outputs[-1].data
    test.assertEqual(rendered[notebook_series.OUTPUT_MIME], {"frame_count": 3})
    test.assertIn("<video controls", rendered["text/html"])
    test.assertIn("Physical time 1.3 s", rendered["text/html"])
    test.assertEqual(base64.b64decode(rendered["image/png"]), executed[series["stills"][0]["path"]])
    centers = []
    for frame in series["stills"]:
        with Image.open(BytesIO(executed[frame["path"]])) as image:
            test.assertEqual(image.size, notebook_series.FRAME_SIZE)
            pixels = np.asarray(image).astype(int)
        red, green, blue = np.moveaxis(pixels, 2, 0)
        marker = np.argwhere((red > 140) & (green < 75) & (blue > 55) & (red > 2 * blue))
        test.assertGreater(len(marker), 20)
        centers.append(marker.mean(axis=0))
    np.testing.assert_allclose(centers, np.broadcast_to(centers[0], (3, 2)), atol=1., rtol=0.)
    test.assertEqual(len([name for name in executed if name.endswith('.vtu')]), 3 * ranks)
    if ranks > 1:
        test.assertEqual(manifest["execution"]["mpi"]["ranks"], ranks)
        test.assertEqual(len([name for name in executed if name.endswith('.pvtu')]), 3)


class TimeSeriesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_single_execution_saved_frames_and_renderer_specific_cache(self):
        entry = moving_grid(self.root)
        plain = {**entry, "id": "native/plain", "slug": "plain", "python": "examples/native/plain/plain.py",
                 "run_profile": {"command": "python plain.py"}}
        plain_path = self.root / plain["python"]
        plain_path.parent.mkdir(parents=True)
        plain_path.write_text("# %% [markdown]\n# # Plain lesson\n\n# %%\nprint(7)\n", encoding="utf-8")
        seed = self.root / "seed"
        self.assertEqual(len(stage([entry, plain], self.root, seed, runtime_id="series-test")), 2)
        folder = seed / "native/moving-grid"
        executed = {file.relative_to(folder).as_posix(): file.read_bytes()
                    for file in folder.rglob("*") if file.is_file()}
        verify_bundle(entry, build_bundle(entry, self.root), executed, "short")
        verify_motion(self, executed, 1)
        self.assertEqual(check_stage([entry, plain], seed, self.root, check=True,
                                     all_entries=True, execute=True), [])
        with patch.object(sys, "path", [str(REPOSITORY / "docker"), *sys.path]):
            from smoke_notebooks import rerun
        rerun(plain, seed / "native/plain", Path("plain.ipynb"))
        rerun(entry, folder, Path("time_series.ipynb"))
        broken = {**executed, "series/media/animation.webm": b"incorrect video"}
        with self.assertRaisesRegex(ValueError, "changed time-series asset series/media/animation.webm"):
            verify_bundle(entry, build_bundle(entry, self.root), broken, "short")
        warm = self.root / "warm"
        self.assertEqual(stage([entry, plain], self.root, warm, seed=seed, runtime_id="series-test"), [])
        for path, data in executed.items():
            self.assertEqual((warm / "native/moving-grid" / path).read_bytes(), data)
        with patch.object(notebook_series, "renderer_digest", return_value="a" * 64):
            refreshed = self.root / "refreshed"
            self.assertEqual([path.as_posix() for path in stage([entry, plain], self.root, refreshed,
                             seed=warm, runtime_id="series-test")], ["native/moving-grid/time_series.ipynb"])
        plain_manifest = json.loads((refreshed / "native/plain/manifest.json").read_bytes())
        self.assertNotIn("time_series", plain_manifest)

    def test_missing_frame_diagnostic(self):
        entry = moving_grid(self.root, args=["--missing"])
        with self.assertRaisesRegex(ValueError, "missing or unsafe time-series asset output/grid-1-0.vtu"):
            execute_bundle(entry, build_bundle(entry, self.root), "short")

    def test_duplicate_initial_time_and_outside_input_are_rejected(self):
        for times, filename, pattern in (((0, 0, 1), "grid.vtu", "strictly increasing"),
                                        ((0, 1, 2), "../grid.vtu", "invalid relative snapshot")):
            with self.subTest(times=times):
                (self.root / "grid.vtu").touch()
                entries = [f'<DataSet timestep="{time}" file="{filename if i == 0 else f"grid{i}.vtu"}"/>'
                           for i, time in enumerate(times)]
                (self.root / "fixture.pvd").write_text('<VTKFile type="Collection"><Collection>'
                                                        + ''.join(entries) + '</Collection></VTKFile>')
                with self.assertRaisesRegex(ValueError, pattern):
                    notebook_series.source_files(self.root, "fixture.pvd")


if __name__ == "__main__":
    unittest.main()
