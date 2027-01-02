import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import notebook_mpi
from scripts.notebook_mpi import launch, mpi_profile


class MPIProfileTests(unittest.TestCase):
    def test_profile_is_opt_in_and_bounded(self):
        self.assertIsNone(mpi_profile({"command": "python example.py"}))
        self.assertEqual(mpi_profile({"mpi": {"ranks": 2}}), {"ranks": 2, "capabilities": []})
        for value in (True, 1, 0, 9, "2", 2.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "MPI ranks"):
                mpi_profile({"mpi": {"ranks": value}})
        for capabilities in ("petsc", ["typo"], ["petsc", "petsc"]):
            with self.subTest(capabilities=capabilities), self.assertRaisesRegex(ValueError, "capability"):
                mpi_profile({"mpi": {"ranks": 2, "capabilities": capabilities}})


@unittest.skipUnless(shutil.which("mpiexec") and importlib.util.find_spec("mpi4py"),
                     "requires mpiexec and mpi4py from the same MPI installation")
class MPILaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.script = self.root / "fixture.py"

    def test_rank_zero_text_and_observed_world_size(self):
        self.script.write_text(
            "from mpi4py import MPI\n"
            "import sys\n"
            "print(f'{sys.argv[1]} rank {MPI.COMM_WORLD.rank} of {MPI.COMM_WORLD.size}')\n",
            encoding="utf-8",
        )
        for ranks in (1, 2):
            with self.subTest(ranks=ranks):
                text, figures, observed = launch(self.script, ranks=ranks, args=["hello world"])
                self.assertEqual(text, f"hello world rank 0 of {ranks}\n")
                self.assertEqual(figures, [])
                self.assertEqual(observed["ranks"], ranks)

    def test_nonzero_rank_failure_is_reported(self):
        self.script.write_text(
            "from mpi4py import MPI\n"
            "if MPI.COMM_WORLD.rank == 1:\n"
            "    raise ValueError('rank-one fixture failure')\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "rank-one fixture failure"):
            launch(self.script, ranks=2)

    def test_timeout(self):
        self.script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
        with self.assertRaises(subprocess.TimeoutExpired):
            launch(self.script, ranks=2, timeout=1)

    def test_worker_rejects_mismatched_world(self):
        run = subprocess.run(
            [sys.executable, notebook_mpi.__file__,
             json.dumps([str(self.script), str(self.root), 2, [], []])],
            timeout=30, capture_output=True, text=True,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("MPI tutorial expected 2 ranks, observed 1", run.stderr)
        self.assertFalse((self.root / "world.json").exists())

    def test_bundle_renders_rank_zero_series_after_one_collective_execution(self):
        from scripts.generate_notebooks import build_bundle
        from scripts.notebook_execution import execute_bundle, verify_bundle
        from scripts.tests.test_notebook_series import moving_grid, verify_motion

        entry = moving_grid(self.root, mpi=True)
        converted = build_bundle(entry, self.root)
        executed = execute_bundle(entry, converted, "short")
        verify_bundle(entry, converted, executed, "short")
        verify_motion(self, executed, 2)

    def test_bundle_runs_once_and_records_observed_world(self):
        import jsonschema
        import nbformat
        from nbclient import NotebookClient

        from scripts.generate_notebooks import build_bundle
        from scripts.notebook_execution import verify_bundle
        from scripts.notebook_reuse import stage

        entry = {
            "collection": "native", "id": "native/mpi-fixture", "slug": "mpi-fixture",
            "status": "published", "python": "examples/native/mpi-fixture/fixture.py",
            "inputs": [], "expected_outputs": [{"cell": "mpi-run", "kind": "text"},
                                                {"cell": "mpi-run", "kind": "image"}],
            "run_profile": {"command": "mpiexec -n 2 python fixture.py", "mpi": {"ranks": 2}},
        }
        source = self.root / entry["python"]
        source.parent.mkdir(parents=True)
        source.write_text(
            "# %% [markdown]\n# # MPI fixture\n\n"
            "# %%\nfrom mpi4py import MPI\n"
            "from matplotlib import pyplot as plt\n"
            "print(f'fixture rank {MPI.COMM_WORLD.rank} of {MPI.COMM_WORLD.size}')\n"
            "if MPI.COMM_WORLD.rank == 0:\n"
            "    figure, axes = plt.subplots(1, 3)\n"
            "    for ax in axes:\n"
            "        ax.plot([0, 1], [1, 0])\n"
            "    plt.show()\n",
            encoding="utf-8",
        )
        direct = subprocess.run([sys.executable, source], check=True, capture_output=True,
                                text=True, env={**os.environ, "MPLBACKEND": "Agg"})
        self.assertEqual(direct.stdout, "fixture rank 0 of 1\n")
        converted = build_bundle(entry, self.root)
        seed = self.root / "seed"
        self.assertEqual(len(stage([entry], self.root, seed, runtime_id="mpi-test")), 1)
        bundle = seed / "native/mpi-fixture"
        executed = {path: (bundle / path).read_bytes() for path in converted}
        verify_bundle(entry, converted, executed, "short")
        manifest = json.loads(executed["manifest.json"])
        schema = Path(notebook_mpi.__file__).resolve().parents[1] / "site/catalog/executed-manifest.schema.json"
        jsonschema.validate(manifest, json.loads(schema.read_text(encoding="utf-8")))
        self.assertEqual(manifest["execution"]["mpi"]["ranks"], 2)
        self.assertEqual(manifest["execution"]["mpi"]["mode"], "mpiexec")
        self.assertTrue(manifest["execution"]["mpi"]["implementation"])
        notebook = nbformat.reads(executed["fixture.ipynb"].decode(), as_version=4)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertEqual([cell.id for cell in cells], ["mpi-run"])
        outputs = cells[0].outputs
        text = "".join(out.text for out in outputs if out.output_type == "stream")
        self.assertEqual(text, "fixture rank 0 of 2\n")
        images = [out.data["image/png"] for out in outputs if "image/png" in out.get("data", {})]
        self.assertEqual(len(images), 1)

        # Rerun the downloaded notebook in a clean kernel from its bundle directory.
        interactive = nbformat.read(bundle / "fixture.ipynb", as_version=4)
        from jupyter_client import AsyncKernelManager
        manager = AsyncKernelManager(transport="ipc", ip=str(self.root / "download-kernel"))
        NotebookClient(interactive, km=manager, timeout=60).execute(
            cwd=str(bundle), env={**os.environ, "PY_DEALII_NOTEBOOK_RANKS": "1"}
        )
        outputs = next(cell.outputs for cell in interactive.cells if cell.id == "mpi-run")
        self.assertEqual("".join(out.text for out in outputs if out.output_type == "stream"),
                         "fixture rank 0 of 1\n")
        self.assertEqual(sum("image/png" in out.get("data", {}) for out in outputs), 1)

        warm = self.root / "warm"
        self.assertEqual(stage([entry], self.root, warm, seed=seed, runtime_id="mpi-test"), [])
        source.write_text(source.read_text(encoding="utf-8").replace("fixture rank", "updated rank"),
                          encoding="utf-8")
        changed = self.root / "changed"
        self.assertEqual(len(stage([entry], self.root, changed, seed=warm, runtime_id="mpi-test")), 1)
        updated = (changed / "native/mpi-fixture/fixture.ipynb").read_text(encoding="utf-8")
        self.assertIn("updated rank 0 of 2", updated)
