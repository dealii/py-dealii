"""Regression tests for PR selection and trusted Pages freshness."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from tempfile import TemporaryDirectory
import unittest

from api_changes import DIMENSION_CAPABILITIES, GENERATOR, api_snapshot
from pages_publication import Deployment, last_publication, publication
from notebook_generation_changes import affects_notebook_image_inputs
from pr_checks import select
from tutorial_changes import CATALOG, GUIDES, difference, registered_paths, snapshot


GUIDES_FIXTURE = [
    {
        "group": "Tutorials",
        "slug": f"tutorials/{name}",
        "source": f"docs/tutorials/{name}.md",
        "description": name,
        "landingLabel": name,
        "inputs": ["data/shared.csv", f"examples/{name}.py"],
    }
    for name in ("first", "second")
]


class TutorialTreeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(directory.name)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Tutorial CI test")
        self.git("config", "user.email", "tutorial-ci@example.invalid")
        self.write("README.md", "Project")
        self.legacy = self.commit()
        self.guides = copy.deepcopy(GUIDES_FIXTURE)
        self.write(GUIDES, json.dumps(self.guides))
        self.write("docs/tutorials/first.md", "# First")
        self.write("docs/tutorials/second.md", "# Second")
        self.write("examples/first.py", "print(1)")
        self.write("examples/second.py", "print(2)")
        self.write("data/shared.csv", "1,2")
        self.baseline = self.commit()

    @staticmethod
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    @staticmethod
    def write(path, content):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "Tutorial test fixture")
        return self.git("rev-parse", "HEAD")

    def changed(self, head):
        return difference(snapshot(self.baseline), snapshot(head))

    def eligible(self, candidate, latest, baseline, *, manual=False):
        return publication(candidate, latest, baseline, manual=manual)[0]

    def test_verification_only_publish_preserves_tutorial_inputs(self):
        self.assertFalse(self.eligible(self.baseline, self.baseline, self.baseline))
        needed, _ = publication(
            self.baseline, self.baseline, self.baseline, manual=False, verification_changed=True,
        )
        self.assertTrue(needed)
        self.assertEqual(difference(snapshot(self.baseline), snapshot(self.baseline))["entries"], {})

    def test_single_guide_and_referenced_example(self):
        self.write("docs/tutorials/first.md", "# First\n\nRevised prose")
        self.write("examples/first.py", "print(3)")
        changes = self.changed(self.commit())
        self.assertEqual(changes["entries"], {
            "tutorials/first": {
                "change": "changed",
                "metadata": False,
                "paths": ["docs/tutorials/first.md", "examples/first.py"],
            }
        })
        self.assertFalse(changes["navigation"])

    def test_shared_assets_refresh_each_consumer(self):
        self.write("data/shared.csv", "3,4")
        updated = self.commit()
        Path("data/shared.csv").unlink()
        deleted = self.commit()
        for revision in (updated, deleted):
            changes = self.changed(revision)
            self.assertEqual(set(changes["entries"]), {"tutorials/first", "tutorials/second"})
            for entry in changes["entries"].values():
                self.assertEqual(entry["paths"], ["data/shared.csv"])

    def test_rename_delete_and_add(self):
        Path("docs/tutorials/first.md").rename("docs/tutorials/renamed.md")
        Path("docs/tutorials/second.md").unlink()
        self.guides[0].update(slug="tutorials/renamed", source="docs/tutorials/renamed.md")
        self.guides.pop()
        self.write(GUIDES, json.dumps(self.guides))
        self.write("docs/tutorials/new.md", "# New")
        changes = self.changed(self.commit())
        self.assertEqual(
            {slug: detail["change"] for slug, detail in changes["entries"].items()},
            {"tutorials/first": "removed", "tutorials/renamed": "added", "tutorials/second": "removed"},
        )
        self.assertTrue(changes["navigation"])
        self.assertEqual(changes["unassigned"], ["docs/tutorials/new.md"])

    def test_metadata_and_navigation(self):
        self.guides[0]["description"] = "Updated description"
        self.guides.reverse()
        self.write(GUIDES, json.dumps(self.guides))
        changes = self.changed(self.commit())
        self.assertEqual(changes["entries"]["tutorials/first"]["paths"], [])
        self.assertTrue(changes["entries"]["tutorials/first"]["metadata"])
        self.assertTrue(changes["navigation"])

    def catalog_fixture(self):
        entries = [
            {
                "collection": "tutorial", "id": "step-1", "slug": "step-1",
                "title": "Numbered tutorial", "status": "implemented",
                "python": "examples/step1/step1.py", "page": None, "assets": [],
                "inputs": [{"path": "data/catalog.csv", "target": "shared.csv"}],
                "prerequisites": [],
                "upstream": {"documentation": "https://example.invalid/step-1"},
            },
            {
                "collection": "gallery", "id": "sample", "slug": "sample",
                "title": "Gallery sample", "status": "published",
                "python": "examples/gallery/sample.py", "page": "docs/code-gallery/sample.md",
                "assets": ["docs/code-gallery/sample.png"],
                "inputs": [{"path": "data/catalog.csv", "target": "shared.csv"}],
                "prerequisites": ["step-1"],
                "upstream": {"documentation": "https://example.invalid/gallery"},
            },
        ]
        for path in ("examples/step1/step1.py", "examples/gallery/sample.py",
                     "docs/code-gallery/sample.md", "docs/code-gallery/sample.png", "data/catalog.csv"):
            self.write(path, "Catalog fixture input")
        self.write(CATALOG, json.dumps({"schema_version": 1, "entries": entries}))
        return entries, self.commit()

    def test_catalog_tracks_referenced_inputs_for_tutorials_and_gallery(self):
        _, catalog_base = self.catalog_fixture()
        self.write("data/catalog.csv", "Updated input")
        self.write("docs/code-gallery/sample.png", "Updated plot")
        changes = difference(snapshot(catalog_base), snapshot(self.commit()))
        self.assertEqual(changes["entries"]["tutorials/step-1"]["paths"], ["data/catalog.csv"])
        self.assertEqual(changes["entries"]["code-gallery/sample"]["paths"],
                         ["data/catalog.csv", "docs/code-gallery/sample.png"])
        self.assertEqual(len(changes["entries"]), 2)
        self.assertEqual(changes["catalog_landings"], [])

    def test_runtime_test_only_change_keeps_trusted_pages_inputs(self):
        _, catalog_base = self.catalog_fixture()
        changed_test = "tests/integration/test_example.py"
        self.write(changed_test, "def test_fixture():\n    assert True\n")
        candidate = self.commit()
        before, after = snapshot(catalog_base), snapshot(candidate)
        self.assertEqual(before, after)
        self.assertEqual(select([changed_test], tutorials=before != after, revisions=(before, after)),
                         {"runtime"})
        self.assertFalse(self.eligible(candidate, candidate, catalog_base))

    def test_catalog_tracks_labels_on_both_ends_of_reading_links(self):
        entries, catalog_base = self.catalog_fixture()
        entries[0]["title"] = "Updated tutorial title"
        self.write(CATALOG, json.dumps({"schema_version": 1, "entries": entries}))
        changes = difference(snapshot(catalog_base), snapshot(self.commit()))
        self.assertEqual(changes["catalog_landings"], ["code-gallery", "tutorials"])
        self.assertEqual(set(changes["entries"]), {"tutorials/step-1", "code-gallery/sample"})
        for entry in changes["entries"].values():
            self.assertTrue(entry["metadata"])
            self.assertEqual(entry["paths"], [])

    def test_map_presentation_refreshes_pages_without_changing_execution_inputs(self):
        _, catalog_base = self.catalog_fixture()
        style = "site/src/components/TutorialMap.astro"
        self.write(style, "<style>section { color: teal }</style>")
        head = self.commit()
        before, after = snapshot(catalog_base), snapshot(head)
        self.assertEqual(before["entries"], after["entries"])
        self.assertEqual(difference(before, after)["unassigned"], [style])
        self.assertEqual(select([style], tutorials=True), {"docs"})
        self.assertTrue(self.eligible(head, head, catalog_base))

    def test_versioned_guides_track_one_script_and_renderer_edits_independently(self):
        guides = [{"id": name, "route": f"guides/{name}", "title": name, "description": name,
                   "status": "published", "source": f"examples/guides/{name}/guide.py",
                   "inputs": [], "related": [], "run_profile": {"command": "python guide.py"},
                   "expected_outputs": []} for name in ("one", "two")]
        self.write(GUIDES, json.dumps({"schema_version": 1, "entries": guides}))
        for guide in guides:
            self.write(guide["source"], "print(2)")
        base = self.commit()
        self.write(guides[0]["source"], "print(3)")
        changed = self.commit()
        diff = difference(snapshot(base), snapshot(changed))
        self.assertEqual(set(diff["entries"]), {"guides/one"})
        self.assertEqual(diff["entries"]["guides/one"]["paths"], [guides[0]["source"]])

        self.write("site/scripts/notebook-chapters.mjs", "Updated renderer")
        renderer = self.commit()
        diff = difference(snapshot(changed), snapshot(renderer))
        self.assertEqual(diff["entries"], {})
        self.assertEqual(diff["unassigned"], ["site/scripts/notebook-chapters.mjs"])
        self.assertTrue(self.eligible(renderer, renderer, changed))

        self.write("docs/reference/python.md", "An API-only edit")
        api = self.commit()
        self.assertEqual(snapshot(api), snapshot(renderer))

    def test_library_and_manual_changes(self):
        for path in ("README.md", "docs/reference/api.md", "runtime/solver.py",
                     "notebooks/unlisted.ipynb", "examples/unlisted.py", "tests/regression.py"):
            self.write(path, "Unrelated to tutorials")
        head = self.commit()
        self.assertEqual(snapshot(head), snapshot(self.baseline))
        self.assertFalse(self.eligible(head, head, self.baseline))
        self.assertTrue(self.eligible(head, head, self.baseline, manual=True))
        self.assertFalse(self.eligible(self.baseline, head, self.baseline, manual=True))

    def test_unrelated_push_does_not_cancel_or_duplicate_a_tutorial_update(self):
        self.write("examples/first.py", "print(3)")
        tutorial = self.commit()
        self.write("runtime/solver.py", "Unrelated change")
        later = self.commit()
        self.assertTrue(self.eligible(tutorial, later, self.baseline))
        # If the first attempt failed, the unrelated revision picks up the pending change.
        self.assertTrue(self.eligible(later, later, self.baseline))
        self.assertFalse(self.eligible(later, later, tutorial))

    def test_later_tutorial_and_successful_manual_deployments_prevent_rollback(self):
        self.write("examples/first.py", "print(3)")
        first = self.commit()
        self.write("examples/second.py", "print(4)")
        second = self.commit()
        self.assertFalse(self.eligible(first, second, self.baseline))
        self.assertEqual(len(self.changed(second)["entries"]), 2)
        self.assertTrue(self.eligible(second, second, self.baseline))
        self.write("docs/reference/manual.md", "# Updated manual")
        manual = self.commit()
        self.assertFalse(self.eligible(second, manual, manual))

    def test_api_only_publication_keeps_tutorial_inputs(self):
        self.write(GENERATOR, "# installed API extraction")
        baseline = self.commit()
        self.write("docs/reference/api/solve.md", "# dealii.solve\nMore examples.")
        updated = self.commit()
        self.assertEqual(snapshot(baseline), snapshot(updated))
        self.assertNotEqual(api_snapshot(baseline), api_snapshot(updated))
        self.assertTrue(self.eligible(updated, updated, baseline))
        self.assertFalse(self.eligible(baseline, updated, self.legacy))
        self.write("tests/native/no_reference_effect.cc", "// testing only")
        unrelated = self.commit()
        self.assertEqual(api_snapshot(updated), api_snapshot(unrelated))
        self.assertTrue(self.eligible(updated, unrelated, baseline))
        self.assertFalse(self.eligible(unrelated, unrelated, updated))
        self.write(DIMENSION_CAPABILITIES, '{"evidence": []}')
        capabilities = self.commit()
        self.assertEqual(snapshot(unrelated), snapshot(capabilities))
        self.assertNotEqual(api_snapshot(unrelated), api_snapshot(capabilities))
        self.assertTrue(self.eligible(capabilities, capabilities, unrelated))

    def test_cold_start(self):
        self.assertTrue(self.eligible(self.baseline, self.baseline, None))
        self.assertTrue(self.eligible(self.baseline, self.baseline, self.legacy))


    def test_discovered_catalog_tracks_add_edit_and_rename(self):
        repository = Path(__file__).resolve().parents[1]
        for file in (CATALOG, "site/catalog/upstream.json"):
            self.write(file, (repository / file).read_text(encoding="utf-8"))
        source = "examples/step104/step104.py"
        sibling = "examples/step2/step2.py"
        code = '# %% [markdown]\n# # Discovered title\n# %% id="result"\nprint(42)\n'
        self.write(sibling, code)
        self.write("examples/step6/step6.py", '"""Original numerical driver."""\nprint(6)\n')
        base = self.commit()
        self.assertIsNone(snapshot(base)["entries"]["tutorials/step-6"]["metadata"]["python"])

        self.write(source, code)
        head = self.commit()
        self.assertEqual(self.git("diff", "--name-only", base, head), source)
        before, after = snapshot(base), snapshot(head)
        metadata = after["entries"]["tutorials/step-104"]["metadata"]
        self.assertEqual(metadata["prerequisites"], ["step-22", "step-64"])
        self.assertEqual(metadata["title"], "Discovered title")
        self.assertEqual(difference(before, after)["entries"]["tutorials/step-104"]["paths"], [source])
        self.assertEqual(before["entries"]["tutorials/step-2"], after["entries"]["tutorials/step-2"])
        self.assertIn("notebook_generation", select([source], tutorials=True, revisions=(before, after)))
        self.assertTrue(self.eligible(head, head, base))
        self.assertFalse(self.eligible(head, head, head))

        self.write(source, code.replace("42", "43"))
        edited = self.commit()
        delta = difference(after, snapshot(edited))
        self.assertEqual(set(delta["entries"]), {"tutorials/step-104"})
        self.assertFalse(delta["entries"]["tutorials/step-104"]["metadata"])

        Path(source).rename(Path(source).with_name("helper.py"))
        deleted = self.commit()
        removed = snapshot(deleted)
        self.assertIsNone(removed["entries"]["tutorials/step-104"]["metadata"]["python"])
        self.assertIn("notebook", select([source], tutorials=True, revisions=(after, removed)))

    def test_gallery_source_and_conventional_assets(self):
        repository = Path(__file__).resolve().parents[1]
        for file in (CATALOG, "site/catalog/upstream.json"):
            self.write(file, (repository / file).read_text(encoding="utf-8"))
        base = self.commit()
        gallery = "examples/gallery/MCMC-Laplace/"
        self.write(gallery + "MCMC-Laplace.py", "# %% [markdown]\n# # Local Gallery title\n# %%\nprint(12)\n")
        self.write(gallery + "assets/data.txt", "3 4")
        after = snapshot(self.commit())
        entry = after["entries"]["code-gallery/mcmc-laplace"]["metadata"]
        self.assertEqual(entry["title"], "Local Gallery title")
        self.assertEqual(entry["upstream"]["authors"], ["Wolfgang Bangerth"])
        self.assertIn("code_gallery_MCMC_Laplace.html", entry["upstream"]["documentation"])
        self.assertEqual(entry["inputs"][0]["target"], "assets/data.txt")
        self.assertEqual(entry["inputs"][0]["path"], gallery + "assets/data.txt")
        self.assertIn("code-gallery/mcmc-laplace", difference(snapshot(base), after)["entries"])


    def test_rejects_bad_pins_ids_and_metadata_without_running_source(self):
        repository = Path(__file__).resolve().parents[1]
        for file in (CATALOG, "site/catalog/upstream.json"):
            self.write(file, (repository / file).read_text(encoding="utf-8"))
        percent = '# %% [markdown]\n# # Candidate\n# %%\nraise RuntimeError("planner ran this")\n'
        source = "examples/step104/step104.py"
        self.write(source, percent)
        self.assertEqual(snapshot(self.commit())["entries"]["tutorials/step-104"]["metadata"]["python"], source)

        for file, contents, error in (
            ("examples/step52/step52.py", percent, "absent from the pinned tutorial inventory"),
            ("examples/step0104/step0104.py", percent, "absent from the pinned tutorial inventory"),
            ("examples/step104/notebook.json", '{"inputs": [{"path":"../outside"}]}', "invalid input"),
            ("examples/step3/step3.py", "# %% [markdown]\n# Missing heading\n", "level-one heading"),
        ):
            with self.subTest(file=file):
                self.write(file, contents)
                with self.assertRaisesRegex(ValueError, error):
                    snapshot(self.commit())
                Path(file).unlink()

        self.write("site/catalog/upstream.json", "{}")
        with self.assertRaisesRegex(ValueError, "inventory is out of date"):
            snapshot(self.commit())


class PullRequestSelectionTest(unittest.TestCase):
    def test_registered_inputs_are_real_files(self):
        root = Path(__file__).resolve().parents[1]
        for path in registered_paths():
            self.assertTrue((root / path).is_file(), path)

    def test_preserves_other_suites(self):
        self.assertEqual(select(["runtime/solver.py"]), {"runtime", "notebook"})
        self.assertEqual(select(["examples/unlisted.py"]), {"runtime"})
        self.assertEqual(select(["notebooks/Start.ipynb"]), {"notebook"})
        self.assertEqual(select(["notebooks/Poisson.ipynb"]), {"notebook", "docs"})
        self.assertEqual(select(["docs/tutorials/poisson.md"]), {"docs"})
        self.assertEqual(select(["docs/reference/python.md"]), {"docs", "runtime"})
        self.assertEqual(select(["docs/reference/api/solve.md"]), {"docs"})
        self.assertEqual(select([GENERATOR]), {"compiler", "runtime", "docs"})
        self.assertEqual(select([DIMENSION_CAPABILITIES]), {"runtime", "docs"})
        self.assertEqual(select(["runtime/python/dealii/grid_in.py"]), {"runtime", "notebook", "docs"})
        self.assertEqual(select([".github/dependencies/action.yml"]), {"dependencies"})
        self.assertEqual(select([".github/dependencies/pull-image.sh"]),
                         {"dependencies", "runtime", "notebook"})
        self.assertEqual(select([".github/workflows/notebook-check.yml"]), {"notebook"})
        self.assertEqual(select(["docker/Dockerfile"]), {"runtime", "notebook", "docs"})
        self.assertEqual(select(["compiler/pyproject.toml"]),
                         {"compiler", "runtime", "notebook", "dependencies", "docs"})
        self.assertEqual(select(["examples/poisson/poisson.py"]), {"runtime", "docs"})
        self.assertIn("notebook", select(["site/catalog/catalog.json"]))
        self.assertEqual(select(["scripts/notebook_execution.py"]),
                         {"notebook", "notebook_generation"})
        self.assertEqual(select(["data/old-name.csv", "data/new-name.csv"], tutorials=True),
                         {"docs"})

    def test_notebook_image_tracks_runnable_catalog_sources_and_inputs(self):
        with TemporaryDirectory() as directory:
            repository = Path(directory)
            catalog = repository / CATALOG
            catalog.parent.mkdir(parents=True)
            catalog.write_text(json.dumps({"entries": [
                {"id": "demo", "slug": "demo", "collection": "gallery",
                 "status": "published", "python": "examples/gallery/demo/run.py",
                 "inputs": [{"path": "examples/shared/mesh.msh"}]},
                {"id": "step-2", "slug": "step-2", "collection": "tutorial",
                 "status": "planned", "python": "examples/step2/step2.py", "inputs": []},
            ]}))
            guides = repository / GUIDES
            guides.parent.mkdir(parents=True)
            guides.write_text(json.dumps({"schema_version": 1, "entries": [
                {"id": "one", "route": "guides/one", "related": [],
                 "status": "published", "source": "examples/guides/one/guide.py",
                 "inputs": [{"path": "examples/guides/one/data.txt"}]},
                {"id": "legacy", "route": "tutorials/legacy", "related": [],
                 "status": "static", "source": "docs/tutorials/legacy.md", "inputs": ["examples/helper.py"]},
            ]}))
            for path in ("examples/gallery/demo/run.py", "examples/shared/mesh.msh",
                         "examples/guides/one/guide.py", "examples/guides/one/data.txt"):
                self.assertTrue(affects_notebook_image_inputs({path}, repository))
            for path in ("examples/step2/step2.py", "examples/unlisted.py", "examples/helper.py", "runtime/solver.py"):
                self.assertFalse(affects_notebook_image_inputs({path}, repository))


class DeploymentBaselineTest(unittest.TestCase):
    def test_ignores_failed_skipped_and_other_workflows(self):
        base = "https://github.com/dealii/py-dealii"
        sha = "a" * 40
        deployments = [
            {"id": number, "ref": "main", "environment": "github-pages", "sha": sha}
            for number in range(4, 0, -1)
        ]
        run = {
            "path": ".github/workflows/pages.yml",
            "head_branch": "main",
            "head_sha": sha,
            "event": "push",
            "head_repository": {"full_name": "dealii/py-dealii"},
        }
        job = {"head_sha": sha, "steps": [
            {"name": "Deploy to GitHub Pages", "conclusion": "success"},
        ]}
        responses = {
            "deployments?environment=github-pages&ref=main": deployments,
            "deployments/4/statuses": [{"state": "failure"}],
            "deployments/3/statuses": [
                {"state": "success", "log_url": f"{base}/actions/runs/30/job/300"},
            ],
            "deployments/2/statuses": [
                {"state": "success", "log_url": f"{base}/actions/runs/20/job/200"},
            ],
            "deployments/1/statuses": [
                {"state": "inactive"},
                {"state": "success", "log_url": f"{base}/actions/runs/10/job/100"},
            ],
            "actions/runs/30": run,
            "actions/runs/20": {**run, "path": ".github/workflows/other.yml"},
            "actions/runs/10": run,
            "actions/jobs/300": {**job, "run_id": 30, "steps": []},
            "actions/jobs/100": {**job, "run_id": 10, "run_attempt": 3},
        }

        def request(path, *, paginate=False):
            response = responses[path]
            self.assertEqual(paginate, isinstance(response, list))
            return response

        self.assertEqual(last_publication(request), Deployment(sha, "10", 3))
        self.assertEqual(last_publication(request).artifact, "pages-reuse-3")
        responses["actions/jobs/100"]["steps"] = []
        self.assertIsNone(last_publication(request))


class RequiredChecksTest(unittest.TestCase):
    @staticmethod
    def run_gate(workflow, results):
        path = Path(__file__).parent / "workflows" / workflow
        script = path.read_text().rsplit("python3 - <<'PY'\n", 1)[1].rsplit("PY", 1)[0]
        return subprocess.run([sys.executable, "-c", dedent(script).strip()], capture_output=True,
                              env={**os.environ, "RESULTS": json.dumps(results)}).returncode

    def test_protected_aggregate_requires_each_selected_suite(self):
        selected = {name: "false" for name in ("compiler", "runtime", "notebook",
                                                "notebook_generation", "docs", "dependencies")}
        selected["docs"] = "true"
        results = {name: {"result": "success" if enabled == "true" else "skipped"}
                   for name, enabled in selected.items()}
        results["changes"] = {"result": "success", "outputs": selected}
        self.assertEqual(self.run_gate("pr.yml", results), 0)
        for actual in ("skipped", "failure", "cancelled"):
            self.assertNotEqual(self.run_gate("pr.yml", {**results, "docs": {"result": actual}}), 0)
        del results["docs"]
        self.assertNotEqual(self.run_gate("pr.yml", results), 0)

    def test_documentation_gate_requires_both_api_producers_and_build(self):
        jobs = ("inputs", "execution", "api-compiler", "build")
        results = {name: {"result": "success"} for name in jobs}
        for execute in ("true", "false"):
            results["inputs"]["outputs"] = {"execute": execute}
            self.assertEqual(self.run_gate("docs.yml", results), 0)
            for name in jobs:
                for actual in ("skipped", "failure", "cancelled"):
                    self.assertNotEqual(self.run_gate("docs.yml", {**results, name: {"result": actual}}), 0)
        del results["api-compiler"]
        self.assertNotEqual(self.run_gate("docs.yml", results), 0)
