# Tutorial and Code Gallery catalog

The versioned [catalog](catalog.json) is shared by the manual, notebook
conversion and change selection. The [JSON schema](schema.json) describes the
file format. The [validator](validate.mjs) also checks the reading graph, pinned
URLs, and repository paths. A normal site build uses only checked-in files.

## Add or update a port

Start with the [minimal planned entry](fixtures/minimal.json). Update the
existing entry for a port. Use the original `step-N` ID for a numbered tutorial
and the case-sensitive upstream directory name for a Gallery project. The slug
is stable and globally unique. Its page route is `tutorials/<slug>/` or
`code-gallery/<slug>/`. The catalog reads prerequisite IDs across both
collections and derives the follow-ups.

- A `planned` entry can use `null` for `python` and `run_profile`. Its manual
  links open the original documentation and source.
- An `implemented` entry has a runnable script and a `run_profile.command`.
  Put tutorial scripts in `examples/stepN/stepN.py` and Gallery drivers under
  `examples/gallery/<ID>/`. The command runs from the staged bundle directory.
  The manual links to the runnable source.
- A `published` entry also has a `page` under `docs/tutorials/` or
  `docs/code-gallery/`. Start the Markdown with a top-level heading. It lists
  expected outputs by stable notebook cell ID and kind. Declare local files
  that the chapter needs in `assets` under the same documentation root. The
  site links to the chapter and inserts the original links under its title.

Use repository-relative POSIX paths for `python`, `page`, `assets` and each
`inputs[].path`. Inputs may be shared under `examples/`. Give each input a
bundle-relative `target` and an `attribution` with its provenance. For step-5,
register `examples/step5/circle-grid.inp` with target `circle-grid.inp` when the
input is staged. Register the accompanying provenance and license files as
inputs so they travel with the mesh.
Consumers should include the source, inputs, page and assets when checking
which entries changed. Use the `implemented` and `published` states for
conversion. Keep changes to titles, links and prerequisites available for
rendering even when executable inputs stay the same.

The baseline inventories contain 91 tutorials and 32 Gallery projects, with
120 and 59 reading links respectively. The three existing Python guides are
listed on the Tutorials landing page. They have their own routes and are
outside these upstream inventories.

## Refresh the pinned inventory

From the repository root, save the tracker, pinned repositories, and
versioned documentation indices. Use the values in [upstream.json](upstream.json)
when deliberately updating a pin.

```sh
mkdir -p build/catalog-upstream
gh issue view 67 --repo dealii/py-dealii --json body --jq .body > build/catalog-upstream/tracker.md
curl -fLSs https://codeload.github.com/dealii/dealii/tar.gz/refs/tags/v9.8.0 -o build/catalog-upstream/tutorials.tar.gz
curl -fLSs https://codeload.github.com/dealii/code-gallery/tar.gz/23740c7288d076a46f6e9566cc914dd6a36f37cb -o build/catalog-upstream/gallery.tar.gz
curl -fLSs https://dealii.org/9.8.0/doxygen/deal.II/Tutorial.html -o build/catalog-upstream/tutorials.html
curl -fLSs https://dealii.org/9.8.0/doxygen/deal.II/CodeGallery.html -o build/catalog-upstream/gallery.html
python3 site/catalog/refresh.py \
  --tracker build/catalog-upstream/tracker.md \
  --tutorial-archive build/catalog-upstream/tutorials.tar.gz \
  --gallery-archive build/catalog-upstream/gallery.tar.gz \
  --tutorial-index build/catalog-upstream/tutorials.html \
  --gallery-index build/catalog-upstream/gallery.html
```

The command matches the tracker against the archives and published indices.
It compares the reading links with the source metadata and reports a unified
diff with a nonzero exit when the catalog would change. Pass `--write` after
reviewing the diff. The refresh preserves local port metadata, slugs and
topics. The Gallery uses titles from the pinned source. For example, the
Gallery index spells the last word of the Swift-Hohenberg entry “Solve”.
The source title ends in “Solver”. The book directory contains only a README
and is excluded.

Run the same build and tests as the documentation PR suite. Test both
`PY_DEALII_BASE=/py-dealii/` and `PY_DEALII_BASE=/` with the same base for the
build and tests. Verify changed external links separately.
