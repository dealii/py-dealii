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

## Author and generate notebooks

Use a UTF-8 English Python script with
[Jupytext percent cells](https://jupytext.readthedocs.io/en/latest/formats-scripts.html#the-percent-format).
Write a first Markdown cell with a level-one title, then alternate explanation
and ordinary Python as needed. The generator inserts the catalog's original
chapter and pinned source links directly under the title.

```python
# %% [markdown] id="intro"
# # Example title
#
# Evaluate $f(x) = x^2$ at $x = 3$.

# %% id="result"
x = 3
print(x**2)
```

Put each marker at the beginning of a line. Start Markdown lines with
`# ` and use `#` for blank Markdown lines. A comment header may precede the
first marker. Each code cell must contain complete Python statements. Shared
variables and imports can carry forward between cells. Use file paths relative
to the bundle directory and declare every required data or helper file in
`inputs`. Run the resulting script from that directory using its catalog
`run_profile.command`.

Use an explicit `id="..."` for any cell referenced
by `expected_outputs`. IDs accept one to 64 ASCII letters, digits, underscores
or hyphens and must be unique within the notebook. The generated default
`cell-N` IDs follow cell position. Keep the explicit ID when moving a cell
that has downstream references.

Install the lightweight tooling into a Python environment, then run from the
repository root.

```sh
python -m pip install -r scripts/requirements-notebooks.txt
python scripts/generate_notebooks.py --step 1 --output build/downloads
python scripts/generate_notebooks.py --gallery MCMC-Laplace --output build/downloads
python scripts/generate_notebooks.py --all --output build/downloads
python scripts/generate_notebooks.py --all --output build/downloads --check
```

The two named commands require runnable ports for those IDs. `--all` includes
entries with status `implemented` or `published`, and an all-planned catalog
produces zero bundles. Conversion works with nbformat alone. Run the staged
script separately to validate its behavior with the declared dependencies.
The repository ignores `build/`.

Check mode compares the expected bundle bytes and reports missing, changed and
unexpected files. Any difference yields exit status 1. A single-entry check
inspects that bundle. An all-entry check also finds obsolete bundles under
`tutorial/` and `gallery/`. Use a fresh output directory for a clean rebuild
after removing entries or changing staged filenames. Regular generation
updates the expected files and preserves other files.

### Bundle contract

The conversion output root contains `<collection>/<slug>/`. Collection
directory names are the literal catalog values `tutorial` and `gallery`.
They are independent of chapter routes. A Pages download root can mount the
same tree at `/downloads/<collection>/<slug>/`, and the notebook image can
stage the same bundle without rebasing relative paths.

Each bundle contains the exact Python source under its original basename,
a notebook with the same stem and an `.ipynb` suffix, the declared inputs
under their `target` paths, and `manifest.json`. The converted notebook uses
nbformat 4, a `python3` kernel, empty outputs and null execution counts.
Its cells follow script order.

The manifest uses `schema_version: 1` and `stage: "converted"`. Its `entry`
holds `collection`, `id` and `slug`. The `source`, `notebook` and each
`inputs` record contain a bundle-relative POSIX `path` and a lowercase hex
`sha256` of the exact staged bytes. `source` and `inputs` records carry the
catalog's `repository_path` for change selection. Input records also retain
`attribution`. The manifest preserves the catalog `run_profile`. Consumers
can check source and input digests independently of the notebook digest.
Execution can build its own cache key from the code cell contents, input
digests, run profile and execution environment. Use the complete notebook
digest for rendering and download verification. Pages and the image should
publish bundles with the execution verification metadata from the execution
stage.

The execution worker can import `scripts.generate_notebooks` from the
repository root. `convert(entry, source_text)` returns a validated notebook
object. `build_bundle(entry, repository)` returns a mapping of bundle-relative
filenames to bytes, including the manifest. `bundle_path(entry)` gives the
bundle directory relative to the output root. These callables have no
filesystem writes. `build_bundle` reads only the source and declared inputs.

### Execute and verify a release bundle

Use a Python environment with the entry's runtime packages installed. For
PyVista, use the notebook image's pinned VTK and PyVista versions and Mesa
OSMesa setup. Execution also supports a headless EGL renderer selected through
`VTK_DEFAULT_OPENGL_WINDOW`.

```sh
python -m pip install -r scripts/requirements-notebook-execution.txt
python scripts/generate_notebooks.py --step 1 --execute --output build/published
python scripts/generate_notebooks.py --step 1 --execute --output build/published --check
python scripts/generate_notebooks.py --gallery MCMC-Laplace --execute --output build/published
python scripts/generate_notebooks.py --all --execute --output build/published
python scripts/generate_notebooks.py --step 1 --execute --profile full --output build/reference
```

The runner starts a fresh kernel using the invoking interpreter for each
entry. It stages the script and declared inputs in a temporary working
directory and starts the kernel with Unix sockets. Imports resolve in the
staged directory and the installed environment. Only the bundle files are published. Use trusted tutorial source.
The short profile defaults to 60 seconds of total wall time, a 60-second
kernel CPU limit, one thread for common numerical libraries, and a 4096 MiB
address-space limit on POSIX. Override these settings in
`run_profile.execution`. Provide `run_profile.full` for `--profile full`. Each
profile can set `args`, `timeout_seconds`, `threads`, `memory_mib` and `checks`.
Arguments follow the staged script basename in `sys.argv`. Keep arguments and
source suitable for publication. Provide defaults for a normal Jupyter
restart where the kernel supplies its own arguments. Run the standalone
`run_profile.command` as a separate author check.

Declare required output kinds and cell IDs in `expected_outputs`. Use stdout
for a brief result, HTML tables with row and column labels, LaTeX for display
math, and inline PNGs for figures. Use PyVista's static backend with off-screen
rendering, as in the notebook image. For captions or alternative text, use
nearby Markdown or set `alt` and `caption` in the output's `image/png` metadata.
Widget-only output fails verification. The runner retains supported rich
output, drops widget state and transient metadata, and removes common
credential and machine path patterns from saved output. Keep sensitive data
out of tutorial outputs, including figure pixels.

To verify a measurement, declare a profile check such as
`{"cell": "report", "name": "mean_square", "expected": 4.25, "atol": 1e-12, "rtol": 1e-12}`.
In the producing cell, display the measured value from the calculation using
`display({"application/json": {"mean_square": value}}, raw=True)`. Keep the
visible numerical table or text alongside that machine-readable output.
A missing, ambiguous, nonfinite or out-of-tolerance measurement fails the
run. The [execution fixture](../../scripts/tests/fixtures/notebook_execution/step1.py)
shows a staged helper and data file, labeled table, math and a static plot.

The [executed manifest schema](executed-manifest.schema.json) retains the
converted bundle identity and source/input digests. It sets `stage` to
`executed` and records the digest of the executed notebook. `outputs` lists the
saved output kinds by cell ID in cell order. `execution` records the selected
profile, effective settings, interpreter and installed package versions,
execution tools, and numerical checks with their measured values. Consumers
can check digests and read outputs without a running kernel. Use separate
output roots for converted, short and full artifacts.

`--execute --check` verifies an existing bundle against current source,
inputs, profile, environment and runner versions. It checks the notebook digest, cell
sources and counts, saved outputs and declared tolerances without starting
a kernel. It also reports unexpected files. Use a fresh output directory when
renaming a staged file. Failed execution leaves the output tree as it was.
