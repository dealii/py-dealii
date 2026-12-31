# Tutorial and Code Gallery catalog

For a numbered tutorial, add `examples/stepN/stepN.py`, where N is a number
in the pinned deal.II inventory. For the Code Gallery use
`examples/gallery/<ID>/<ID>.py`, with the exact upstream project ID including
case. The script is the only file a standard chapter requires. The PR converts,
runs and previews the notebook. A successful build on upstream main publishes
the chapter and verified downloads to Pages and includes it in the notebook
image's Start index.

The [offline inventory](catalog.json) is generated from
[pinned deal.II and Code Gallery sources](upstream.json). Using upstream's
`steps.pl` conventions, it reads `doc/tooltip` and `doc/kind` and resolves the
whitespace-separated IDs in `doc/builds-on`, including continuation lines.
It also reads Gallery titles, authors and dependencies, and
preserves upstream licensing and attribution. The current pins include 91
tutorials and 32 Gallery programs. Reading prerequisites help readers choose
where to start and have no effect on execution or publication.

`python3 scripts/tutorial_catalog.py` combines the inventory with the source
tree. It derives Python paths, titles, status and reverse reading links.
The effective catalog also adds original lessons and guides. Pages, notebook
generation, the image and the PR/Pages planners use those same records. The planners read Git tree contents when comparing revisions and
never import or run a chapter. A local percent script supplies the chapter
title. Other entries retain their original upstream links. The plain Step-6
driver, support modules and input-only directories do not define chapters.

For an original lesson or a guide, add one percent script in
`examples/native/<slug>/` or `examples/guides/<slug>/`. The catalog exposes the
lesson as `native/<slug>` and publishes it at `/native-tutorials/<slug>/`.
Guides keep their standalone URLs. Plain helpers and underscore-prefixed
modules are ignored. Two candidate percent scripts in one directory are an
error. Optional adjacent metadata controls description, order and related
chapter links. See [Add a native tutorial or a guide](../README.md#add-a-native-tutorial-or-a-guide).

## Refresh the pinned inventory

Update [upstream.json](upstream.json) and run
`python3 site/catalog/refresh.py --write`. When the pins change, the refresh
resolves the release tag to its pinned commit, downloads both archives by
commit and regenerates the cache. CI regenerates and checks the inventory on
PRs that change the pins, cache or extraction code. For offline regeneration
with saved commit-addressed archives, run:

```sh
python3 site/catalog/refresh.py \
  --tutorial-archive /path/to/dealii-commit.tar.gz \
  --gallery-archive /path/to/code-gallery-commit.tar.gz
```

Add `--write` to update the file. Normal builds use the versioned cache
offline. A pin mismatch is an error.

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
to the bundle directory. Files under a chapter's sibling `assets/`
directory are staged under that same relative path. For shared files, data
licenses, run profiles and independent output checks, add an optional sibling
`notebook.json` with `inputs`, `run_profile` or `expected_outputs`. Each
input gives a repository-relative `path`, bundle-relative `target` and
`attribution`. See [Step-5's input attribution](../../examples/step5/notebook.json)
and [Step-1's checks](../../examples/step1/notebook.json). The default command
runs the Python script with no arguments.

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
python scripts/generate_notebooks.py --all --output build/downloads
python scripts/generate_notebooks.py --all --output build/downloads --check
```

Use `--gallery ID`, `--native SLUG` or `--guide SLUG` to select an individual example. `--all` includes
entries with status `implemented` or `published`, and an all-planned catalog
produces zero bundles. Conversion works with nbformat alone. Run the staged
script separately to validate its behavior with the declared dependencies.
The repository ignores `build/`.

Check mode compares the expected bundle bytes and reports missing, changed and
unexpected files. Any difference yields exit status 1. A single-entry check
inspects that bundle. An all-entry check also finds obsolete bundles under
`tutorial/`, `gallery/`, `native/` and `guide/`. Use a fresh output directory for a clean rebuild
after removing entries or changing staged filenames. Regular generation
updates the expected files and preserves other files.

### Bundle contract

The conversion output root contains `<collection>/<slug>/`. Collection
directory names are the literal catalog values `tutorial`, `gallery`, `native` and `guide`.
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
