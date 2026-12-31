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

## Write a task guide

Use the title to identify one reader task. State the smallest useful inputs,
show one short Python sequence, and explain either its visible output or its
side effect. Keep comparisons and verification outside the reader download.

For the four core recipes set `order` to 10 for UFL assembly, 20 for manual
cell loops, 30 for local UFL assembly and 40 for visualization and export.
Guides with order 100 or above are specialized; 100 is the default.
Set `related` in the same directory's `notebook.json` to a worked tutorial
section, for example `["step-3#assemble-the-system"]` or
`["native/adaptive-poisson#notebook-solve"]`. Choose a unique, simple Markdown
heading or use an explicit cell ID. Core recipes require a section that exists
in a published tutorial. Verify that it demonstrates the advertised method.

The generator renders **See it in a tutorial** in the saved notebook and the
manual. The notebook has canonical web URLs and the manual applies its
configured project prefix. Existing unqualified reading links are displayed
as related chapters. Move or rename a linked heading together with its guide
annotation. Link edits refresh the rendered notebook and HTML while preserving
unchanged execution results.

The existing Poisson, compiler and Dimensions pages retain their URLs and
downloads. The derived-field recipe extends Step 3's scalar output with
derived output; the Gmsh recipe complements Step 5's grid import with a
different input source. The flux-jump and solution-transfer recipes extend
Step 6's adaptive cycle. The stress recipe remains the worked hyperelasticity
reference while the corresponding numbered port is pending. Keep these
specialist URLs and provenance when moving a longer worked example into a
native lesson. Link a recipe to a worked section when the lesson demonstrates
its operation, and keep the existing comparison checks until external tests
cover them.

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

Use ordinary Python output and standard notebook displays. A final expression
such as `u.plot(show_edges=True)` or a normal Matplotlib figure is captured
without a display helper in the script. Describe figures in nearby Markdown.
The runner supplies fallback alternative text using the cell ID, preserves
existing image labels, drops transient widget state and sanitizes saved output.
Shared execution configuration selects headless rendering. Widget-only and
empty output fail verification, even when no `expected_outputs` are declared.
Use `expected_outputs` only when particular cells must supply particular
output kinds.

### Verify the lesson outside the bundle

Keep the numerical reference, tolerance, alternate implementations, assertions
and full runs under `tests/`. Run the actual percent script with the installed
packages in an isolated temporary working directory. Stage its declared inputs
under the same relative paths as the download. Inspect the quantities or files
the script naturally produces. For example, copy the exact source to pytest's
`tmp_path`, set the working directory with `monkeypatch.chdir`, and capture the
module's variables with `runpy.run_path(..., run_name="__main__")`. When the
lesson imports local modules or requires process isolation, run in a subprocess
with the staged directory on its import path. If an API observation is needed,
record a public call in the test while still executing the lesson. Tests must
never add cells, helper imports, or artificial results to the reader bundle.

The [plain plotting fixture](../../tests/documentation/fixtures/teaching_curve.py)
is exercised by both the notebook and HTML preview and the
[external numerical test](../../tests/documentation/test_teaching_source.py).
The test deliberately changes the data calculation and confirms the oracle
rejects the result even though the figure still renders. Runtime CI runs tests
under `tests/`, and test-only edits do not change tracked Pages inputs.

Legacy chapters and guides retain their profile checks and corresponding JSON
measurements until their external tests cover the same behavior. Keep the
existing input, result and integrity checks while moving comparisons and
renderer plumbing to their intended locations.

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
