# py-dealii documentation site

Use Python 3 and the Node 24 version in [`.node-version`](.node-version).
Generate the [verified chapter bundles](#preview-and-verify-executed-chapters)
before building the site. From the repository root, install from the
lockfile, build and test the static output, then preview it under the
project prefix.

```sh
npm ci --prefix site
export PY_DEALII_NOTEBOOKS="$PWD/build/published"
npm run build --prefix site
npm test --prefix site
npm run preview --prefix site
```

Open [the local home page](http://127.0.0.1:4321/py-dealii/) or load the
[Poisson tutorial](http://127.0.0.1:4321/py-dealii/tutorials/poisson/) directly.
Use `npm run dev --prefix site` when editing the site. The production build
writes to `site/dist/`. It reads the verified bundles using Python’s standard
library. Kernel execution runs separately.
Starlight builds the Pagefind index from the rendered pages. Fonts and math
styles are bundled locally.

Set `PY_DEALII_BASE=/` to build for a root deployment or supply another
absolute URL path. Use the same value for building, testing and previewing.
`PY_DEALII_SITE_URL` optionally sets the deployment origin for canonical
metadata. The default preview uses `/py-dealii/`.

## Publishing

The [public manual](https://dealii.github.io/py-dealii/) uses the project
prefix `/py-dealii/`. The repository's **Settings → Pages → Source** is set
to **GitHub Actions**. The production workflow sets the verified Pages
origin to `https://dealii.github.io`.

On a pull request, [Pull request checks](https://github.com/dealii/py-dealii/actions/workflows/pr.yml)
selects the documentation suite for tutorial inputs, other manual content and
site infrastructure. Runtime and compiler inputs that affect executed
chapters also select the site build. The suite
builds the static site, checks links and anchors, and uses Astro preview to
check direct page requests, local assets, search and the custom 404. Download
`documentation-preview` from the PR run to inspect the site.

[Publish documentation](https://github.com/dealii/py-dealii/actions/workflows/pages.yml)
compares each upstream `main` revision with the last successful Pages
deployment. Chapter sources, declared inputs, execution dependencies and
tutorial navigation can trigger automatic publication. A standalone change elsewhere
in the manual becomes public with the next tutorial publication or a manual
rebuild. No PR preview supplies Pages artifacts.

For a manual full rebuild, use **Publish documentation → Run workflow** and
select `main`, or run this command.

```sh
gh workflow run pages.yml -R dealii/py-dealii --ref main
```

Pages compares tutorial inputs to the Git tree of the last successful
upstream Pages deployment. Unchanged inputs skip execution, build and deploy.
The workflow serializes eligible builds and rechecks the planned tutorial digest
before uploading the site and again before deploying. An unrelated push can
carry a pending tutorial change without invalidating an eligible build. If the
tutorial inputs change again, the next eligible run includes all changes since
the last successful deployment. The live `tutorial-publication.json` records
the deployed commit and tutorial digest.

The offline execution job uses the pinned notebook runtime built from the
checkout and stages complete short-profile bundles for published chapters.
An execution key covers the code cells, staged input bytes and paths, profile,
verification settings, execution tools and native environment. The build always
converts the current chapter and validates reused outputs against it. Edits to
Markdown captions, notes or original links update the notebook and downloads
without a numerical rerun. Captions produced by Python are part of the code.
Automated Pages publication uses the short profile. Run a chapter's declared full
profile separately when verifying a long reference calculation.

The static job reuses cached chapter body and download rendering when the current
presentation inputs, verified bundle, renderer and URL prefix match. Astro
assembles the complete site, including navigation, assets and a fresh Pagefind
index, from the current catalog. Removed entries and renamed download paths
fall out of the new artifact. A PR preview and an automatic Pages run can start
from the same last successful upstream Pages artifact. Each stages its own
current outputs. Only the successful upstream deployment makes its reuse
artifact eligible for later builds.

The plan summary lists the baseline, tutorial digest, affected entries and
navigation changes. Execution and static build jobs report chapter hits,
misses and wall times. The PR selection job logs the same entry and path
comparison against the PR base. To inspect two local commits, run this
command from the repository root.

```sh
python3 .github/tutorial_changes.py BASE HEAD
```

A missing or expired reuse artifact starts a cold build. A corrupt or stale
chapter result is rebuilt and checked. A failed stage leaves the deployed
baseline in place. To recover, inspect the failing job and dispatch on current
upstream `main`. Manual dispatch ignores the cache and requires the exact
current revision, so it also picks up changes elsewhere in the manual. Verify
the deployed digest, the [public home page](https://dealii.github.io/py-dealii/)
and a changed and unchanged chapter after deployment.

## Publish a sequence of physical states

A chapter can opt into rendering its accepted states by adding `time_series`
under `run_profile` in its existing `notebook.json`. The percent script is
still the published source. It only writes simulation results.

```json
{
  "run_profile": {
    "time_series": {
      "pvd": "output/wave.pvd",
      "scalar": "pressure",
      "association": "point",
      "title": "Pressure and fixed detectors",
      "time_unit": "s",
      "view": "xy",
      "markers": [[0.35, 0.4], [0.65, 0.4]]
    }
  }
}
```

Write one relative VTU or PVTU reference per accepted state, in strictly
increasing physical time. Keep PVTU piece paths relative to their record. On
MPI chapters, complete the collective snapshot and piece writes before rank
zero finalizes the series index. A two-coordinate marker uses zero as its
third coordinate. Choose `xy`, `xz`, `yz` or `isometric` as the camera view.
Use `association: "cell"` for a cell diagnostic. An optional `cell` names
the destination code cell ID. Without it, the renderer uses the last executed
code cell, including `mpi-run` for an MPI notebook.

The executor reads the series after the kernel finishes. It renders all
accepted states with one camera, bounds and scalar range, and labels the first,
middle and last states as PNGs. The video shows physical time in every frame
and starts on demand. Each accepted state occupies one playback second.
The native playback slider works offline in the executed notebook and on Pages. The complete bundle includes the PVD index,
its relative snapshot files, the three fallbacks and the silent WebM.

Each sequence is limited to 3–120 states at 640×480 pixels, 128 MiB of VTK
source files and 16 MiB of encoded media. Missing files and duplicate times
fail publication. The settings and renderer fingerprint apply only to
opt-in execution keys. The regular bundle checks still validate the source,
recorded outputs and relative assets before Pages can publish them.

## Generated API reference

Install the runtime and compiler wheels built from the checkout, then generate
both records with the same command used in CI.

```sh
python scripts/generate_api_reference.py --output build/api-reference
export PY_DEALII_API="$PWD/build/api-reference"
export PY_DEALII_API_REVISION="$(git rev-parse HEAD)"
npm run build --prefix site
npm run preview --prefix site
```

Keep `PY_DEALII_NOTEBOOKS` pointed at the verified chapter bundles for this
checkout, as for any full local site build. The site build and preview can use
these local inputs offline after the dependencies are installed. Set
`PY_DEALII_BASE=/alternate/manual/` to verify another URL prefix. Run
`npm test --prefix site` from the generated build environment to check every
local route and anchor.

Write API docstrings with implementations. Add a public method and its
normal Python docstring to a class such as `dealii.GridIn`. After rebuilding
and reinstalling the wheel, the method appears on `/reference/python/gridin/`
with its own anchor and the actual parameter defaults. A native binding can
supply the docstring on its nanobind declaration. Typed Python overloads live
next to the implementation. For a longer limitation or runnable example, add
an independent Markdown file in `docs/reference/api/` whose first heading gives
the fully qualified installed name. The build rejects fragments for absent
symbols. The legacy reference routes retain their topic headings, notes and
examples during migration. The installed metadata supplies the signatures.

The documentation workflow extracts compiler metadata in a standalone
installation and runtime metadata inside the offline native build. It checks
both artifact checksums and commit IDs before rendering. PR artifacts produce
review previews. Trusted Pages builds generate their own inputs from upstream
`main`. A change to an authored API fragment schedules publication and leaves
the verified notebook execution keys intact. Unchanged generated API pages can
reuse their rendered bodies from a successful Pages run.

## Add a chapter

Add numbered tutorials as `examples/stepN/stepN.py` and Gallery projects as
`examples/gallery/<ID>/<ID>.py`. The catalog discovers the percent script and
generates its links, chapter and downloads from the pinned upstream inventory.
See the [catalog authoring contract](catalog/README.md).

### Publish an MPI chapter

Set `run_profile.mpi` in the chapter's optional `notebook.json`. Set `ranks`
to 2–8 and add `"capabilities": ["petsc"]` only if the chapter needs PETSc.
The MPI execution environment must have enough process slots and provide Open MPI and a compatible
`mpi4py`. A chapter that declares PETSc also requires an installed py-dealii
runtime built with PETSc and the same MPI library.

The script remains directly runnable with `python` or `mpiexec -n N python`.
The generated notebook shows the source alongside the text and Matplotlib
figures captured on rank zero. Declare expected output on the generated
`mpi-run` cell. To run locally, extract the complete ZIP and open the notebook
with its bundle directory as the kernel working directory. Set
`PY_DEALII_NOTEBOOK_RANKS=1` before starting Jupyter for a one-process
interactive run. The published bundle always records the declared multi-rank
launch. The verification manifest records the observed rank count and the
script and launcher digests.

The notebook image and Pages CI stage pinned `mpi4py` wheels from PyPI
before installation and example execution in the offline container. When
building the image locally, use `docker/ci/stage-notebook-mpi.sh` to stage the
wheel for `amd64` or `arm64` and pass that directory as the
`notebook-mpi-wheels` Docker build context.

### Add a native tutorial or a guide

Create one English UTF-8 percent script at
`examples/native/<slug>/<module>.py` or `examples/guides/<slug>/<module>.py`.
Begin with a Markdown cell containing an H1 title. Discovery derives the
title, publication state and route from the script and its directory. Name
helpers without percent cells or give private helpers a leading underscore.

An optional adjacent `notebook.json` can set a description, native lesson order,
or links such as `"related": ["step-6", "native/adaptive-poisson#notebook-result"]`.
Use a stable explicit cell ID `# %% id="result"` for links to a cell. Declare
shared inputs with repository-relative `path`, bundle-relative `target`,
and `attribution`. The catalog discovers adjacent `assets/` files.

The existing registry describes static Markdown guides. A guide replacing
one of those pages can retain its previous route through `route` and
`legacy_source` in its local annotation.

Run the following from the repository root with the pinned notebook conversion
toolchain. Install `scripts/requirements-notebook-execution.txt` and the guide's
runtime packages for the second command. A guide that needs neither native
package can execute without them. After installing dependencies, both commands
can run offline.

```sh
python scripts/generate_notebooks.py --guide my-guide --output build/converted
python scripts/generate_notebooks.py --guide my-guide --execute --output build/published
python scripts/generate_notebooks.py --guide my-guide --execute --check --output build/published
```

Pages renders and downloads the verified execution under `guide/my-guide/`.
The notebook image stages the same bundle format and links its executed
notebook in `Start.ipynb`. Use the short execution profile for fast repeatable
checks. Publish reference numbers through the `application/json` notebook
output keyed by the `run_profile.execution.checks` name. Supported visible
output kinds include `text`, `table`, `math` and `image`. The shared executor
starts a fresh headless kernel and validates the declared results and files.

Register other manual Markdown chapters under the appropriate sidebar group in
[`scripts/manual.mjs`](scripts/manual.mjs). Write each chapter under
[`docs/`](../docs/) with a top-level heading. File-relative links to published
Markdown targets resolve to their site pages. Other repository links resolve to
GitHub. The splash page lives in [`src/content/docs/`](src/content/docs/).

### Preview and verify executed chapters

Set `PY_DEALII_NOTEBOOKS` to the root containing the verified execution
bundles. Use the same repository revision to produce the bundles and build
the site. With the notebook runtime installed, run these commands from the
repository root.

```sh
python scripts/generate_notebooks.py --all --execute --output build/published
python scripts/generate_notebooks.py --all --execute --output build/published --check
PY_DEALII_NOTEBOOKS="$PWD/build/published" npm run build --prefix site
npm run preview --prefix site
```

Discovered chapters use verified execution bundles. The
static build validates bundle identity, source and input digests, the saved
notebook, the original entry links and the declared outputs by cell ID.
It renders the notebook cells in order and adds reading links from the
upstream catalog. Put the chapter narrative and code in the Python percent
script. Place math and tables beside the calculations that produce
them, and label figures with alternate text and captions. Use inline PNGs
for results, or reference a local static image bundled with the example.
Raw HTML in narrative cells displays as text. Rich output uses a restricted
HTML element and attribute set. SVG figures are cleaned and published as PNGs.

The page links to `/downloads/<collection>/<slug>/` under the configured
prefix. Use `tutorial` or `gallery` as the collection. The Python source,
executed notebook and manifest keep their original names and exact bytes.
`bundle.zip` contains those files and every declared input at its staged
path. Common source and data file types also have direct URLs. Use the ZIP
to retrieve exact inputs of other types, including original SVG and HTML.
The images embedded in the chapter are separate static presentation assets.

Before publication, open the chapter in the PR preview at the project
prefix. Check the original chapter and pinned source links against the
catalog and open both links. Find the chapter through search. Check cell
order, table values and units, captions, alternate text, relative links and
figure content in light and dark mode and at mobile width. Inspect the
downloaded notebook with execution disabled to confirm its saved results.
Extract the ZIP into an empty directory and run the displayed command with
the recorded environment. Restart the notebook kernel and run all cells
from the extracted directory. Compare the results with the recorded
profile. After deployment, repeat the direct page, search and download
checks against the public URL in a signed-out browser.

The documentation PR job exercises those static paths with a synthetic
tutorial and Gallery entry at two prefixes. The fixture executes with
Python alone. To reproduce it locally, install the fixture tooling in a
Python environment and run the preview test.

```sh
python -m pip install -r site/scripts/fixtures/notebook-preview/requirements.txt
npm run test:preview --prefix site
```

## Artwork and typography

- [Coral's documentation site](https://github.com/2listic/coral/tree/5dd8ef7583b4fcc3ee2c0ccaf80c8e862fae2ff6/site)
  is the layout reference. The site code, copy and convergence figure are
  written for py-dealii.
- The [official deal.II artwork](https://dealii.org/about/logo/) is distributed
  under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
  The header uses the [standalone symbol](public/logo-mark-header.svg) beside
  the project name. The browser tab uses the [favicon](public/favicon.svg).
  Both SVGs are unmodified local copies from the
  [deal.II website assets](https://github.com/dealii/website/tree/cd30db5319b2544fc1e962f0e2d87ac5dd57e8aa/docs/assets).
- [Space Grotesk](https://github.com/floriankarsten/space-grotesk/blob/master/OFL.txt)
  is distributed under the SIL Open Font License 1.1. The build obtains
  local font assets from the pinned Fontsource package. The published
  [font license](public/licenses/space-grotesk.txt) includes the copyright
  notice. The site also preserves the notices for
  [Starlight](public/licenses/starlight.txt) and [KaTeX](public/licenses/katex.txt).
- The [Poisson convergence figure](../docs/tutorials/assets/poisson-convergence.png) reads the
  measured errors from the [tutorial](../docs/tutorials/poisson.md#verification-record).
  To regenerate it, run `python site/scripts/plot-poisson.py` from the
  repository root in an environment with Matplotlib 3.10.

### Verification dashboard input

The static test dashboard at `/verification/dashboard/` accepts a JSON file
through `PY_DEALII_VERIFICATION_DASHBOARD_INPUT`. When used in publication,
the verification evidence loader must select trusted workflow attempts and
validate their records with `scripts/verification_evidence.py` before
supplying the file. The dashboard renders without any evidence locally.

The JSON object contains `documentedRevision` (the site source SHA), `entries`
(an array of exact workflow attempts), and `details` (an optional mapping of
tutorial IDs to base-prefixed numerical verification URLs). Each entry has:

- `workflow`, with `repository`, `revision`, `id`, `attempt`, `scope`,
  `conclusion`, `started_at`, `completed_at`, and `jobs`. Scope uses the
  evidence schema's `kind` and `selector`. Workflow and job timing fields
  use UTC timestamps or null when unavailable.
- `evidence`, the reconciled versioned record for that same attempt or
  null when the workflow did not produce usable case evidence.

Include the latest full attempt even when it did not produce evidence, and
retain a prior complete success when available. The optional `coverage`
object contains a separate `workflow` and language-specific `measurements`
with their job outcomes and validated coverage rows. Its run and source SHA
can differ from the latest full verification. Coverage values come
exclusively from instrumented evidence.
