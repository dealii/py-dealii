# py-dealii documentation site

Install the Node 24 version in [`.node-version`](.node-version). From the
repository root, install from the lockfile, build and test the static output,
then preview it under the project prefix.

```sh
npm ci --prefix site
npm run build --prefix site
npm test --prefix site
npm run preview --prefix site
```

Open [the local home page](http://127.0.0.1:4321/py-dealii/) or load the
[Poisson tutorial](http://127.0.0.1:4321/py-dealii/tutorials/poisson/) directly.
Use `npm run dev --prefix site` when editing the site. The production build
writes to `site/dist/` and runs without deal.II or the Python packages.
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
site infrastructure. A library-only change skips the site build. The suite
builds the static site, checks links and anchors, and uses Astro preview to
check direct page requests, local assets, search and the custom 404. Download
`documentation-preview` from the PR run to inspect the site.

[Publish documentation](https://github.com/dealii/py-dealii/actions/workflows/pages.yml)
compares each upstream `main` revision with the last successful Pages
deployment. A change to a tutorial guide, Code Gallery entry, registered input or tutorial
navigation can trigger automatic publication. A standalone change elsewhere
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

## Add a chapter

Register numbered tutorials and Code Gallery ports in the
[shared catalog](catalog/README.md). List their runnable Python source, page,
assets and staged inputs there so a shared file selects each consumer.

The three existing standalone guides are registered in
[`scripts/tutorial-guides.json`](scripts/tutorial-guides.json) along with their
repository inputs. Register other manual chapters under the appropriate sidebar
group in [`scripts/manual.mjs`](scripts/manual.mjs). Write each Markdown chapter
under [`docs/`](../docs/) with a top-level heading.
Use file-relative links in the Markdown source. Published Markdown targets
resolve to their site pages. Other repository links, such as a notebook or
Python script, resolve to GitHub. Put local images next to their guide or in
a repository asset directory and reference them with relative Markdown
image paths. The content loader reads canonical files directly. The splash
page lives in [`src/content/docs/`](src/content/docs/).

Existing guides can use `$...$` for inline math and `$$` or `\[` / `\]` on
separate lines for display math. The Poisson tutorial is at
`/tutorials/poisson/` and the notebook instructions are at `/start/notebooks/`
relative to the project prefix. Future guides can use `/tutorials/...` and
the API reference can use `/reference/...`.

### Preview and verify executed chapters

Set `PY_DEALII_NOTEBOOKS` to the root containing the verified execution
bundles. Use the same repository revision to produce the bundles and build
the site. For example, after generating and checking the short profile into
`build/published`, run these commands from the repository root.

```sh
PY_DEALII_NOTEBOOKS="$PWD/build/published" npm run build --prefix site
npm run preview --prefix site
```

Only catalog entries marked `published` use the execution bundles. The
static build validates bundle identity, source and input digests, the saved
notebook, the original entry links and the declared outputs by cell ID.
It renders the notebook cells in order and appends the cataloged Markdown
page as supplemental notes. Put the chapter narrative and code in the Python
percent script. Place math and tables beside the calculations that produce
them, and label figures with alternate text and captions. Use inline PNGs
for results, or reference a local static image declared in the catalog.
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
- [The deal.II website configuration](https://github.com/dealii/website/blob/4581d8302075775f97dcaf6bee190305d4f62ea8/mkdocs.yml)
  uses the official [clover](https://github.com/dealii/website/blob/4581d8302075775f97dcaf6bee190305d4f62ea8/docs/assets/clover57.png)
  and [favicon](https://github.com/dealii/website/blob/4581d8302075775f97dcaf6bee190305d4f62ea8/docs/assets/favicon.png).
  They contain the same 57 × 57 pixels and are vendored once in
  [`public/clover.png`](public/clover.png), with Git blob ID
  `aaceac0e90d5020e5ccf5170ac2bc7a7e4029174`. The clover identifies the
  deal.II project in the header and browser tab.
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
