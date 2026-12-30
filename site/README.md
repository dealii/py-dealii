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

The current pipeline renders a complete static site whenever a publication is
needed. Numerical notebook execution runs in its separate workflow. Builds
start from a clean site when no comparable successful deployment exists. GitHub's successful Pages
deployment records identify the baseline using the published commit. The
workflow compares tutorial inputs again before upload and deploy. Manual
builds also check the full `main` revision so they include updates elsewhere
in the manual.

The Pages run summary lists the baseline, tutorial digest, affected entries,
changed inputs and navigation changes. The PR selection job logs the same
entry and path comparison against the PR base. To inspect two local commits,
run this command from the repository root.

```sh
python3 .github/tutorial_changes.py BASE HEAD
```

If a build or deployment fails, check the failing step and the `github-pages`
environment. Dispatch on the current upstream `main` to rebuild from Git when
a Pages artifact has expired or a manual run is stale. After a successful
deployment, verify the [public home page](https://dealii.github.io/py-dealii/)
and a deep link such as the [Poisson chapter](https://dealii.github.io/py-dealii/tutorials/poisson/).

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
