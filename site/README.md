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

## Add a chapter

Write the Markdown under [`docs/`](../docs/) with a top-level heading, then
register its path, slug and description in
[`scripts/manual.mjs`](scripts/manual.mjs) in the appropriate sidebar group.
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
