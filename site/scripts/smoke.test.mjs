import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { preview } from 'astro'
import { parse } from 'parse5'
import sharp from 'sharp'
import { base } from './site-base.mjs'

const dist = fileURLToPath(new URL('../dist/', import.meta.url))
const origin = new URL(process.env.PY_DEALII_SITE_URL ?? 'https://manual.test').origin
const poissonDownload = 'downloads/tutorials/poisson/Poisson.ipynb'
const poissonNotebook = new URL('../../notebooks/Poisson.ipynb', import.meta.url)

function attributes(node) {
  return Object.fromEntries((node.attrs ?? []).map(({ name, value }) => [name, value]))
}

function* elements(node) {
  if (node.tagName) yield node
  for (const child of node.childNodes ?? []) yield* elements(child)
}

function page(relativePath) {
  return [...elements(parse(readFileSync(path.join(dist, relativePath), 'utf8')))]
}

function pageTitle(nodes) {
  return nodes.find((node) => node.tagName === 'h1')
}

function textOf(node) {
  return node.nodeName === '#text' ? node.value : (node.childNodes ?? []).map(textOf).join('')
}

test('build emits the splash, notebook instructions, Poisson equations and search index', () => {
  const home = page('index.html')
  const notebook = page('start/notebooks/index.html')
  const poisson = page('tutorials/poisson/index.html')
  const missing = page('404.html')
  assert.equal(textOf(pageTitle(home)), 'deal.II in Python with UFL')
  assert.match(textOf(home.find((node) => node.tagName === 'title')), /deal\.II in Python with UFL/)
  const intro = home.find((node) => attributes(node).class?.split(' ').includes('hero-copy'))
  assert.match(textOf(intro), /py-dealii is a Python interface to deal\.II/)
  assert.match(textOf(intro), /weak forms in UFL and use deal\.II/)
  const links = [...elements(intro)].filter((node) => node.tagName === 'a')
  assert.equal(attributes(links.find((node) => textOf(node) === 'deal.II')).href,
    'https://www.dealii.org/')
  assert.equal(attributes(links.find((node) => textOf(node) === 'UFL')).href,
    'https://docs.fenicsproject.org/ufl/main/manual/form_language.html')
  assert.equal(textOf(pageTitle(notebook)), 'Start Jupyter locally')
  assert.ok(notebook.some((node) => attributes(node).href === base + 'tutorials/step-6/'))
  assert.match(textOf(pageTitle(poisson)), /Scalar Poisson/)
  assert.ok(poisson.some((node) => attributes(node).class?.includes('katex-display')))
  assert.ok(poisson.some((node) => attributes(node)['data-language'] === 'python'))
  assert.ok(poisson.some((node) => attributes(node).id === 'verification-record'))
  assert.match(textOf(pageTitle(missing)), /404/)
  for (const nodes of [home, notebook, poisson]) {
    const icon = nodes.find((node) => attributes(node).rel?.split(' ').includes('icon'))
    assert.equal(attributes(icon).href, base + 'favicon.svg')
    const brand = nodes.find((node) => attributes(node).class?.split(' ').includes('brand'))
    const mark = [...elements(brand)].find((node) => node.tagName === 'img')
    assert.equal(attributes(mark).src, base + 'logo-mark-header.svg')
  }
  assert.ok(existsSync(path.join(dist, 'pagefind/pagefind.js')))
  const plot = home.find((node) => attributes(node).src?.includes('poisson-convergence'))
  assert.equal(attributes(plot).loading, 'eager')
  assert.ok(poisson.some((node) => attributes(node).src?.includes('poisson-convergence')))
})

test('the Poisson guide serves the executed notebook and displays its saved results', () => {
  const poisson = page('tutorials/poisson/index.html')
  const link = poisson.find((node) => attributes(node).href === base + poissonDownload)
  assert.ok(link && Object.hasOwn(attributes(link), 'download'), 'expected the notebook download link')
  assert.ok(poisson.some((node) => attributes(node).href ===
    'https://github.com/dealii/py-dealii/blob/main/examples/poisson/poisson.py'))
  const download = readFileSync(path.join(dist, poissonDownload))
  assert.ok(download.equals(readFileSync(poissonNotebook)), 'expected the canonical notebook bytes')

  const notebook = JSON.parse(download)
  const output = (id, mime) => {
    const cell = notebook.cells.find((cell) => cell.id === id)
    assert.ok(cell.execution_count > 0, `expected a saved execution for ${id}`)
    const value = cell.outputs.find(({ data }) => data?.[mime])?.data[mime]
    return Array.isArray(value) ? value.join('') : value
  }
  const rows = (nodes) => nodes.filter((node) => node.tagName === 'tr').map((row) =>
    [...elements(row)].filter((cell) => ['th', 'td'].includes(cell.tagName)).map(textOf))
  const savedRows = rows([...elements(parse(output('poisson-09', 'text/html')))])
  assert.equal(savedRows.length, 16, 'expected a header and 15 convergence rows')
  const table = poisson.find((node) => node.tagName === 'table')
  assert.deepEqual(rows([...elements(table)]), savedRows)

  const savedImage = Buffer.from(output('inline-plot-code', 'image/png'), 'base64')
  const image = poisson.find((node) => attributes(node).src?.includes('poisson-solution'))
  assert.ok(image, 'expected the Poisson solution figure')
  const { alt, src } = attributes(image)
  assert.match(alt, /quadrilateral Q1/)
  assert.ok(src.startsWith(base), `expected the image under ${base}`)
  const renderedImage = readFileSync(path.join(dist, src.slice(base.length)))
  assert.ok(renderedImage.equals(savedImage), 'expected the exact saved field PNG')
})

test('worked links lead to the relevant tutorial and related exports keep their context', () => {
  for (const [guide, tutorial, anchor] of [
    ['tutorials/poisson', 'tutorials/step-7', 'error-under-refinement'],
    ['tutorials/dimensions', 'tutorials/step-4', 'compare-the-square-and-cube'],
    ['guides/assembling-ufl', 'tutorials/step-7', 'error-under-refinement'],
    ['guides/derived-fields', 'native-tutorials/derived-field-export', 'export-the-gradient-and-flux'],
  ]) {
    const chapter = page(`${guide}/index.html`)
    assert.ok(chapter.some((node) => attributes(node).id === 'see-it-in-a-tutorial'), guide)
    assert.ok(chapter.some((node) => attributes(node).href === `${base}${tutorial}/#${anchor}`), guide)
    const worked = page(`${tutorial}/index.html`)
    assert.ok(worked.some((node) => attributes(node).id === anchor), tutorial)
    assert.ok(worked.some((node) => attributes(node).href === `${base}${guide}/`), tutorial)
  }
  const derived = page('guides/derived-fields/index.html')
  assert.ok(derived.some((node) => attributes(node).id === 'related-chapters'))
  assert.ok(derived.some((node) => textOf(node) === 'Step 3 exports the scalar field to VTU'
    && attributes(node).href === `${base}tutorials/step-3/#export-and-view-the-solution`))
})

test('compiler guide links to the executed standalone kernel tutorial', () => {
  const guide = page('tutorials/compiler/index.html')
  const tutorial = 'native-tutorials/standalone-compiler/'
  const chapter = page(`${tutorial}index.html`)
  const anchor = 'generate-and-evaluate-the-kernel'
  assert.ok(guide.some((node) => attributes(node).href === `${base}${tutorial}#${anchor}`))
  assert.ok(chapter.some((node) => attributes(node).id === anchor))
  assert.ok(chapter.some((node) => attributes(node).href === `${base}tutorials/compiler/`))
  assert.ok(chapter.some((node) => node.tagName === 'pre' && textOf(node).includes('Pointwise residual: (6.0, 4.0, -1.0)')))
  assert.ok(chapter.some((node) => attributes(node).href === `${base}downloads/native/standalone-compiler/bundle.zip`))
})

test('the hyperelastic guide preserves its route, links and verified fields', () => {
  const chapter = page('tutorials/hyperelastic/index.html')
  const guides = page('guides/index.html')
  const status = page('verification/results/index.html')
  const route = `${base}tutorials/hyperelastic/`
  assert.equal(textOf(pageTitle(chapter)), 'Compressible hyperelasticity in two dimensions')
  assert.ok(guides.some((node) => attributes(node).href === route))
  assert.ok(status.some((node) => attributes(node).href === `${route}#initial-timing-protocol`))
  for (const id of ['build-and-run', 'potential-and-boundary-conditions', 'numerical-acceptance',
    'initial-timing-protocol']) {
    assert.ok(chapter.some((node) => attributes(node).id === id), id)
  }
  assert.ok(chapter.some((node) => attributes(node).href === `${base}downloads/guide/hyperelastic/stresses.ipynb`))
  const accepted = chapter.find((node) => attributes(node)['data-notebook-cell'] === 'accepted-state')
  assert.ok([...elements(accepted)].some((node) => node.tagName === 'pre'
    && textOf(node).includes('Exported 2178 DoFs')))
  const figures = chapter.filter((node) => node.tagName === 'figure' && [...elements(node)]
    .some((image) => image.tagName === 'img' && attributes(image).src?.includes('/guide/hyperelastic/')))
  assert.equal(figures.length, 2)
  for (const figure of figures) {
    assert.ok([...elements(figure)].some((node) => node.tagName === 'img' && attributes(node).alt?.trim()))
    assert.ok([...elements(figure)].some((node) => node.tagName === 'figcaption' && textOf(node).trim()))
  }
})

test('hyperelastic guide links to the executed native stress export', () => {
  const guide = page('tutorials/hyperelastic/index.html')
  const route = 'native-tutorials/hyperelastic-stress/'
  const native = page(`${route}index.html`)
  const anchor = 'export-the-stress-fields'
  assert.ok(guide.some((node) => attributes(node).href === `${base}${route}#${anchor}`))
  assert.ok(native.some((node) => attributes(node).id === anchor))
  assert.ok(native.some((node) => attributes(node).href === `${base}tutorials/hyperelastic/`))
  const figure = native.find((node) => attributes(node)['data-notebook-cell'] === 'stress-figure')
  assert.ok(figure && [...elements(figure)].some((node) => node.tagName === 'img' && attributes(node).alt))
  assert.ok(native.some((node) => attributes(node).href === `${base}downloads/native/hyperelastic-stress/bundle.zip`))
})

test('Step 5 shows the computed solution from the imported grid', () => {
  const chapter = page('tutorials/step-5/index.html')
  const cell = chapter.find((entry) => attributes(entry)['data-notebook-cell'] === 'solution')
  assert.ok(cell, 'expected rendered solution cell')
  const image = [...elements(cell)].find((node) => node.tagName === 'img')
  assert.ok(image, 'expected a static solution figure')
  const { src, alt } = attributes(image)
  assert.ok(src.startsWith(base + 'downloads/_images/tutorial/step-5/'))
  assert.ok(alt?.trim())
  assert.ok(chapter.some((node) => attributes(node).href === base + 'downloads/tutorial/step-5/bundle.zip'))
})

test('Step 6 renders the saved solution beside its producing cell', async () => {
  const chapter = page('tutorials/step-6/index.html')
  const downloads = 'downloads/tutorial/step-6/'
  const read = (file) => readFileSync(path.join(dist, downloads, file))
  const manifest = JSON.parse(read('manifest.json'))
  const saved = read('step6.ipynb')
  const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex')
  assert.equal(sha256(saved), manifest.notebook.sha256)
  assert.equal(sha256(read('step6.py')), manifest.source.sha256)
  assert.equal(manifest.execution.profile, 'short')
  const notebook = JSON.parse(saved)
  const notebookText = (value) => Array.isArray(value) ? value.join('') : value
  const pageCell = (id) => {
    const node = chapter.find((item) => attributes(item)['data-notebook-cell'] === id)
    assert.ok(node, `missing rendered cell ${id}`)
    return [...elements(node)]
  }
  const savedCell = (id) => {
    const cell = notebook.cells.find((item) => item.id === id)
    assert.ok(cell?.execution_count > 0, `missing executed cell ${id}`)
    return cell
  }
  const outputAfterCode = (nodes, tag, id) => {
    const code = nodes.findIndex((node) => attributes(node)['data-language'] === 'python')
    const output = nodes.findIndex((node, index) => index > code && node.tagName === tag)
    assert.ok(code >= 0 && output >= 0, `missing ${tag} after the code in ${id}`)
    return nodes[output]
  }

  const intro = pageCell('intro')
  const originals = [
    'https://dealii.org/9.8.0/doxygen/deal.II/step_6.html',
    'https://github.com/dealii/dealii/tree/v9.8.0/examples/step-6',
  ]
  const introLinks = intro.filter((node) => node.tagName === 'a')
  assert.deepEqual(introLinks.slice(0, 2).map((node) => attributes(node).href), originals)
  const firstCell = notebookText(notebook.cells[0].source)
  for (const url of originals) assert.ok(firstCell.includes(url))
  for (const file of ['manifest.json', 'step6.ipynb', 'step6.py', 'bundle.zip']) {
    assert.ok(introLinks.some((node) => attributes(node).href === base + downloads + file))
  }

  const id = 'solution-and-indicator'
  const figure = outputAfterCode(pageCell(id), 'figure', id)
  const img = [...elements(figure)].find((node) => node.tagName === 'img')
  const output = savedCell(id).outputs.find((item) => item.data?.['image/png'])
  assert.ok(output, 'missing saved Step-6 PNG')
  const { src, alt } = attributes(img)
  assert.ok(alt?.trim())
  assert.ok(src.startsWith(base))
  const savedImage = Buffer.from(notebookText(output.data['image/png']), 'base64')
  const [pagePixels, savedPixels] = await Promise.all([
    sharp(path.join(dist, src.slice(base.length))).raw().toBuffer({ resolveWithObject: true }),
    sharp(savedImage).raw().toBuffer({ resolveWithObject: true }),
  ])
  assert.deepEqual(pagePixels.info, savedPixels.info)
  assert.ok(pagePixels.data.equals(savedPixels.data))

})

test('local pages, assets and anchors resolve under the configured base', () => {
  const htmlFiles = readdirSync(dist, { recursive: true }).filter((file) => file.endsWith('.html'))
  assert.ok(htmlFiles.length >= 4, 'expected rendered site pages')
  for (const file of htmlFiles) {
    const route = file.endsWith('index.html') ? file.slice(0, -'index.html'.length) : file
    const location = new URL(base + route, origin)
    for (const element of page(file)) {
      const { href, src, rel } = attributes(element)
      // Astro uses a virtual /404/ route for canonical metadata on 404.html.
      if (file === '404.html' && element.tagName === 'link' && rel === 'canonical') continue
      const reference = ['a', 'link'].includes(element.tagName) ? href
        : ['img', 'script'].includes(element.tagName) ? src : undefined
      if (!reference) continue

      const target = new URL(reference, location)
      if (target.origin !== origin) continue

      assert.ok(target.pathname.startsWith(base), `${file}: ${reference} escapes ${base}`)
      let asset = path.join(dist, decodeURIComponent(target.pathname.slice(base.length)))
      if (existsSync(asset) && statSync(asset).isDirectory()) asset = path.join(asset, 'index.html')
      assert.ok(existsSync(asset), `${file}: ${reference} does not resolve`)
      if (target.hash.startsWith('#:~:text=')) continue
      if (target.hash && asset.endsWith('.html')) {
        const id = decodeURIComponent(target.hash.slice(1))
        assert.ok(page(asset.slice(dist.length)).some((node) => attributes(node).id === id),
          `${file}: missing anchor ${reference}`)
      }
    }
  }
})

test('API pages keep their public routes and independent installed signatures', () => {
  const runtime = page('reference/python/index.html')
  const compiler = page('reference/ufl/index.html')
  assert.ok(runtime.some((node) => attributes(node).id === 'triangulation-and-function-spaces'))
  assert.ok(compiler.some((node) => attributes(node).id === 'form-analysis'))
  if (!process.env.PY_DEALII_API) return

  const href = (nodes, slug) => nodes.some((node) => attributes(node).href === base + slug)
  assert.ok(href(runtime, 'reference/python/gridin/'))
  assert.ok(href(compiler, 'reference/ufl/forms/'))
  const grid = page('reference/python/gridin/index.html')
  const finiteElement = page('reference/python/fe-q/index.html')
  const solve = page('reference/python/solve/index.html')
  const dimensions = page('reference/python/dimensions/index.html')
  const forms = page('reference/ufl/forms/index.html')
  assert.ok(grid.some((node) => attributes(node).id === 'read_ucd'))
  assert.ok(finiteElement.some((node) => attributes(node).id === 'degree'))
  assert.ok(dimensions.some((node) => attributes(node).id === 'availability-by-dimension'))
  assert.ok(forms.some((node) => attributes(node).id === 'lower_form'))
  const code = (nodes) => nodes.filter((node) => node.tagName === 'pre').map(textOf)
  assert.ok(code(grid).some((text) => text.includes('dealii.GridIn(triangulation=None)')))
  assert.ok(code(finiteElement).some((text) => text.includes('dealii.FE_Q.degree: int')))
  assert.equal(code(solve).filter((text) => text.includes('dealii.solve(')).length, 3)
})

test('Astro preview serves the project prefix, deep links, assets, search and 404', { timeout: 60_000 }, async () => {
  const server = await preview({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { host: '127.0.0.1', port: 0 },
    logLevel: 'error',
  })
  const url = `http://${server.host}:${server.port}${base}`

  async function get(resource, status = 200) {
    const response = await fetch(url + resource, { redirect: 'error', signal: AbortSignal.timeout(5000) })
    assert.equal(response.status, status, resource)
    return response
  }

  try {
    assert.match(await (await get('')).text(), /deal\.II in Python with UFL/)
    const poisson = await (await get('tutorials/poisson/')).text()
    assert.match(poisson, /Scalar Poisson/)
    assert.match(poisson, /katex-display/)
    const download = Buffer.from(await (await get(poissonDownload)).arrayBuffer())
    assert.ok(download.equals(readFileSync(poissonNotebook)), 'expected the canonical notebook bytes over HTTP')
    const plot = page('index.html').map(attributes).find(({ src }) => src?.includes('poisson-convergence'))
    assert.match((await get(plot.src.slice(base.length))).headers.get('content-type'), /^image\//)
    for (const asset of ['logo-mark-header.svg', 'favicon.svg']) {
      const response = await get(asset)
      assert.match(response.headers.get('content-type'), /^image\/svg\+xml/)
      assert.ok(Buffer.from(await response.arrayBuffer()).equals(
        readFileSync(new URL('../public/' + asset, import.meta.url))))
    }
    const fonts = readdirSync(path.join(dist, '_astro'))
    const displayFont = fonts.find((font) => font.startsWith('space-grotesk-latin-') && font.endsWith('.woff2'))
    assert.ok(displayFont, 'expected the locally bundled Space Grotesk font')
    assert.equal((await get('_astro/' + displayFont)).headers.get('content-type'), 'font/woff2')
    if (process.env.PY_DEALII_API) {
      assert.match(await (await get('reference/python/gridin/')).text(), /dealii.GridIn/)
      assert.match(await (await get('reference/ufl/forms/')).text(), /dealii_ufl.forms/)
    }
    assert.ok((await (await get('pagefind/pagefind-entry.json')).json()).languages.en)
    assert.match(await (await get('missing-page-for-smoke-test/', 404)).text(), /Page not found/)
  } finally {
    await server.stop()
  }
})
