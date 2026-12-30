import assert from 'node:assert/strict'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { preview } from 'astro'
import { parse } from 'parse5'
import { base } from './site-base.mjs'

const dist = fileURLToPath(new URL('../dist/', import.meta.url))
const origin = new URL(process.env.PY_DEALII_SITE_URL ?? 'https://manual.test').origin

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
  assert.match(textOf(pageTitle(poisson)), /Scalar Poisson/)
  assert.ok(poisson.some((node) => attributes(node).class?.includes('katex-display')))
  assert.ok(poisson.some((node) => attributes(node)['data-language'] === 'python'))
  assert.ok(poisson.some((node) => attributes(node).id === 'verification-record'))
  assert.match(textOf(pageTitle(missing)), /404/)
  const icon = home.find((node) => attributes(node).rel?.split(' ').includes('icon'))
  assert.equal(attributes(icon).href, base + 'clover.png')
  assert.ok(existsSync(path.join(dist, 'pagefind/pagefind.js')))
  const plot = home.find((node) => attributes(node).src?.includes('poisson-convergence'))
  assert.equal(attributes(plot).loading, 'eager')
  assert.ok(poisson.some((node) => attributes(node).src?.includes('poisson-convergence')))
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

test('Astro preview serves the project prefix, deep links, assets, search and 404', { timeout: 30_000 }, async () => {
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
    const plot = page('index.html').map(attributes).find(({ src }) => src?.includes('poisson-convergence'))
    assert.match((await get(plot.src.slice(base.length))).headers.get('content-type'), /^image\//)
    assert.match((await get('clover.png')).headers.get('content-type'), /^image\//)
    const fonts = readdirSync(path.join(dist, '_astro'))
    const displayFont = fonts.find((font) => font.startsWith('space-grotesk-latin-') && font.endsWith('.woff2'))
    assert.ok(displayFont, 'expected the locally bundled Space Grotesk font')
    assert.equal((await get('_astro/' + displayFont)).headers.get('content-type'), 'font/woff2')
    assert.ok((await (await get('pagefind/pagefind-entry.json')).json()).languages.en)
    assert.match(await (await get('missing-page-for-smoke-test/', 404)).text(), /Page not found/)
  } finally {
    await server.stop()
  }
})
