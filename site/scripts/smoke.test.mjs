import assert from 'node:assert/strict'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { parse } from 'parse5'
import { base } from './site-base.mjs'

const dist = fileURLToPath(new URL('../dist/', import.meta.url))
const origin = 'https://manual.test'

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
  assert.equal(textOf(pageTitle(home)), 'Finite elements from Python')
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
      const { href, src } = attributes(element)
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
