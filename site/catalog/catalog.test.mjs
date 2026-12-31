import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { parse } from 'parse5'
import { sitePath } from '../scripts/site-base.mjs'
import { guideCatalog } from '../scripts/guide-catalog.mjs'
import { catalogPages } from './pages.mjs'
import { tutorialMap } from './tutorial-map.mjs'
import { readCatalog, validateCatalog } from './validate.mjs'
import minimal from './fixtures/minimal.json' with { type: 'json' }

test('pins the complete tutorial and Gallery inventories and reading links', () => {
  const { entries } = readCatalog()
  const prerequisites = (collection) => entries.filter((entry) => entry.collection === collection)
    .reduce((total, entry) => total + entry.prerequisites.length, 0)
  assert.equal(entries.filter((entry) => entry.collection === 'tutorial').length, 91)
  assert.equal(entries.filter((entry) => entry.collection === 'gallery').length, 32)
  assert.equal(prerequisites('tutorial'), 120)
  assert.equal(prerequisites('gallery'), 59)
  assert.ok(entries.some(({ id }) => id === 'step-104'))
  assert.ok(!entries.some(({ id }) => id === 'step-52' || id === 'Magneto_Active_Polymers_Book'))
  const find = (id) => entries.find((entry) => entry.id === id)
  assert.deepEqual(find('Nonlinear_PoroViscoelasticity').prerequisites, [
    'Quasi_static_Finite_strain_Compressible_Elasticity',
    'Quasi_static_Finite_strain_Quasi_incompressible_ViscoElasticity',
  ])
  assert.match(find('MCMC-Laplace').upstream.documentation, /code_gallery_MCMC_Laplace\.html$/)
  assert.deepEqual(find('MCMC-Laplace').upstream.authors, ['Wolfgang Bangerth'])
  assert.deepEqual(find('step-104').prerequisites, ['step-22', 'step-64'])
  assert.deepEqual(find('step-68').prerequisites, ['step-19', 'step-40'])
  assert.deepEqual(find('NavierStokes_TRBDF2_DG').prerequisites, ['step-35', 'step-37', 'step-50'])
  assert.ok(find('step-22').followups.includes('step-104'))
  assert.match(find('step-104').description, /Portable matrix-free Stokes solver/)
  assert.equal(find('step-104').kind, 'techniques')
  assert.deepEqual(find('step-1').prerequisites, [])
  assert.equal(find('step-1').python, 'examples/step1/step1.py')
  assert.equal(find('step-1').page, null)
  assert.equal(find('step-1').run_profile.execution?.checks, undefined)
  assert.deepEqual(find('step-1').expected_outputs,
    ['square', 'initial-annulus', 'final-annulus'].map((cell) => ({ cell, kind: 'image' })))
  assert.equal(find('step-2').run_profile.execution?.checks, undefined)
  const step5 = find('step-5')
  assert.equal(step5.python, 'examples/step5/step5.py')
  assert.deepEqual(step5.inputs.map(({ target }) => target), [
    'circle-grid.inp', 'README.circle-grid.md', 'LICENSE.circle-grid.txt',
  ])
  assert.match(step5.inputs[0].attribution, /LGPL-2.1-or-later/)
  assert.equal(find('step-6').python, 'examples/step6/step6.py')
  assert.equal(find('step-6').status, 'published')
  assert.deepEqual(find('step-6').inputs, [])
  assert.deepEqual(find('step-36').upstream.authors, ['Toby D. Young', 'Wolfgang Bangerth'])
  assert.equal(find('Swift-Hohenberg-Solver').title, 'Generalized Swift-Hohenberg Equation Solver')
})

test('accepts a source-free planned entry and rejects incorrect identity and graph metadata', () => {
  assert.deepEqual(validateCatalog(minimal), minimal)
  const { entries } = minimal
  const [entry] = entries
  const upstream = (overrides) => ({ ...entry.upstream, ...overrides })
  const invalid = (entries, pattern) => {
    assert.throws(() => validateCatalog({ schema_version: 1, entries }), pattern)
  }
  assert.throws(() => validateCatalog({ ...minimal, schema_version: 2 }), /schema_version/)
  invalid([entry, entry], /Duplicate catalog ID/)
  invalid([entry, { ...entry, id: 'step-2' }], /Duplicate catalog slug/)
  invalid([{ ...entry, prerequisites: ['step-999'] }], /missing prerequisite step-999/)
  invalid([{ ...entry, prerequisites: ['step-1'] }], /Prerequisite cycle: step-1 -> step-1/)
  invalid([{ ...entry, upstream: upstream({ documentation: entry.upstream.documentation.replace('step_1', 'step_2') }) }],
    /upstream.documentation/)
  invalid([{ ...entry, upstream: upstream({ documentation: entry.upstream.documentation.replace('9.8.0', 'current') }) }],
    /upstream.documentation/)
  invalid([{ ...entry, upstream: upstream({ source: entry.upstream.source.replace('v9.8.0', 'master') }) }],
    /upstream.source/)
  const gallery = readCatalog().entries.find(({ id }) => id === 'MCMC-Laplace')
  invalid([{ ...gallery, upstream: { ...gallery.upstream, documentation: gallery.upstream.documentation.toLowerCase() } }],
    /upstream.documentation/)
})

test('checks canonical Python, shared inputs, published assets and real path boundaries', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'catalog-test-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  for (const [file, contents] of [
    ['examples/step1/step1.py', '# %%\nprint(1)\n'],
    ['examples/data/tiny.inp', 'input'],
    ['docs/tutorials/step-1.md', '# Step 1\n\nExample output.\n'],
    ['docs/tutorials/assets/step-1.txt', '1\n'],
    ['outside.txt', 'outside the example source root'],
  ]) {
    mkdirSync(path.dirname(path.join(root, file)), { recursive: true })
    writeFileSync(path.join(root, file), contents)
  }
  symlinkSync(path.join(root, 'outside.txt'), path.join(root, 'examples/data/escape.txt'))

  const port = {
    ...minimal.entries[0],
    status: 'published',
    python: 'examples/step1/step1.py',
    inputs: [{ path: 'examples/data/tiny.inp', target: 'data/tiny.inp', attribution: 'Test fixture' }],
    run_profile: { command: 'python step1.py' },
    expected_outputs: [{ cell: 'print-example', kind: 'text' }],
    page: 'docs/tutorials/step-1.md',
    assets: ['docs/tutorials/assets/step-1.txt'],
  }
  const check = (overrides) => validateCatalog({ schema_version: 1, entries: [{ ...port, ...overrides }] }, root)
  const landing = tutorialMap(check({}), 'tutorials')
  assert.equal(landing.byId.get(port.id).href, sitePath('tutorials/step-1/'))
  const chapter = catalogPages(check({})).find(({ source }) => source)
  assert.equal(chapter.source, port.page)
  assert.ok(chapter.before.startsWith('[Original C++ tutorial]'))
  const sourceOnly = tutorialMap(check({ status: 'implemented', page: null }), 'tutorials').byId.get(port.id)
  assert.equal(sourceOnly.published, false)
  assert.match(sourceOnly.python, /examples\/step1\/step1\.py$/)

  assert.throws(() => check({ python: null }), /python/)
  assert.throws(() => check({ python: 'examples/other.py' }), /invalid canonical Python/)
  assert.equal(check({ page: null }).entries[0].page, null)
  assert.throws(() => check({ assets: ['docs/tutorials/assets/missing.txt'] }), /missing file/)
  assert.throws(() => check({ assets: ['docs/tutorials/../outside.txt'] }), /outside docs\/tutorials/)
  assert.throws(() => check({ inputs: [{ ...port.inputs[0], path: 'examples/data/escape.txt' }] }), /resolves outside examples/)
  assert.throws(() => check({ inputs: [{ ...port.inputs[0], target: '../escape.txt' }] }), /outside the staged bundle/)
  assert.throws(() => check({ inputs: [...port.inputs, { ...port.inputs[0], target: 'data' }] }), /conflicting input target/)
})

function* elements(node) {
  if (node.tagName) yield node
  for (const child of node.childNodes ?? []) yield* elements(child)
}

test('build emits both browsable catalogs, valid reading links and existing guides', () => {
  const dist = new URL('../dist/', import.meta.url)
  function page(slug) {
    return [...elements(parse(readFileSync(new URL(slug + '/index.html', dist), 'utf8')))]
  }
  function attributes(elements, tag, field) {
    return elements.filter(({ tagName }) => tagName === tag)
      .flatMap(({ attrs }) => attrs.filter(({ name }) => name === field).map(({ value }) => value))
  }

  function textOf(node) {
    return node.value ?? (node.childNodes ?? []).map(textOf).join('')
  }

  const tutorials = page('tutorials')
  const gallery = page('code-gallery')
  const tutorialNodes = attributes(tutorials, 'li', 'id').filter((id) => /^reading-step-/.test(id))
  const galleryNodes = attributes(gallery, 'a', 'id').filter((id) => /^reading-/.test(id))
  assert.equal(tutorialNodes.length, 91)
  assert.equal(galleryNodes.length, 32)
  assert.deepEqual(tutorialNodes.slice(0, 3), ['reading-step-1', 'reading-step-2', 'reading-step-3'])
  const tutorialHeadings = attributes(tutorials, 'h2', 'id')
  assert.ok(!tutorialHeadings.includes('browse-by-topic'))
  assert.ok(!tutorialHeadings.includes('reading-dependency-graph'))
  const galleryHeadings = attributes(gallery, 'h2', 'id')
  assert.ok(galleryHeadings.includes('browse-by-topic'))
  assert.ok(galleryHeadings.includes('reading-dependency-graph'))
  const galleryLinks = attributes(gallery, 'a', 'href')
  assert.ok(galleryLinks.includes(sitePath('tutorials/#reading-step-4')))
  assert.ok(galleryLinks.includes(sitePath('code-gallery/#reading-quasi-static-finite-strain-compressible-elasticity')))
  assert.ok(attributes(tutorials, 'a', 'href').includes(sitePath('code-gallery/#reading-mcmc-laplace')))
  assert.ok(galleryLinks.includes('https://dealii.org/9.8.0/doxygen/deal.II/code_gallery_MCMC_Laplace.html'))
  for (const { collection, slug, status } of readCatalog().entries) {
    if (status !== 'planned') continue
    const root = collection === 'tutorial' ? 'tutorials' : 'code-gallery'
    assert.ok(!existsSync(new URL(`${root}/${slug}/index.html`, dist)), `planned chapter ${slug}`)
  }
  const tutorialLinks = attributes(tutorials, 'a', 'href')
  assert.ok(tutorialLinks.includes(sitePath('tutorials/step-6/')))
  const step6Links = attributes(page('tutorials/step-6'), 'a', 'href')
  const { upstream } = readCatalog().entries.find(({ id }) => id === 'step-6')
  assert.ok(step6Links.includes(upstream.documentation))
  assert.ok(step6Links.includes(upstream.source))
  const guides = attributes(page('guides'), 'a', 'href')
  const registry = guideCatalog()
  for (const [id, cell, notebook, output] of [
    ['step6-flux-jump', 'jump-results', 'flux_jump.ipynb', 'Squared jump integral: 16'],
    ['step6-solution-transfer', 'transfer-results', 'solution_transfer.ipynb', 'One mesh change: 20'],
  ]) {
    const extension = registry.find((guide) => guide.id === id)
    assert.equal(extension?.status, 'published')
    assert.ok(extension.related.includes('step-6'))
    const chapter = page(extension.route)
    const result = chapter.find(({ attrs }) => attrs.some(({ name, value }) =>
      name === 'data-notebook-cell' && value === cell))
    assert.ok(result, `rendered result cell for ${id}`)
    assert.ok([...elements(result)].some((node) =>
      node.tagName === 'pre' && textOf(node).includes(output)), `inline result for ${id}`)
    if (id === 'step6-solution-transfer') {
      const plot = chapter.find(({ attrs }) => attrs.some(({ name, value }) =>
        name === 'data-notebook-cell' && value === 'transfer-plot'))
      assert.ok(plot && attributes([...elements(plot)], 'img', 'src').length, 'inline transfer plot')
    }
    assert.ok(attributes(chapter, 'a', 'href').includes(sitePath(`downloads/guide/${id}/${notebook}`)))
  }
  for (const { route, status, related } of registry) {
    if (status === 'implemented') continue
    assert.ok(guides.includes(sitePath(`${route}/`)), `Guide index link for ${route}`)
    const guide = page(route)
    assert.ok(guide.length)
    if (related.includes('step-6')) {
      assert.ok(step6Links.includes(sitePath(`${route}/`)), `Step 6 link to ${route}`)
      assert.ok(attributes(guide, 'a', 'href').includes(sitePath('tutorials/step-6/')),
        `${route} link back to Step 6`)
    }
  }
})
