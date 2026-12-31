import assert from 'node:assert/strict'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { displayMath, guideContent, linkFromGuide, readGuide } from './guides.mjs'
import { sections, standaloneGuides } from './manual.mjs'
import { github, sitePath } from './site-base.mjs'
import { guideCatalog, guidePages } from './guide-catalog.mjs'

const tutorials = guideCatalog()

test('the manual links directly to the index of published and static guides', () => {
  const navigation = sections.find(({ label }) => label === 'Guides')
  assert.deepEqual(navigation, { label: 'Guides', slug: 'guides' })
  const visible = tutorials.filter(({ status }) => status !== 'implemented')
  assert.deepEqual(standaloneGuides.map(({ slug }) => slug).sort(),
    ['guides', ...visible.map(({ route }) => route)].sort())
  for (const { route } of visible) {
    assert.ok(standaloneGuides.find(({ slug }) => slug === 'guides').body.includes(`(${sitePath(route + '/')})`))
  }
})

test('guide downloads are tracked as publication inputs', () => {
  for (const guide of tutorials) {
    for (const download of guide.downloads ?? []) {
      assert.ok(guide.inputs.includes(download), `${guide.route} must list ${download} as an input`)
    }
  }
})

test('extracts a whole guide or a named section from a canonical source', () => {
  const source = '# Source\n\n## Chapter\r\n\r\nHello.\n\n### Topic\n\nDetails.\n\n## Next\n\nOther.'
  const guide = guideContent(source, { source: 'docs/guide.md' })
  assert.equal(guide.title, 'Source')
  assert.match(guide.body, /^## Chapter/)
  assert.match(guide.body, /## Next/)
  assert.deepEqual(guideContent(source, { source: 'README.md', section: 'Chapter' }), {
    title: 'Chapter',
    body: 'Hello.\n\n### Topic\n\nDetails.',
  })
  assert.throws(() => guideContent(source, { source: 'README.md', section: 'Missing' }), {
    message: 'Guide section "Missing" missing in README.md',
  })
})

test('normalizes display delimiters and preserves literal code fences', () => {
  const equation = ['\\[', 'x^2', '\\]'].join('\n')
  for (const fence of ['```', '~~~', '````']) {
    const code = [fence + 'text', equation, fence].join('\n')
    assert.equal(displayMath(equation + '\n' + code), '$$\nx^2\n$$\n' + code)
  }
})

test('retains the preamble and selected sections with their original anchors', () => {
  const guide = [
    '# Status', '', 'Historical results.', '',
    '## Supported', '', 'Tested work.', '',
    '## Deferred', '', '```text', '## Code, not a heading', '```', '',
    '## Measurements', '', 'Recorded values.',
  ].join('\n')
  assert.deepEqual(guideContent(guide, {
    source: 'docs/status.md', sections: ['Supported', 'Measurements'],
  }), {
    title: 'Status',
    body: 'Historical results.\n\n## Supported\n\nTested work.\n\n## Measurements\n\nRecorded values.',
  })
  assert.throws(() => guideContent(guide, {
    source: 'docs/status.md', sections: ['Code, not a heading'],
  }), /Guide section "Code, not a heading" missing/)
})

test('reports the manifest slug and path for a missing canonical source', async () => {
  await assert.rejects(readGuide({ source: 'docs/missing-test-source.md', slug: 'missing' }), {
    message: 'Guide source "docs/missing-test-source.md" missing for "missing"',
  })
})

test('routes guide links to the site and preserves source files and images', () => {
  const links = [
    { type: 'link', url: 'tutorials/poisson.md#verification-record' },
    { type: 'link', url: 'tutorials/hyperelastic.md#initial-timing-protocol' },
    { type: 'link', url: '../README.md#start-jupyter-locally' },
    { type: 'link', url: '../notebooks/Poisson.ipynb' },
  ]
  linkFromGuide()({ type: 'root', children: links }, { path: fileURLToPath(new URL('../../docs/installation.md', import.meta.url)) })
  assert.deepEqual(links.map(({ url }) => url), [
    sitePath('tutorials/poisson/#verification-record'),
    sitePath('tutorials/hyperelastic/#initial-timing-protocol'),
    sitePath('start/notebooks/'),
    github + '/blob/main/notebooks/Poisson.ipynb',
  ])

  const image = { type: 'image', url: 'assets/poisson-convergence.png' }
  const poisson = { path: fileURLToPath(new URL('../../docs/tutorials/poisson.md', import.meta.url)) }
  const transform = linkFromGuide()
  transform({ type: 'root', children: [image] }, poisson)
  assert.equal(image.url, 'assets/poisson-convergence.png')
  assert.throws(() => transform({ type: 'root', children: [{ type: 'link', url: 'missing.md' }] }, poisson),
    /Invalid guide link missing.md/)
})


function registryRecord(guide) {
  const keys = ['id', 'route', 'title', 'description', 'status', 'source', 'legacy_source',
    'inputs', 'related', 'landingLabel', 'downloads', 'run_profile', 'expected_outputs']
  return Object.fromEntries(keys.filter((key) => Object.hasOwn(guide, key))
    .map((key) => [key, guide[key]]))
}

test('standalone guide registration rejects duplicate routes and unknown chapters', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'guides-catalog-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const file = path.join(root, 'site/scripts/tutorial-guides.json')
  mkdirSync(path.dirname(file), { recursive: true })
  const original = registryRecord(tutorials.find(({ status }) => status === 'static'))
  const write = (...entries) => writeFileSync(file, JSON.stringify({ schema_version: 1, entries }))
  write(original, { ...original, id: 'copy' })
  assert.throws(() => guideCatalog(root), /Duplicate guide ID or route/)
  write({ ...original, related: ['step-999'] })
  assert.throws(() => guidePages({ entries: [] }, guideCatalog(root)), /unknown related chapter step-999/)
  write({ ...original, route: 'tutorials/step-1' })
  const numbered = { entries: [{ collection: 'tutorial', id: 'step-1', slug: 'step-1' }] }
  assert.throws(() => guidePages(numbered, guideCatalog(root)), /conflicts with a catalog page/)
})


test('a runnable guide can preserve a legacy tutorial route and its authored links', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'guides-legacy-route-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const file = path.join(root, 'site/scripts/tutorial-guides.json')
  mkdirSync(path.dirname(file), { recursive: true })
  const chapter = { collection: 'tutorial', id: 'step-44', slug: 'step-44', title: 'Hyperelasticity', status: 'planned' }
  const catalog = { entries: [chapter] }
  const original = { ...registryRecord(tutorials.find(({ id }) => id === 'hyperelastic')), related: [chapter.id] }
  const write = (route) => writeFileSync(file, JSON.stringify({ schema_version: 1, entries: [{ ...original, route }] }))
  write('tutorials/hyperelastic')
  const [index, page] = guidePages(catalog, guideCatalog(root))
  assert.ok(index.body.includes(sitePath('tutorials/hyperelastic/')))
  assert.equal(page.slug, 'tutorials/hyperelastic')
  assert.equal(page.entry.slug, 'hyperelastic')
  assert.equal(page.legacySource, 'docs/tutorials/hyperelastic.md')
  assert.ok(page.after.includes(sitePath('tutorials/#reading-step-44')))
  write('tutorials/step-44')
  assert.throws(() => guidePages(catalog, guideCatalog(root)), /conflicts with a catalog page/)
})


test('guides lead with ordered core tasks and group specialized recipes afterward', () => {
  const guide = (id, title, order) => ({
    id, title, order, route: `guides/${id}`, description: '',
    source: `examples/guides/${id}/example.py`, status: 'published',
    related_links: [],
  })
  const [landing] = guidePages({ entries: [] }, [
    guide('advanced', 'Transfer a field', 100),
    guide('export', 'How do I export a field?', 40),
    guide('manual', 'How do I assemble with cell loops?', 20),
    guide('ufl', 'How do I assemble with UFL?', 10),
    guide('local', 'How do I assemble local UFL tensors?', 30),
  ])
  const position = (needle) => {
    const index = landing.body.indexOf(needle)
    assert.ok(index >= 0, needle)
    return index
  }
  const expected = ['## Core tasks', 'assemble with UFL', 'assemble with cell loops',
    'assemble local UFL tensors', 'export a field', '## Specialized recipes', 'Transfer a field']
  assert.deepEqual(expected.map(position), expected.map(position).sort((a, b) => a - b))
})
