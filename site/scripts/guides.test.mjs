import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { displayMath, guideContent, linkFromGuide, readGuide } from './guides.mjs'
import { guides } from './manual.mjs'
import { github, sitePath } from './site-base.mjs'
import tutorials from './tutorial-guides.json' with { type: 'json' }

test('registered tutorial guides are all included in the manual navigation', () => {
  const slugs = (entries) => entries.map(({ slug }) => slug).sort()
  assert.deepEqual(slugs(guides.filter((guide) => guide.slug.startsWith('tutorials/'))),
    slugs(tutorials))
})

test('guide downloads are tracked as publication inputs', () => {
  for (const guide of tutorials) {
    for (const download of guide.downloads ?? []) {
      assert.ok(guide.inputs.includes(download), `${guide.slug} must list ${download} as an input`)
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
    { type: 'link', url: '../README.md#start-jupyter-locally' },
    { type: 'link', url: '../notebooks/Poisson.ipynb' },
  ]
  linkFromGuide()({ type: 'root', children: links }, { path: fileURLToPath(new URL('../../docs/installation.md', import.meta.url)) })
  assert.deepEqual(links.map(({ url }) => url), [
    sitePath('tutorials/poisson/#verification-record'),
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
