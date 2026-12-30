import assert from 'node:assert/strict'
import { test } from 'node:test'
import { displayMath, guideContent } from './guides.mjs'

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
    message: 'Guide heading missing in README.md',
  })
})

test('normalizes display delimiters and preserves literal code fences', () => {
  const equation = ['\\[', 'x^2', '\\]'].join('\n')
  for (const fence of ['```', '~~~', '````']) {
    const code = [fence + 'text', equation, fence].join('\n')
    assert.equal(displayMath(equation + '\n' + code), '$$\nx^2\n$$\n' + code)
  }
})
