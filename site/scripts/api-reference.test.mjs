import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { apiArtifacts, referenceNotes, referencePages } from './api-reference.mjs'
import { sitePath } from './site-base.mjs'

const revision = 'a'.repeat(40)
const symbol = (name, kind = 'function', members = []) => ({
  name, kind, members, doc: 'Describe a supported operation.',
  signatures: [{ text: `${name}(value=None)`, doc: '' }],
})
const runtime = {
  schema: 1, revision, kind: 'runtime', distribution: 'py-dealii', version: 'test', contexts: [],
  modules: [{ name: 'dealii', doc: '', exports: [symbol('dealii.GridIn', 'class')] }],
}
const compiler = {
  schema: 1, revision, kind: 'compiler', distribution: 'dealii-ufl', version: 'test', contexts: [],
  modules: [{ name: 'dealii_ufl.forms', doc: '', exports: [symbol('dealii_ufl.forms.lower_form')] }],
}

async function write(folder, artifact, checksum) {
  const document = JSON.stringify(artifact)
  const sha256 = checksum ?? createHash('sha256').update(document).digest('hex')
  await writeFile(path.join(folder, `${artifact.kind}.json`), JSON.stringify({ document, sha256 }))
}

test('loads matching artifacts and rejects missing, stale and changed metadata', async () => {
  const folder = await mkdtemp(path.join(tmpdir(), 'dealii-api-'))
  try {
    await write(folder, compiler)
    await assert.rejects(apiArtifacts(folder, revision), /Missing runtime API artifact/)
    await write(folder, runtime)
    assert.deepEqual(await apiArtifacts(folder, revision), [runtime, compiler])
    await assert.rejects(apiArtifacts(folder, 'b'.repeat(40)), /Stale .* API artifact/)
    await write(folder, { ...runtime, revision: 'b'.repeat(40) })
    await assert.rejects(apiArtifacts(folder), /must describe the same revision/)
    await write(folder, runtime, 'invalid')
    await assert.rejects(apiArtifacts(folder, revision), /Invalid runtime API artifact checksum/)
    const undocumented = structuredClone(runtime)
    undocumented.modules[0].exports[0].signatures = undefined
    await write(folder, undocumented)
    await assert.rejects(apiArtifacts(folder, revision), /Invalid .*reference record/)
  } finally {
    await rm(folder, { recursive: true, force: true })
  }
})

test('a newly installed method updates one generated page and preserves canonical routes', () => {
  const initial = referencePages([runtime, compiler], new Map())
  const extended = structuredClone(runtime)
  const name = 'dealii.GridIn.read_tagged'
  extended.modules[0].exports[0].members.push(symbol(name, 'method'))
  const notes = new Map([[name, 'This reader keeps the boundary tags.']])
  const generated = referencePages([extended, compiler], notes)
  const page = generated.pages.get('reference/python/gridin')
  assert.match(page.body, /dealii\.GridIn\.read_tagged\(value=None\)/)
  assert.match(page.body, /This reader keeps the boundary tags\./)
  assert.ok(page.body.includes(sitePath('reference/python/gridin/#read_tagged')))
  assert.ok(generated.links.get('runtime').links[0].includes(sitePath('reference/python/gridin/')))
  assert.deepEqual(generated.pages.get('reference/ufl/forms'), initial.pages.get('reference/ufl/forms'))
  assert.deepEqual(generated.links, initial.links)
  assert.throws(() => referencePages([runtime, compiler], notes), /fragment targets a symbol absent/)
})

test('loads and renders a nested runtime namespace', async () => {
  const folder = await mkdtemp(path.join(tmpdir(), 'dealii-api-'))
  try {
    const extended = structuredClone(runtime)
    extended.modules[0].exports.push({
      ...symbol('dealii.hp', 'namespace', [symbol('dealii.hp.FECollection', 'class')]),
      signatures: [],
    })
    await write(folder, extended)
    await write(folder, compiler)
    const artifacts = await apiArtifacts(folder, revision)
    const page = referencePages(artifacts, new Map()).pages.get('reference/python/hp')
    assert.match(page.body, /dealii\.hp\.FECollection\(value=None\)/)
  } finally {
    await rm(folder, { recursive: true, force: true })
  }
})

test('renders the same dimension capability matrix for the reference and verification', () => {
  const described = structuredClone(runtime)
  described.modules[0].exports.push(symbol('dealii.Dimensions', 'class'))
  described.capabilities = {
    columns: ['(1, 1)', '(1, 2)', '(1, 3)', '(2, 2) quadrilateral', '(2, 2) triangle', '(2, 3)', '(3, 3)'],
    operations: [{
      name: 'GridGenerator.parallelogram',
      status: ['Unsupported', 'Unsupported', 'Unsupported', 'Unsupported', 'Unsupported', 'Tested', 'Unsupported'],
    }],
  }
  const result = referencePages([described, compiler], new Map())
  const dimension = result.pages.get('reference/python/dimensions')
  assert.ok(dimension.body.endsWith(result.capabilities))
  assert.match(result.capabilities, /\(2, 2\) quadrilateral \| \(2, 2\) triangle/)
  assert.match(result.capabilities, /`GridGenerator\.parallelogram` \| (?:Unsupported \| ){5}Tested \| Unsupported/)
})

test('preserves legacy guide anchors and runnable examples while omitting printed inventories', () => {
  const text = '## Solves and reports\n\n```text wrap\nd.solve(...)\n```\n\n' +
    '### Solving a raw sparse system\n\n```python\nd.solve(A, u, b)\n```'
  const notes = referenceNotes(text)
  assert.match(notes, /## Solves and reports/)
  assert.match(notes, /### Solving a raw sparse system/)
  assert.match(notes, /```python\nd\.solve\(A, u, b\)/)
  assert.doesNotMatch(notes, /d\.solve\(\.\.\.\)/)
})
