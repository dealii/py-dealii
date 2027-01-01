import { createHash } from 'node:crypto'
import { readFile, readdir } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { displayMath } from './guides.mjs'
import { renderPagePart } from './page-render-cache.mjs'
import { sitePath } from './site-base.mjs'

const repository = fileURLToPath(new URL('../../', import.meta.url))
const fragments = path.join(repository, 'docs/reference/api')
const indexes = { runtime: 'reference/python', compiler: 'reference/ufl' }
const distributions = { runtime: 'py-dealii', compiler: 'dealii-ufl' }
const fullName = /^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$/
const revisionPattern = /^[0-9a-f]{40}$/
const capabilityStatuses = new Set(['Tested', 'Unsupported', 'Untested'])
const sha256 = (text) => createHash('sha256').update(text).digest('hex')
const leaf = (name) => name.split('.').at(-1)
const slugPart = (name) => leaf(name).toLowerCase().replaceAll('_', '-')
const anchor = (name) => leaf(name).toLowerCase()
const localURL = (slug, target = '') => sitePath(`${slug}/${target ? `#${target}` : ''}`)

function assertEntry(symbol, names) {
  if (!fullName.test(symbol.name) || names.has(symbol.name) ||
      !['function', 'method', 'class', 'property', 'constant', 'attribute', 'namespace'].includes(symbol.kind) ||
      typeof symbol.doc !== 'string' || !Array.isArray(symbol.members) || !Array.isArray(symbol.signatures) ||
      symbol.signatures.some(({ text, doc }) => typeof text !== 'string' || typeof doc !== 'string' ||
        !text.startsWith(symbol.name + '(')) ||
      (['function', 'method'].includes(symbol.kind) && !symbol.signatures.length)) {
    throw new Error(`Invalid or duplicate reference record for ${symbol.name}`)
  }
  names.add(symbol.name)
  for (const member of symbol.members) {
    if (!member.name.startsWith(symbol.name + '.')) throw new Error(`Invalid member ${member.name}`)
    assertEntry(member, names)
  }
}

export async function apiArtifacts(directory, expectedRevision) {
  const names = new Set()
  const artifacts = await Promise.all(Object.keys(indexes).map(async (kind) => {
    const filename = path.join(directory, `${kind}.json`)
    const raw = await readFile(filename, 'utf8').catch((error) => {
      if (error.code !== 'ENOENT') throw error
      throw new Error(`Missing ${kind} API artifact. Generate it from the installed wheel.`, { cause: error })
    })
    const { document, sha256: digest } = JSON.parse(raw)
    if (typeof document !== 'string' || sha256(document) !== digest) {
      throw new Error(`Invalid ${kind} API artifact checksum`)
    }
    const artifact = JSON.parse(document)
    if (artifact.schema !== 1 || artifact.kind !== kind || artifact.distribution !== distributions[kind] ||
        !revisionPattern.test(artifact.revision) || typeof artifact.version !== 'string' ||
        !Array.isArray(artifact.contexts) || !Array.isArray(artifact.modules) || !artifact.modules.length) {
      throw new Error(`Invalid ${kind} API artifact provenance or schema`)
    }
    if (expectedRevision && expectedRevision !== artifact.revision) {
      throw new Error(`Stale ${kind} API artifact at ${artifact.revision}. Expected ${expectedRevision}.`)
    }
    for (const module of artifact.modules) {
      if (typeof module.name !== 'string' || !Array.isArray(module.exports) || !module.exports.length) {
        throw new Error(`Invalid ${kind} API module ${module.name}`)
      }
      for (const symbol of module.exports) {
        if (!symbol.name.startsWith(module.name + '.')) throw new Error(`Unexpected export ${symbol.name}`)
        assertEntry(symbol, names)
      }
    }
    if (kind === 'runtime' && artifact.contexts.length) {
      const { columns, operations } = artifact.capabilities ?? {}
      if (!Array.isArray(columns) || columns.length !== 7 || new Set(columns).size !== columns.length ||
          columns.some((label) => typeof label !== 'string') || !Array.isArray(operations) ||
          !operations.length || new Set(operations.map(({ name }) => name)).size !== operations.length ||
          operations.some(({ name, status }) => typeof name !== 'string' || !Array.isArray(status) ||
            status.length !== columns.length || status.some((value) => !capabilityStatuses.has(value)))) {
        throw new Error('Invalid runtime dimension capability records')
      }
    }
    return artifact
  }))
  if (new Set(artifacts.map(({ revision }) => revision)).size !== 1) {
    throw new Error('Runtime and compiler API artifacts must describe the same revision')
  }
  return artifacts
}

export function referenceNotes(markdown) {
  // The legacy pages still supply the how-tos and deep-link headings while
  // open feature branches can keep editing their prose. Signature fences are
  // generated solely from the installed artifact.
  return markdown.replace(/^```text wrap\r?\n[\s\S]*?^```[ \t]*$/gm, '').trim()
}

async function authoredFragments() {
  const result = new Map()
  const files = (await readdir(fragments)).filter((file) => file.endsWith('.md')).sort()
  for (const file of files) {
    const text = await readFile(path.join(fragments, file), 'utf8')
    const [, name, body] = /^# ([^\r\n]+)\r?\n([\s\S]*)$/.exec(text) ?? []
    if (!fullName.test(name ?? '') || !body?.trim() || result.has(name)) {
      throw new Error(`Invalid or duplicate API fragment ${file}`)
    }
    result.set(name, body.trim())
  }
  return result
}

function signatureBlock(text) {
  const ticks = '`'.repeat(Math.max(3, ...[...text.matchAll(/`+/g)].map(([run]) => run.length + 1)))
  return `${ticks}text wrap\n${text}\n${ticks}`
}

function symbolBody(symbol, notes, level) {
  const labels = []
  if (symbol.kind === 'property') labels.push(symbol.writable ? 'Writable property.' : 'Read-only property.')
  if (symbol.type) labels.push(signatureBlock(`${symbol.name}: ${symbol.type}`))
  if ('value' in symbol) labels.push(signatureBlock(`${symbol.name} = ${symbol.value}`))
  const sections = symbol.signatures.flatMap(({ text, doc }) => [signatureBlock(text), doc])
  for (const member of symbol.members) {
    sections.push(`${'#'.repeat(level)} \`${leaf(member.name)}\``, symbolBody(member, notes, level + 1))
  }
  return [...labels, symbol.doc, notes.get(symbol.name), ...sections].filter(Boolean).join('\n\n')
}

function dimensionsTable(capabilities) {
  if (!capabilities) return ''
  const { columns, operations } = capabilities
  const row = (cells) => `| ${cells.join(' | ')} |`
  return [
    '## Availability by dimension',
    '**Tested** indicates evidence for the stated scope. **Unsupported** indicates a missing registration or an explicit limit. **Untested** indicates an installed operation without evidence at this scope.',
    'Shared quadrature descriptors and update flags do not imply that every consumer or reference cell supports them. Grid generator rows identify the cell family produced by the operation.',
    [row(['Operation', ...columns]), row(['---', ...columns.map(() => ':---:')]), ...operations.map(({ name, status }) =>
      row([`\`${name}\``, ...status]))].join('\n'),
  ].join('\n\n')
}

export function referencePages(artifacts, notes) {
  const pages = new Map()
  const links = new Map(Object.entries(indexes).map(([kind, slug]) => [kind, { slug, links: [] }]))
  const capabilities = dimensionsTable(artifacts.find(({ kind }) => kind === 'runtime')?.capabilities)
  const used = new Set()
  const add = (slug, title, body) => {
    if (pages.has(slug)) throw new Error(`Duplicate API route ${slug}`)
    pages.set(slug, { title, body })
  }
  const recordNotes = (symbol) => {
    if (notes.has(symbol.name)) used.add(symbol.name)
    for (const member of symbol.members) recordNotes(member)
  }
  for (const artifact of artifacts) {
    const { slug, links: indexLinks } = links.get(artifact.kind)
    for (const module of artifact.modules) {
      if (artifact.kind === 'runtime') {
        for (const symbol of module.exports) {
          recordNotes(symbol)
          const route = `${slug}/${slugPart(symbol.name)}`
          indexLinks.push(`- [\`${leaf(symbol.name)}\`](${localURL(route)})`)
          const members = symbol.members.map((member) =>
            `- [\`${leaf(member.name)}\`](${localURL(route, anchor(member.name))})`).join('\n')
          add(route, symbol.name, [
            `[Python API index](${localURL(slug)})`,
            members && '## Members\n\n' + members,
            symbolBody(symbol, notes, 2),
            symbol.name === 'dealii.Dimensions' && capabilities,
          ].filter(Boolean).join('\n\n'))
        }
      } else {
        const route = `${slug}/${slugPart(module.name)}`
        indexLinks.push(`- [\`${module.name}\`](${localURL(route)})`)
        for (const symbol of module.exports) recordNotes(symbol)
        const members = module.exports.map((symbol) =>
          `- [\`${leaf(symbol.name)}\`](${localURL(route, anchor(symbol.name))})`).join('\n')
        add(route, module.name, [
          `[UFL API index](${localURL(slug)})`, module.doc,
          '## Exports\n\n' + members,
          ...module.exports.map((symbol) => `## \`${leaf(symbol.name)}\`\n\n${symbolBody(symbol, notes, 3)}`),
        ].filter(Boolean).join('\n\n'))
      }
    }
  }
  for (const name of notes.keys()) {
    if (!used.has(name)) throw new Error(`API fragment targets a symbol absent from the installed packages: ${name}`)
  }
  return { pages, links, capabilities }
}

export function withApiReference(loader) {
  return {
    ...loader,
    async load(context) {
      await loader.load(context)
      const directory = process.env.PY_DEALII_API
      const revision = process.env.PY_DEALII_API_REVISION
      if (!directory && revision) throw new Error('Expected installed API artifacts (PY_DEALII_API)')
      const generated = directory
        ? referencePages(await apiArtifacts(directory, revision), await authoredFragments())
        : undefined
      const renderer = sha256(await readFile(fileURLToPath(import.meta.url)))

      async function render(slug, title, body, previous) {
        const filename = previous?.filePath && path.resolve(fileURLToPath(context.config.root), previous.filePath)
        const fileURL = filename ? pathToFileURL(filename) : undefined
        const markdown = displayMath(body)
        const renderMarkdown = () => context.renderMarkdown(markdown, { fileURL })
        const rendered = previous
          ? await renderMarkdown()
          : await renderPagePart('api', slug, [renderer, markdown], renderMarkdown)
        const data = previous?.data ?? await context.parseData({ id: slug, data: { title } })
        context.store.set({ id: slug, data, body, rendered, filePath: previous?.filePath,
          assetImports: rendered.metadata?.imagePaths })
      }

      for (const [kind, slug] of Object.entries(indexes)) {
        const existing = context.store.get(slug)
        if (!existing) throw new Error(`Reference index ${slug} is missing`)
        const links = generated?.links.get(kind).links.join('\n')
        const index = links ?? 'Generate the installed API artifacts to include the symbol index in a local preview.'
        await render(slug, existing.data.title, `## Public API\n\n${index}\n\n${referenceNotes(existing.body)}`, existing)
      }
      if (generated) {
        const verification = 'verification/results'
        const existing = context.store.get(verification)
        if (existing && generated.capabilities) {
          await render(verification, existing.data.title, `${existing.body}\n\n${generated.capabilities}`, existing)
        }
        await Promise.all([...generated.pages].map(([slug, { title, body }]) => render(slug, title, body)))
      }
    },
  }
}
