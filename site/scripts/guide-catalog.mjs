import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import Ajv from 'ajv'
import schema from '../catalog/guides.schema.json' with { type: 'json' }
import { readEffectiveCatalog } from '../catalog/validate.mjs'
import { sitePath } from './site-base.mjs'

export const guideCatalogFile = 'site/scripts/tutorial-guides.json'
const repository = fileURLToPath(new URL('../../', import.meta.url))
const validate = new Ajv({ strict: false }).compile(schema)
const collections = { tutorial: 'tutorials', gallery: 'code-gallery', native: 'native-tutorials' }
const chapterRoute = (entry) => `${collections[entry.collection]}/${entry.slug}`
const safePath = (filename) => filename.split('/').every((part) => part !== '.' && part !== '..')
const escapeMarkdown = (label) => label.replace(/[\\`*_\[\]<>|&]/g, '\\$&')

export function guideCatalog(root = repository) {
  if (existsSync(path.join(root, 'site/catalog/catalog.json'))) {
    return readEffectiveCatalog(root).entries.filter(({ collection }) => collection === 'guide')
  }
  const filename = path.join(root, guideCatalogFile)
  const catalog = JSON.parse(readFileSync(filename))
  if (!validate(catalog)) {
    const { instancePath, message } = validate.errors[0]
    throw new Error(`Invalid Guides catalog at ${instancePath || '/'}: ${message}`)
  }
  const ids = new Set()
  const routes = new Set()
  for (const { id, route, source, status, downloads, inputs, legacy_source } of catalog.entries) {
    if (ids.has(id) || routes.has(route)) throw new Error(`Duplicate guide ID or route: ${id} (${route})`)
    const files = [source, ...(downloads ?? []), ...inputs.flatMap((input) =>
      typeof input === 'string' ? [input] : [input.path, input.target])]
    if (legacy_source) files.push(legacy_source)
    if (!files.every(safePath)) throw new Error(`Unsafe path in guide ${id}`)
    if (status !== 'static' && !source.startsWith(`examples/guides/${id}/`)) {
      throw new Error(`Guide ${id}: expected its source under examples/guides/${id}/`)
    }
    ids.add(id)
    routes.add(route)
  }
  return catalog.entries
}

export function guidePages(numbered, guides) {
  const chapters = new Map(numbered.entries.map((entry) => [entry.id, entry]))
  const reserved = new Set(['guides', ...Object.values(collections), ...numbered.entries.map(chapterRoute)])
  const pages = []
  for (const guide of guides) {
    const { id, title, route, source, description, related, status } = guide
    if (reserved.has(route)) throw new Error(`Guide route "${route}" conflicts with a catalog page`)
    const worked = status === 'static' ? (guide.related_links ?? []).filter(({ worked }) => worked) : []
    const links = guide.related_links?.filter(({ worked }) => !worked).map(resolvedLink) ?? related.map((name) => {
      const entry = chapters.get(name)
      if (!entry) throw new Error(`Guide ${id}: unknown related chapter ${name}`)
      const label = entry.collection === 'tutorial' ? `${name} · ${entry.title}` : entry.title
      const url = entry.status === 'published' ? sitePath(`${chapterRoute(entry)}/`)
        : sitePath(`${collections[entry.collection]}/#reading-${entry.slug}`)
      return `[${escapeMarkdown(label)}](${url})`
    })
    const sections = []
    if (worked.length) sections.push('## See it in a tutorial', worked.map((link) => `- ${resolvedLink(link)}`).join('\n'))
    if (links.length) sections.push('## Related chapters', links.map((link) => `- ${link}`).join('\n'))
    const after = sections.join('\n\n')
    if (status === 'published') {
      const entry = { collection: 'guide', slug: id, python: source, assets: [], ...guide }
      pages.push({ slug: route, title, description, entry, after, legacySource: guide.legacy_source })
    } else if (status === 'static') {
      pages.push({ slug: route, source, description, downloads: guide.downloads, after })
    }
  }
  const visible = guides.filter(({ status }) => status !== 'implemented')
  const core = visible.filter(({ order = 100 }) => order < 100)
    .sort((left, right) => left.order - right.order)
  const specialized = visible.filter(({ order = 100 }) => order >= 100)
  const body = core.length
    ? ['## Core tasks', core.map(listItem).join('\n'),
        ...(specialized.length ? ['## Specialized recipes', specialized.map(listItem).join('\n')] : [])].join('\n\n')
    : specialized.map(listItem).join('\n')

  return [{ slug: 'guides', title: 'Guides', description: 'Standalone Python examples and how-to guides.', body }, ...pages]
}


function resolvedLink({ id, title, route, section }) {
  const label = id.startsWith('step-') ? `${id} · ${title}` : title
  return `[${escapeMarkdown(label)}](${sitePath(`${route}/`)}${section ? '#' + section : ''})`
}

function listItem({ route, title, description }) {
  const link = `- [${escapeMarkdown(title)}](${sitePath(`${route}/`)})`
  return description ? `${link} · ${escapeMarkdown(description)}` : link
}

export function nativePages(entries, guides) {
  return [
    { slug: 'native-tutorials', title: 'Native tutorials',
      description: 'Original examples for learning py-dealii.',
      body: entries.length ? entries.map(listItem).join('\n') : 'No native tutorials have been published yet.' },
    ...entries.map((entry) => {
      const links = entry.related_links.map(resolvedLink)
      const relatedGuides = guides
        .filter((guide) => guide.status !== 'implemented' && guide.related_links?.some(({ id }) => id === entry.id))
        .map(({ title, route }) => resolvedLink({ title, route, id: '' }))
      const sections = [`[All native tutorials](${sitePath('native-tutorials/')})`]
      if (links.length) sections.push('## Related chapters', links.map((link) => `- ${link}`).join('\n'))
      if (relatedGuides.length) sections.push('## Related guides', relatedGuides.map((link) => `- ${link}`).join('\n'))
      return { slug: entry.route, title: entry.title, description: entry.description, entry,
        after: sections.join('\n\n') }
    }),
  ]
}
