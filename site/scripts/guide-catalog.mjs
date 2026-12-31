import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import Ajv from 'ajv'
import schema from '../catalog/guides.schema.json' with { type: 'json' }
import { sitePath } from './site-base.mjs'

export const guideCatalogFile = 'site/scripts/tutorial-guides.json'
const repository = fileURLToPath(new URL('../../', import.meta.url))
const validate = new Ajv({ strict: false }).compile(schema)
const collections = { tutorial: 'tutorials', gallery: 'code-gallery' }
const chapterRoute = (entry) => `${collections[entry.collection]}/${entry.slug}`
const safePath = (filename) => filename.split('/').every((part) => part !== '.' && part !== '..')
const escapeMarkdown = (label) => label.replace(/[\\`*_\[\]<>|&]/g, '\\$&')

export function guideCatalog(root = repository) {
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
    const links = related.map((name) => {
      const entry = chapters.get(name)
      if (!entry) throw new Error(`Guide ${id}: unknown related chapter ${name}`)
      const label = entry.collection === 'tutorial' ? `${name} · ${entry.title}` : entry.title
      const url = entry.status === 'published' ? sitePath(`${chapterRoute(entry)}/`)
        : sitePath(`${collections[entry.collection]}/#reading-${entry.slug}`)
      return `[${escapeMarkdown(label)}](${url})`
    })
    const after = links.length ? `## Related chapters\n\n${links.map((link) => `- ${link}`).join('\n')}` : ''
    if (status === 'published') {
      const entry = { ...guide, collection: 'guide', slug: id, python: source, assets: [] }
      pages.push({ slug: route, title, description, entry, after, legacySource: guide.legacy_source })
    } else if (status === 'static') {
      pages.push({ slug: route, source, description, downloads: guide.downloads, after })
    }
  }
  const body = guides.filter(({ status }) => status !== 'implemented')
    .map(({ route, title, description }) => `- [${escapeMarkdown(title)}](${sitePath(`${route}/`)}) · ${escapeMarkdown(description)}`)
    .join('\n')
  return [{ slug: 'guides', title: 'Guides', description: 'Standalone Python examples and how-to guides.', body }, ...pages]
}
