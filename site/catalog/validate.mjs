import { execFileSync } from 'node:child_process'
import { realpathSync, statSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import Ajv from 'ajv'
import schema from './schema.json' with { type: 'json' }
import pins from './upstream.json' with { type: 'json' }

export const catalogRepository = fileURLToPath(new URL('../../', import.meta.url))

const validateShape = new Ajv().compile(schema)

function checkFile(repository, root, filename, field) {
  if (filename.split('/').some((part) => part === '.' || part === '..')
      || !filename.startsWith(root + '/')) {
    throw new Error(`${field}: ${filename} is outside ${root}`)
  }
  const absolute = path.join(repository, filename)
  let resolved
  try {
    resolved = realpathSync(absolute)
  } catch (error) {
    if (error.code !== 'ENOENT' && error.code !== 'ENOTDIR') throw error
    throw new Error(`${field}: missing file ${filename}`)
  }
  if (!resolved.startsWith(path.join(repository, root) + path.sep)) {
    throw new Error(`${field}: ${filename} resolves outside ${root}`)
  }
  if (!statSync(resolved).isFile()) throw new Error(`${field}: expected a file at ${filename}`)
}

function validateEntry(entry, repository) {
  const { id, collection, slug, upstream, python, inputs, page, assets } = entry
  const tutorial = collection === 'tutorial'
  const step = /^step-([1-9][0-9]*)$/.exec(id)
  if (tutorial && (!step || slug !== id)) throw new Error(`${id}: invalid numbered tutorial ID or slug`)
  if (!tutorial && (step || id === 'Magneto_Active_Polymers_Book')) {
    throw new Error(`${id}: invalid Gallery project ID`)
  }

  const revision = tutorial ? pins.tutorial_revision : pins.gallery_revision
  const repositoryURL = 'https://github.com/dealii/' + (tutorial ? 'dealii' : 'code-gallery')
  const documentationName = tutorial ? 'step_' + step[1] : 'code_gallery_' + id.replaceAll('-', '_')
  const documentation = `https://dealii.org/${pins.documentation_version}/doxygen/deal.II/${documentationName}.html`
  const source = `${repositoryURL}/tree/${revision}/${tutorial ? 'examples/' : ''}${id}`
  const license = `${repositoryURL}/blob/${revision}/LICENSE.md`
  const pinned = { revision, documentation, source, license }
  if (upstream.commit !== undefined) pinned.commit = tutorial ? pins.tutorial_commit : revision
  if (upstream.program !== undefined && tutorial) {
    pinned.program = `${repositoryURL}/blob/${pins.tutorial_commit}/examples/${id}/${id}.cc`
  }
  for (const [field, expected] of Object.entries(pinned)) {
    if (upstream[field] !== expected) throw new Error(`${id}: upstream.${field} must be ${expected}`)
  }

  const docsRoot = tutorial ? 'docs/tutorials' : 'docs/code-gallery'
  if (python !== null) {
    const sourceRoot = tutorial ? `examples/step${step[1]}` : `examples/gallery/${id}`
    if (!python.endsWith('.py') || (tutorial && python !== `${sourceRoot}/step${step[1]}.py`)) {
      throw new Error(`${id}: invalid canonical Python file ${python}`)
    }
    checkFile(repository, sourceRoot, python, `${id}.python`)
  }
  if (page !== null) {
    if (!page.endsWith('.md')) throw new Error(`${id}: expected a Markdown page`)
    checkFile(repository, docsRoot, page, `${id}.page`)
  }
  for (const asset of assets) checkFile(repository, docsRoot, asset, `${id}.assets`)

  const stagedPaths = new Set(python ? [path.posix.basename(python)] : [])
  for (const { path: input, target } of inputs) {
    if (target.split('/').some((part) => part === '.' || part === '..')) {
      throw new Error(`${id}: input target ${target} is outside the staged bundle`)
    }
    for (const existing of stagedPaths) {
      if (target === existing || target.startsWith(existing + '/') || existing.startsWith(target + '/')) {
        throw new Error(`${id}: conflicting input target ${target}`)
      }
    }
    stagedPaths.add(target)
    checkFile(repository, 'examples', input, `${id}.inputs`)
  }
}

export function validateCatalog(catalog, root = catalogRepository) {
  if (!validateShape(catalog)) {
    throw new Error(`Invalid catalog: ${validateShape.errors.map(({ instancePath, message }) =>
      `${instancePath || '/'} ${message}`).join(', ')}`)
  }

  const repository = realpathSync(root)
  const byId = new Map()
  const bySlug = new Set()
  for (const entry of catalog.entries) {
    const { id, slug } = entry
    if (byId.has(id)) throw new Error(`Duplicate catalog ID ${id}`)
    if (bySlug.has(slug)) throw new Error(`Duplicate catalog slug ${slug}`)
    validateEntry(entry, repository)
    byId.set(id, entry)
    bySlug.add(slug)
  }

  const visited = new Set()
  const active = new Set()
  function visit(id) {
    if (active.has(id)) throw new Error(`Prerequisite cycle: ${[...active, id].join(' -> ')}`)
    if (visited.has(id)) return
    active.add(id)
    for (const prerequisite of byId.get(id).prerequisites) {
      if (!byId.has(prerequisite)) throw new Error(`${id}: missing prerequisite ${prerequisite}`)
      visit(prerequisite)
    }
    active.delete(id)
    visited.add(id)
  }
  for (const [id, entry] of byId) {
    visit(id)
    if (entry.followups && JSON.stringify(entry.followups) !== JSON.stringify(
      catalog.entries.filter(({ prerequisites }) => prerequisites.includes(id)).map(({ id }) => id)
    )) throw new Error(`${id}: inconsistent followups`)
  }
  return catalog
}

export function readCatalog(root = catalogRepository) {
  const catalog = execFileSync('python3', [
    path.join(catalogRepository, 'scripts/tutorial_catalog.py'), '--repository', root,
  ], { encoding: 'utf8' })
  return validateCatalog(JSON.parse(catalog), root)
}

export function readEffectiveCatalog(root = catalogRepository) {
  const raw = execFileSync('python3', [
    path.join(catalogRepository, 'scripts/guide_catalog.py'), '--repository', root,
  ], { encoding: 'utf8' })
  const catalog = JSON.parse(raw)
  validateCatalog({ ...catalog, entries: catalog.entries.filter(({ collection }) =>
    collection === 'tutorial' || collection === 'gallery') }, root)
  return catalog
}
