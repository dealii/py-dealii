import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { catalogRepository } from '../catalog/validate.mjs'
import { sha256 } from './notebook-artifacts.mjs'
import { base } from './site-base.mjs'

const seed = process.env.PY_DEALII_RENDER_SEED
const output = process.env.PY_DEALII_RENDER_CACHE
export const renderCacheEnabled = !!output

const renderer = [
  '../.node-version', '../astro.config.mjs', '../package-lock.json', '../src/content.config.ts',
  '../catalog/executed-manifest.schema.json', '../catalog/pages.mjs', '../catalog/validate.mjs',
  '../catalog/guides.schema.json', './guide-catalog.mjs', './guides.mjs', './notebook-artifacts.mjs', './notebook-chapters.mjs', './notebook-site.mjs',
  './page-render-cache.mjs', './site-base.mjs',
]
let identity

function renderIdentity() {
  identity ??= Promise.all(renderer.map((file) => readFile(path.join(catalogRepository, 'site/scripts', file)).then(sha256)))
  return identity
}

async function get(folder, name, key) {
  if (!folder) return
  try {
    const { checksum, payload } = JSON.parse(await readFile(path.join(folder, name), 'utf8'))
    if (checksum !== sha256(payload)) throw new Error('render checksum mismatch')
    const record = JSON.parse(payload)
    if (record.key === key) return record.value
  } catch (error) {
    if (error.code !== 'ENOENT') console.log(`Render cache ignored ${name}: ${error.message}`)
  }
}

export async function renderPagePart(part, route, inputs, render) {
  if (!output) return render()
  const start = performance.now()
  const name = `${sha256(JSON.stringify([part, route]))}.json`
  const key = sha256(JSON.stringify([
    await renderIdentity(), process.version, process.platform, process.arch, base,
    process.env.PY_DEALII_SITE_URL, part, route, inputs,
  ]))
  const current = await get(output, name, key)
  if (current !== undefined) return current
  const previous = await get(seed, name, key)
  const value = previous ?? await render()
  const payload = JSON.stringify({ key, value })
  await mkdir(output, { recursive: true })
  const temporary = path.join(output, `${name}.${randomUUID()}.tmp`)
  await writeFile(temporary, JSON.stringify({ checksum: sha256(payload), payload }))
  await rename(temporary, path.join(output, name))
  const seconds = ((performance.now() - start) / 1000).toFixed(2)
  console.log(`Render ${previous === undefined ? 'generated' : 'reused'} ${part} ${route} in ${seconds}s`)
  return value
}
