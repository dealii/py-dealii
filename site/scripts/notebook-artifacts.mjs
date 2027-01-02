import { createHash } from 'node:crypto'
import { readFileSync, realpathSync, statSync } from 'node:fs'
import path from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import Ajv from 'ajv'
import manifestSchema from '../catalog/executed-manifest.schema.json' with { type: 'json' }

export const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex')
const validManifest = new Ajv({ strictTypes: false }).compile(manifestSchema)

function requireArtifact(condition, message) {
  if (!condition) throw new Error(message)
}

export function readArtifact(root, relative) {
  requireArtifact(typeof relative === 'string' && relative.split('/').every((part) =>
    /^[A-Za-z0-9_.-]+$/.test(part) && part !== '.' && part !== '..'), `unsafe file path ${relative}`)
  const filename = realpathSync(path.join(root, relative))
  requireArtifact(path.relative(root, filename) === relative && statSync(filename).isFile(),
    `expected a regular file at ${relative} without symlinks`)
  return readFileSync(filename)
}

export function notebookText(value) {
  if (typeof value === 'string') return value
  requireArtifact(Array.isArray(value) && value.every((line) => typeof line === 'string'),
    'expected notebook text')
  return value.join('')
}

function verifyCells(notebook, entry) {
  requireArtifact(notebook.nbformat === 4 && notebook.nbformat_minor >= 5
    && notebook.metadata?.kernelspec?.name === 'python3' && Array.isArray(notebook.cells),
  'expected an nbformat 4 notebook with cell IDs and a python3 kernel')
  const ids = new Set()
  for (const cell of notebook.cells) {
    requireArtifact(/^[A-Za-z0-9_-]{1,64}$/.test(cell.id ?? '') && !ids.has(cell.id),
      `invalid or duplicate cell ID ${cell.id}`)
    ids.add(cell.id)
    cell.source = notebookText(cell.source)
    requireArtifact(cell.cell_type === 'markdown' || cell.cell_type === 'code', `unsupported cell ${cell.id}`)
    requireArtifact(cell.cell_type !== 'code' || Array.isArray(cell.outputs)
      && Number.isInteger(cell.execution_count) && cell.execution_count > 0,
    `cell ${cell.id} was not executed`)
  }
  const first = notebook.cells[0]
  requireArtifact(first?.cell_type === 'markdown' && /^# +\S[^\n]*(?:\n|$)/.test(first.source),
    'expected a title in the first Markdown cell')
  if (entry.collection === 'guide' || entry.collection === 'native') return
  const linkLine = first.source.split('\n')[2] ?? ''
  const links = [...linkLine.matchAll(/\[[^\]]+\]\((?:<(https:\/\/[^>\s]+)>|(https:\/\/[^)<>\s]+))\)/g)]
  const pinnedTargets = [entry.upstream.documentation, entry.upstream.source,
    ...(entry.upstream.program ? [entry.upstream.program] : [])]
  requireArtifact(links.map(([markup]) => markup).join(' · ') === linkLine
    && isDeepStrictEqual(links.map(([, bracketed, plain]) => bracketed ?? plain), pinnedTargets),
    'first Markdown cell has incorrect original documentation or pinned source links')
}

function verifyChecks(execution, notebook) {
  requireArtifact(isDeepStrictEqual(execution.settings.checks,
    execution.checks.map(({ actual, ...declaration }) => declaration)),
  'recorded numerical checks do not match the execution settings')
  const cells = new Map(notebook.cells.map((cell) => [cell.id, cell]))
  for (const { cell, name, actual, expected, atol, rtol } of execution.checks) {
    const values = (cells.get(cell)?.outputs ?? [])
      .map((output) => output.data?.['application/json'])
      .filter((data) => Object.hasOwn(data ?? {}, name))
      .map((data) => data[name])
    requireArtifact(values.length === 1 && values[0] === actual
      && [actual, expected, atol, rtol].every(Number.isFinite)
      && atol >= 0 && rtol >= 0
      && Math.abs(actual - expected) <= Math.max(atol, rtol * Math.max(Math.abs(actual), Math.abs(expected))),
    `cell ${cell} has a missing or inconsistent numerical check for ${name}`)
  }
}

export const timeSeriesMime = 'application/vnd.dealii.time-series+json'

function verifyTimeSeries(entry, manifest, notebook, repository, load) {
  const profile = entry.run_profile.time_series
  const series = manifest.time_series
  const outputs = notebook.cells.flatMap((cell) => (cell.outputs ?? [])
    .filter((output) => Object.hasOwn(output.data ?? {}, timeSeriesMime))
    .map((output) => [cell.id, output.data[timeSeriesMime]]))
  if (!profile) {
    requireArtifact(!series && !outputs.length, 'unexpected time-series output')
    return
  }
  requireArtifact(series && series.pvd === `series/source/${profile.pvd}`, 'missing or stale time-series metadata')
  const digest = sha256(Buffer.concat(['scripts/notebook_series.py', 'scripts/notebook_webm.py']
    .map((filename) => readArtifact(repository, filename))))
  requireArtifact(manifest.execution.settings.time_series_renderer === digest, 'stale time-series renderer')
  requireArtifact(isDeepStrictEqual(manifest.execution.settings.time_series, {
    ...profile, view: profile.view ?? 'xy',
    markers: (profile.markers ?? []).map((point) => point.length === 2 ? [...point, 0] : point),
  }), 'stale time-series rendering settings')
  requireArtifact(series.times.every((time, index) => Number.isFinite(time)
    && (!index || time > series.times[index - 1])), 'time-series frames are out of physical order')
  const selected = [0, Math.floor(series.times.length / 2), series.times.length - 1]
  requireArtifact(isDeepStrictEqual(series.stills.map(({ index }) => index), selected),
    'time-series fallback must contain the first, middle and last state')
  requireArtifact(isDeepStrictEqual(outputs, [[series.cell, { frame_count: series.times.length }]])
    && (!profile.cell || series.cell === profile.cell), 'missing or mismatched notebook time-series output')
  const media = new Set([series.video, ...series.stills.map(({ path }) => path)])
  const sources = new Set()
  let mediaBytes = 0
  let sourceBytes = 0
  for (const file of series.files) {
    const isMedia = media.delete(file.path)
    requireArtifact(isMedia || /^series\/source\/[\w./-]+\.(pvd|pvtu|vtu)$/.test(file.path),
      `unexpected time-series asset ${file.path}`)
    const bytes = load(file, file.path)
    if (isMedia) {
      mediaBytes += bytes.length
      requireArtifact(mediaBytes <= 16 * 1024 ** 2, 'oversized time-series media')
    } else {
      sources.add(file.path)
      sourceBytes += bytes.length
      requireArtifact(sourceBytes <= 128 * 1024 ** 2, 'oversized time-series source bundle')
    }
  }
  requireArtifact(!media.size && sources.has(series.pvd), 'missing time-series downloadable assets')
}

export function readExecutedBundle(entry, repository, artifactRoot) {
  try {
    requireArtifact(artifactRoot, 'set PY_DEALII_NOTEBOOKS to the executed bundle root')
    const root = realpathSync(artifactRoot)
    const prefix = `${entry.collection}/${entry.slug}`
    const read = (filename) => readArtifact(root, `${prefix}/${filename}`)
    const manifestBytes = read('manifest.json')
    const manifest = JSON.parse(manifestBytes)
    const identity = { collection: entry.collection, id: entry.id, slug: entry.slug }
    requireArtifact(manifest.schema_version === 1 && manifest.stage === 'executed',
      'expected an executed manifest with schema version 1')
    if (!validManifest(manifest)) {
      const { instancePath, message } = validManifest.errors[0]
      throw new Error(`invalid executed manifest at ${instancePath || '/'}: ${message}`)
    }
    requireArtifact(isDeepStrictEqual(manifest.entry, identity), 'manifest entry does not match the catalog')
    requireArtifact(isDeepStrictEqual(manifest.run_profile, entry.run_profile), 'stale manifest run profile')

    const files = new Map([['manifest.json', manifestBytes]])
    function load(record, expected, repositoryPath) {
      requireArtifact(record?.path === expected && record.repository_path === repositoryPath,
        `unexpected manifest path for ${expected}`)
      requireArtifact(![...files.keys()].some((file) => file === expected
        || file.startsWith(expected + '/') || expected.startsWith(file + '/')),
      `conflicting bundle path ${expected}`)
      const bytes = read(expected)
      requireArtifact(sha256(bytes) === record.sha256, `stale or corrupt digest for ${expected}`)
      if (repositoryPath) {
        requireArtifact(bytes.equals(readArtifact(repository, repositoryPath)),
          `stale artifact for ${repositoryPath}`)
      }
      files.set(expected, bytes)
      return bytes
    }

    const sourcePath = path.posix.basename(entry.python)
    const notebookPath = sourcePath.replace(/\.py$/, '.ipynb')
    load(manifest.source, sourcePath, entry.python)
    const notebook = JSON.parse(load(manifest.notebook, notebookPath))
    const mpi = entry.run_profile.mpi
    if (mpi) {
      load(manifest.launcher, 'py_dealii_notebook_mpi.py', 'scripts/notebook_mpi.py')
      requireArtifact(manifest.execution.mpi?.ranks === mpi.ranks
        && isDeepStrictEqual(manifest.execution.settings.mpi, {
          ranks: mpi.ranks, capabilities: [...(mpi.capabilities ?? [])].sort(),
        }), 'invalid MPI execution provenance')
    } else {
      requireArtifact(!manifest.launcher && !manifest.execution.mpi && !manifest.execution.settings.mpi,
        'serial bundle unexpectedly contains MPI execution data')
    }
    requireArtifact(Array.isArray(manifest.inputs) && manifest.inputs.length === entry.inputs.length,
      'manifest inputs do not match the catalog')
    const inputs = new Map(manifest.inputs.map((input) => [input.path, input]))
    for (const { path: repositoryPath, target, attribution } of entry.inputs) {
      const input = inputs.get(target)
      requireArtifact(input?.attribution === attribution, `missing or mismatched input ${target}`)
      load(input, target, repositoryPath)
    }
    verifyCells(notebook, entry)
    verifyTimeSeries(entry, manifest, notebook, repository, load)
    verifyChecks(manifest.execution, notebook)
    return { manifest, notebook, files, sourcePath, notebookPath, prefix }
  } catch (error) {
    throw new Error(`${entry.id}: ${error.message}`, { cause: error })
  }
}
