import assert from 'node:assert/strict'
import { execFile, execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { test } from 'node:test'
import { promisify } from 'node:util'
import { preview } from 'astro'
import { unzipSync } from 'fflate'
import { parse } from 'parse5'
import sharp from 'sharp'
import { readExecutedBundle, sha256 } from './notebook-artifacts.mjs'
import { renderNotebookChapter } from './notebook-chapters.mjs'

const site = fileURLToPath(new URL('../', import.meta.url))
const fixture = path.join(site, 'scripts/fixtures/notebook-preview/stage.py')
const python = process.env.PY_DEALII_PREVIEW_PYTHON ?? 'python3'
const astro = path.join(site, 'node_modules/astro/bin/astro.mjs')
const run = promisify(execFile)

function* elements(node) {
  if (node.tagName) yield node
  for (const child of node.childNodes ?? []) yield* elements(child)
}

function attrs(node) {
  return Object.fromEntries((node.attrs ?? []).map(({ name, value }) => [name, value]))
}

function text(node) {
  return node.nodeName === '#text' ? node.value : (node.childNodes ?? []).map(text).join('')
}

test('verified notebook publication and prefixed previews', { timeout: 420_000 }, async (t) => {
  const build = path.join(site, '../build')
  mkdirSync(build, { recursive: true })
  const root = mkdtempSync(path.join(build, 'notebook-preview-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const env = {
    ...process.env,
    IPYTHONDIR: path.join(root, 'ipython'),
    JUPYTER_CONFIG_DIR: path.join(root, 'jupyter-config'),
    JUPYTER_DATA_DIR: path.join(root, 'jupyter-data'),
    JUPYTER_RUNTIME_DIR: path.join(root, 'jupyter-runtime'),
    PY_DEALII_CATALOG_ROOT: root,
    PY_DEALII_NOTEBOOKS: path.join(root, 'executed'),
    PY_DEALII_SITE_URL: 'https://manual.test',
    ASTRO_TELEMETRY_DISABLED: '1',
  }
  execFileSync(python, [fixture, 'stage', root], { env, stdio: 'inherit' })
  const { entries } = JSON.parse(readFileSync(path.join(root, 'site/catalog/catalog.json')))
  const entry = entries.find(({ id }) => id === 'step-1')
  const bundleDir = path.join(env.PY_DEALII_NOTEBOOKS, 'tutorial/step-1')
  const readBundle = () => readExecutedBundle(entry, root, env.PY_DEALII_NOTEBOOKS)
  const render = (bundle) => renderNotebookChapter(entry, bundle, root, 'tutorials/step-1')
  const modify = (file, replacement, check) => {
    const filename = path.join(bundleDir, file)
    const original = readFileSync(filename)
    try {
      writeFileSync(filename, replacement)
      check()
    } finally {
      writeFileSync(filename, original)
    }
  }

  await t.test('rejects converted, corrupt, stale and mixed-entry artifacts', () => {
    const { manifest, sourcePath } = readBundle()
    const modifyManifest = (overrides, error) =>
      modify('manifest.json', JSON.stringify({ ...manifest, ...overrides }),
        () => assert.throws(readBundle, error))
    modifyManifest({ stage: 'converted' }, /expected an executed manifest/)
    modifyManifest({ entry: { ...manifest.entry, id: 'step-2' } }, /manifest entry/)
    modifyManifest({ run_profile: { command: 'python wrong.py' } }, /stale manifest run profile/)
    modifyManifest({ source: { ...manifest.source, path: '../step1.py' } }, /unexpected manifest path/)
    modify('data/value.txt', '3\n', () => assert.throws(readBundle, /stale or corrupt digest/))
    const edited = Buffer.from('# Edited after execution\n')
    modify('manifest.json', JSON.stringify({ ...manifest, source: { ...manifest.source, sha256: sha256(edited) } }),
      () => modify(sourcePath, edited, () => assert.throws(readBundle, /stale artifact for examples/)))
    const notebookBytes = readFileSync(path.join(bundleDir, manifest.notebook.path))
    const wrongIdentity = Buffer.from(notebookBytes.toString().replace('step_1.html', 'step_2.html'))
    modify('manifest.json',
      JSON.stringify({ ...manifest, notebook: { ...manifest.notebook, sha256: sha256(wrongIdentity) } }),
      () => modify(manifest.notebook.path, wrongIdentity, () => assert.throws(readBundle, /incorrect original/)))
    modifyManifest({ execution: { ...manifest.execution,
      checks: [{ ...manifest.execution.checks[0], actual: 2.6 }] } }, /inconsistent numerical check/)
    modifyManifest({ execution: { ...manifest.execution, checks: [] } }, /do not match the execution settings/)
  })

  await t.test('fails on missing outputs, broken files and incompatible image bytes', async () => {
    const stripped = readBundle()
    stripped.notebook.cells.find(({ id }) => id === 'measure').outputs = []
    await assert.rejects(render(stripped), /missing text output in cell measure/)
    const stale = readBundle()
    stale.manifest.outputs.reverse()
    await assert.rejects(render(stale), /manifest output cells/)
    const broken = readBundle()
    const image = broken.notebook.cells.find(({ id }) => id === 'geometry').outputs[0]
    image.data['text/html'] = image.data['text/html'].replace('reference.svg', 'missing.svg')
    await assert.rejects(render(broken), /cell geometry: missing or unsupported image/)
    const invalid = readBundle()
    invalid.notebook.cells.find(({ id }) => id === 'measure').outputs
      .find(({ data }) => data?.['image/png']).data['image/png'] = 'bad bytes'
    await assert.rejects(render(invalid), /cell measure:.*image/i)
  })

  for (const [prefix, directory] of [['/py-dealii/', 'project'], ['/alternate/manual/', 'alternate']]) {
    await t.test(`serves verified chapters, assets, search and downloads at ${prefix}`, async () => {
      const outDir = path.join(root, directory)
      execFileSync(process.execPath, [astro, 'build', '--outDir', outDir], {
        cwd: site, env: { ...env, PY_DEALII_BASE: prefix }, stdio: 'inherit',
      })
      const server = await preview({
        root: site, outDir, base: prefix, server: { host: '127.0.0.1', port: 0 }, logLevel: 'error',
      })
      try {
        const origin = `http://${server.host}:${server.port}`
        const get = async (url) => {
          assert.ok(url.startsWith(prefix), url)
          const response = await fetch(origin + url, { redirect: 'error', signal: AbortSignal.timeout(10_000) })
          assert.equal(response.status, 200, url)
          return response
        }
        for (const [id, route] of [['step-1', 'tutorials/step-1/'], ['MCMC-Laplace', 'code-gallery/mcmc-laplace/']]) {
          const port = entries.find((candidate) => candidate.id === id)
          const prefixPath = `${port.collection}/${port.slug}/`
          const download = `${prefix}downloads/${prefixPath}`
          const response = await get(prefix + route)
          const page = [...elements(parse(await response.text()))]
          const cells = page.filter((node) => attrs(node)['data-notebook-cell'])
          assert.deepEqual(cells.map((node) => attrs(node)['data-notebook-cell']),
            ['intro', 'measure', 'interpretation', 'geometry'])
          const [intro, measure, interpretation, geometry] = cells.map((node) => [...elements(node)])
          const links = intro.filter(({ tagName }) => tagName === 'a').map((node) => attrs(node).href)
          assert.deepEqual(links.slice(0, 4), [
            port.upstream.documentation, port.upstream.source, download + 'data/value.txt', '#interpretation',
          ])
          assert.ok(interpretation.some((node) => attrs(node).id === 'interpretation'))
          assert.ok(links.includes(download + 'bundle.zip'))
          assert.match(text(intro[0]), /Recorded profile:\s*short/)
          assert.ok(intro.some((node) => node.tagName === 'code' && text(node) === port.run_profile.command))
          assert.ok(measure.some((node) => attrs(node)['data-language'] === 'python'))
          assert.ok(measure.some((node) => attrs(node).class?.includes('katex-display')))
          assert.ok(measure.some((node) => node.tagName === 'strong' && text(node) === 'unit interval'))
          assert.ok(measure.some((node) => node.tagName === 'pre' && text(node).includes('Measured <value> = 2.500')))
          assert.ok(measure.some((node) => node.tagName === 'td' && text(node) === '2.500'))
          assert.ok(measure.some((node) => node.tagName === 'caption' && text(node) === 'Integral in m²'))
          assert.ok(measure.some((node) => node.tagName === 'figcaption' && text(node) === 'Measured integral (m²) <static>'))
          assert.ok(geometry.some((node) => node.tagName === 'figcaption'
            && text(node) === 'Reference area from the external renderer'))
          assert.ok(!page.some((node) => Object.keys(attrs(node)).some((attribute) => /^on/i.test(attribute))
            || /^javascript:/i.test(attrs(node).href ?? '')
            || (node.tagName === 'script' && /markdownPayload|tablePayload|svgPayload/.test(text(node)))))
          for (const [nodes, alt, size, offset, color] of [
            [measure, 'Blue bar for an integral of 2.5', [20, 12], [4, 5], [45, 93, 159]],
            [geometry, 'Reference area', [12, 8], [3, 3], [48, 116, 72]],
          ]) {
            const figure = nodes.find((node) => node.tagName === 'img' && attrs(node).alt === alt)
            assert.ok(figure, alt)
            const file = await get(attrs(figure).src)
            assert.match(file.headers.get('content-type'), /^image\/png/)
            const { data, info } = await sharp(Buffer.from(await file.arrayBuffer())).raw()
              .toBuffer({ resolveWithObject: true })
            assert.deepEqual([info.width, info.height], size)
            const pixel = (offset[1] * info.width + offset[0]) * info.channels
            assert.deepEqual([...data.subarray(pixel, pixel + 3)], color)
          }

          const contents = unzipSync(new Uint8Array(await (await get(download + 'bundle.zip')).arrayBuffer()))
          const sourceName = path.basename(port.python)
          const notebookName = sourceName.replace(/\.py$/, '.ipynb')
          for (const filename of [sourceName, notebookName, 'manifest.json', 'data/value.txt', 'helper.py', 'assets/raw.svg']) {
            const expected = readFileSync(path.join(env.PY_DEALII_NOTEBOOKS, prefixPath, filename))
            assert.deepEqual(Buffer.from(contents[filename]), expected)
            if (filename !== 'assets/raw.svg') {
              assert.deepEqual(Buffer.from(await (await get(download + filename)).arrayBuffer()), expected)
            }
          }
          assert.ok(!existsSync(path.join(outDir, 'downloads', prefixPath, 'assets/raw.svg')))
          if (directory === 'project') {
            const clean = path.join(root, `offline-${id}`)
            for (const [filename, bytes] of Object.entries(contents)) {
              const target = path.join(clean, filename)
              mkdirSync(path.dirname(target), { recursive: true })
              writeFileSync(target, bytes)
            }
            const { stdout } = await run(python, [sourceName], { cwd: clean, env })
            assert.equal(stdout, 'Measured <value> = 2.500\n')
            await run(python, [fixture, 'check', clean], { cwd: clean, env })
          }
        }
        const { createInstance } = await import(pathToFileURL(path.join(outDir, 'pagefind/pagefind.js')))
        const search = createInstance({ basePath: origin + prefix + 'pagefind/', baseUrl: prefix })
        const query = await search.search('quadraturefixture')
        const urls = await Promise.all(query.results.map(async (result) => (await result.data()).url))
        assert.ok(urls.includes(prefix + 'tutorials/step-1/'), urls.join(', '))
        assert.ok(urls.includes(prefix + 'code-gallery/mcmc-laplace/'), urls.join(', '))
      } finally {
        await server.stop()
      }
    })
  }
})
