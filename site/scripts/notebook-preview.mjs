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
    PY_DEALII_RENDER_CACHE: '',
    PY_DEALII_RENDER_SEED: '',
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
          assert.ok(links.includes('#rendered-notebook'))
          assert.equal(attrs(cells[1]).id, 'rendered-notebook')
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

test('incremental Pages matches a clean build and drops obsolete downloads', { timeout: 420_000 }, async (t) => {
  const build = path.join(site, '../build')
  mkdirSync(build, { recursive: true })
  const root = mkdtempSync(path.join(build, 'notebook-reuse-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const repository = path.join(root, 'source')
  const stage = path.join(site, '../scripts/notebook_reuse.py')
  const catalog = path.join(repository, 'site/catalog/catalog.json')
  const env = {
    ...process.env,
    PY_DEALII_CATALOG_ROOT: repository,
    PY_DEALII_SITE_URL: 'https://manual.test',
    ASTRO_TELEMETRY_DISABLED: '1',
  }
  execFileSync(python, [fixture, 'prepare', repository], { env, stdio: 'inherit' })
  const originalCatalog = JSON.parse(readFileSync(path.join(site, 'catalog/catalog.json')))
  const step = path.join(repository, 'examples/step1/step1.py')
  const gallery = path.join(repository, 'examples/gallery/MCMC-Laplace/driver.py')
  const originalStep = readFileSync(step, 'utf8')
  const originalGallery = readFileSync(gallery, 'utf8')
  const tutorialChapter = 'tutorials/step-1'
  const galleryChapter = 'code-gallery/mcmc-laplace'
  const tutorialBundle = 'tutorial/step-1'
  const galleryBundle = 'gallery/mcmc-laplace'
  const executions = (name) => path.join(root, name, 'executions')
  const rendered = (name) => path.join(root, name, 'rendered')
  const dist = (name) => path.join(root, name, 'site')
  const chapter = (name, route) => readFileSync(path.join(dist(name), route, 'index.html'), 'utf8')
  const article = (name, route) => {
    const nodes = [...elements(parse(chapter(name, route)))]
    return text(nodes.find((node) => Object.hasOwn(attrs(node), 'data-pagefind-body')))
  }
  const download = (name, route) => readFileSync(path.join(dist(name), 'downloads', route, 'bundle.zip'))
  const runStage = (name, seed) => {
    const args = [stage, '--repository', repository, '--output', executions(name), '--runtime-id', 'preview-fixture']
    if (seed) args.push('--seed', executions(seed))
    const log = execFileSync(python, args, { env, encoding: 'utf8' })
    process.stdout.write(log)
    return log
  }
  const buildSite = (name, { bundles = name, seed, prefix = '/py-dealii/' } = {}) => {
    const log = execFileSync(process.execPath, [astro, 'build', '--outDir', dist(name)], {
      cwd: site, encoding: 'utf8', env: { ...env, PY_DEALII_NOTEBOOKS: executions(bundles),
        PY_DEALII_RENDER_CACHE: rendered(name), PY_DEALII_RENDER_SEED: seed ? rendered(seed) : '',
        PY_DEALII_BASE: prefix },
    })
    process.stdout.write(log.split('\n').filter((line) => /Render |\[build\]|\[Pagefind\]/.test(line)).join('\n') + '\n')
    return log
  }
  const changeEntry = (id, change) => {
    const current = JSON.parse(readFileSync(catalog))
    const index = current.entries.findIndex((entry) => entry.id === id)
    current.entries[index] = change(current.entries[index])
    writeFileSync(catalog, JSON.stringify(current))
  }

  await t.test('cold start, no-op, and corruption recovery', () => {
    assert.match(runStage('cold'), /Execution summary: 0 reused, 2 executed/)
    const cold = buildSite('cold')
    assert.match(cold, /Render generated notebook tutorials\/step-1/)
    assert.match(cold, /Render generated notebook code-gallery\/mcmc-laplace/)
    assert.match(runStage('warm', 'cold'), /Execution summary: 2 reused, 0 executed/)
    const warm = buildSite('warm', { seed: 'cold' })
    assert.doesNotMatch(warm, /Render generated/)
    for (const [route, bundle] of [[tutorialChapter, tutorialBundle], [galleryChapter, galleryBundle]]) {
      assert.equal(article('warm', route), article('cold', route))
      assert.deepEqual(download('warm', bundle), download('cold', bundle))
    }
    writeFileSync(path.join(executions('warm'), tutorialBundle, 'step1.ipynb'), '{stale')
    assert.match(runStage('recovered', 'warm'), /Execution miss tutorial\/step-1: cached executed notebook digest changed/)
    const failureSeed = path.join(rendered('warm'), `${sha256(JSON.stringify(['notebook', tutorialChapter]))}.json`)
    writeFileSync(failureSeed, '{corrupt')
    const recovered = buildSite('recovered', { seed: 'warm' })
    assert.match(recovered, /Render generated notebook tutorials\/step-1/)
    assert.match(recovered, /Render reused notebook code-gallery\/mcmc-laplace/)
  })

  await t.test('prose and original links update the notebook and HTML without rerunning', () => {
    writeFileSync(step, originalStep.replace('The quadraturefixture', 'The updatedchapterfixture'))
    const pinnedCatalog = readFileSync(catalog)
    try {
      changeEntry('step-1', (entry) => ({ ...entry, upstream: {
        ...entry.upstream, documentation: `${entry.upstream.documentation}#Introduction`,
      } }))
      assert.match(runStage('original-link', 'cold'), /Execution summary: 2 reused, 0 executed/)
      const ipynb = path.join(executions('original-link'), tutorialBundle, 'step1.ipynb')
      assert.match(JSON.parse(readFileSync(ipynb)).cells[0].source, /step_1\.html#Introduction/)
    } finally {
      // The catalog validator requires the pinned documentation URL for the site build.
      writeFileSync(catalog, pinnedCatalog)
    }
    assert.match(runStage('prose', 'original-link'), /Execution summary: 2 reused, 0 executed/)
    const log = buildSite('prose', { seed: 'cold' })
    assert.match(log, /Render generated notebook tutorials\/step-1/)
    assert.match(log, /Render reused (?:notebook|markdown) code-gallery\/mcmc-laplace/)
    assert.match(article('prose', tutorialChapter), /updatedchapterfixture/)
    const archive = unzipSync(download('prose', tutorialBundle))
    const notebook = JSON.parse(Buffer.from(archive['step1.ipynb']))
    assert.match(notebook.cells[0].source, /updatedchapterfixture/)
    assert.match(JSON.stringify(notebook.cells[1].outputs), /2\.500/)
    assert.deepEqual(download('prose', galleryBundle), download('cold', galleryBundle))
  })

  await t.test('one executable edit and a shared input change refresh their consumers', () => {
    writeFileSync(step, readFileSync(step, 'utf8').replace('Measured <value>', 'Recomputed <value>'))
    const single = runStage('one', 'prose')
    assert.match(single, /Execution executed tutorial\/step-1/)
    assert.match(single, /Execution reused gallery\/mcmc-laplace/)
    assert.match(buildSite('one', { seed: 'prose' }), /Render reused notebook code-gallery\/mcmc-laplace/)
    assert.match(article('one', tutorialChapter), /Recomputed <value> = 2\.500/)
    const helper = path.join(repository, 'examples/data/helper.py')
    writeFileSync(helper, 'def integral(value):\n    return value / 1.0\n')
    const shared = runStage('shared', 'one')
    assert.match(shared, /Execution summary: 0 reused, 2 executed/)
    const log = buildSite('shared', { seed: 'one' })
    assert.match(log, /Render generated notebook tutorials\/step-1/)
    assert.match(log, /Render generated notebook code-gallery\/mcmc-laplace/)
    assert.match(runStage('reference'), /Execution summary: 0 reused, 2 executed/)
    buildSite('reference')
    for (const [route, bundle] of [[tutorialChapter, tutorialBundle], [galleryChapter, galleryBundle]]) {
      assert.equal(article('shared', route), article('reference', route))
      assert.deepEqual(download('shared', bundle), download('reference', bundle))
    }
  })

  await t.test('a failed chapter leaves no executable or publishable tree', () => {
    writeFileSync(gallery, originalGallery.replace('value = integral', 'raise RuntimeError("fixture failure")\nvalue = integral'))
    assert.throws(() => runStage('failed', 'shared'), (error) => /fixture failure/.test(error.stderr))
    assert.ok(!existsSync(executions('failed')))
    writeFileSync(gallery, originalGallery)
  })

  await t.test('deletion removes old routes, downloads and search, and a new prefix invalidates render keys', async () => {
    changeEntry('MCMC-Laplace', () => originalCatalog.entries.find(({ id }) => id === 'MCMC-Laplace'))
    rmSync(gallery)
    assert.match(runStage('deleted', 'shared'), /Execution summary: 1 reused, 0 executed/)
    const prefix = '/alternate/manual/'
    const log = buildSite('deleted', { seed: 'shared', prefix })
    assert.match(log, /Render generated notebook tutorials\/step-1/)
    assert.match(chapter('deleted', tutorialChapter), /href="\/alternate\/manual\/downloads\/tutorial\/step-1\/bundle\.zip"/)
    assert.ok(!existsSync(path.join(dist('deleted'), galleryChapter)))
    assert.ok(!existsSync(path.join(dist('deleted'), 'downloads', galleryBundle)))
    assert.ok(!chapter('deleted', 'code-gallery').includes(`${prefix}${galleryChapter}/`))
    const outDir = dist('deleted')
    const server = await preview({ root: site, outDir, base: prefix,
      server: { host: '127.0.0.1', port: 0 }, logLevel: 'error' })
    try {
      const origin = `http://${server.host}:${server.port}`
      const { createInstance } = await import(pathToFileURL(path.join(outDir, 'pagefind/pagefind.js')))
      const search = createInstance({ basePath: origin + prefix + 'pagefind/', baseUrl: prefix })
      const results = await search.search('updatedchapterfixture')
      const urls = await Promise.all(results.results.map(async (result) => (await result.data()).url))
      assert.ok(urls.includes(prefix + tutorialChapter + '/'), urls.join(', '))
      assert.ok(!urls.includes(prefix + galleryChapter + '/'), urls.join(', '))
    } finally {
      await server.stop()
    }
  })
})
