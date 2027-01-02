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
import { chromium } from 'playwright-core'
import sharp from 'sharp'
import { readExecutedBundle, sha256 } from './notebook-artifacts.mjs'
import { readCatalog } from '../catalog/validate.mjs'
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
          const map = page.find((node) => node.tagName === 'tutorial-map')
          assert.equal(attrs(map)['data-current'], id)
          const mapNodes = [...elements(map)]
          const row = (key) => mapNodes.find((node) => attrs(node)['data-entry'] === key)
          const rowLink = (key) => [...elements(row(key))].find(({ tagName }) => tagName === 'a')
          const summary = mapNodes.find((node) => attrs(node)['data-summary'] === id)
          const summaryLinks = [...elements(summary)].filter(({ tagName }) => tagName === 'a')
          assert.ok(!Object.hasOwn(attrs(summary), 'hidden'))
          assert.equal(attrs(rowLink(id))['aria-current'], 'page')
          assert.equal(attrs(rowLink(id)).href, prefix + route)
          assert.equal(mapNodes.filter((node) => attrs(node)['data-entry']).length,
            id === 'step-1' ? 91 : 32)
          if (id === 'step-1') {
            const upstreamOnly = entries.find(({ id }) => id === 'step-4')
            assert.equal(attrs(rowLink('step-4')).href, upstreamOnly.upstream.documentation)
            assert.match(text(row('step-4')), /Upstream/)
          }
          assert.ok(summaryLinks.some((node) => attrs(node).href === port.upstream.documentation))
          assert.ok(summaryLinks.some((node) => attrs(node).href ===
            (port.upstream.program ?? port.upstream.source)))
          if (id === 'MCMC-Laplace') {
            assert.ok(summaryLinks.some((node) => attrs(node).href === `${prefix}tutorials/#reading-step-4`))
          }
          assert.equal(page.filter((node) => node.tagName === 'h1').length, 1)
          const cells = page.filter((node) => attrs(node)['data-notebook-cell'])
          assert.deepEqual(cells.map((node) => attrs(node)['data-notebook-cell']),
            ['intro', 'measure', 'interpretation', 'geometry'])
          const [intro, measure, interpretation, geometry] = cells.map((node) => [...elements(node)])
          const links = intro.filter(({ tagName }) => tagName === 'a').map((node) => attrs(node).href)
          const introLinks = [
            port.upstream.documentation, port.upstream.source,
            ...(port.upstream.program ? [port.upstream.program] : []),
            download + 'data/value.txt', '#interpretation',
          ]
          assert.deepEqual(links.slice(0, introLinks.length), introLinks)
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
          if (id === 'MCMC-Laplace') {
            const section = geometry.find((node) => attrs(node).class === 'notebook-time-series')
            const animation = [...elements(section)].find((node) => node.tagName === 'video')
            assert.ok(Object.hasOwn(attrs(animation), 'controls'))
            assert.ok(!Object.hasOwn(attrs(animation), 'autoplay'))
            const movie = [...elements(animation)].find((node) => node.tagName === 'source')
            const url = `${download}series/media/animation.webm`
            assert.equal(attrs(movie).src, url)
            assert.deepEqual(Buffer.from(await (await get(url)).arrayBuffer()),
              Buffer.from(contents['series/media/animation.webm']))
            const fallback = [...elements(section)].filter((node) => node.tagName === 'img')
            assert.deepEqual(fallback.map((node) => attrs(node).alt),
              [0, 0.2, 1.3].map((time) => `Moving fixture, Physical time ${time} s`))
            for (const [index, frame] of fallback.entries()) {
              const name = `series/media/state-00${index}.png`
              assert.equal(attrs(frame).src, `${download}${name}`)
              assert.deepEqual(Buffer.from(await (await get(attrs(frame).src)).arrayBuffer()),
                Buffer.from(contents[name]))
            }
            const pvd = 'series/source/fixture.pvd'
            assert.equal([...elements(section)].find((node) => attrs(node).href === download + pvd).tagName, 'a')
            assert.match(Buffer.from(contents[pvd]).toString(), /file="frame-2.vtu"/)
            assert.ok(contents['series/source/frame-2.vtu'])
            if (directory === 'project') {
              const executablePath = process.env.PY_DEALII_CHROMIUM
                ?? ['/usr/bin/google-chrome', '/usr/bin/chromium'].find(existsSync)
              if (executablePath || process.env.GITHUB_ACTIONS) {
                assert.ok(executablePath, 'Chromium executable for time-series playback')
                const browser = await chromium.launch({ executablePath, headless: true })
                try {
                  const tab = await browser.newPage()
                  await tab.goto(origin + prefix + route)
                  const checkVideo = async () => {
                    const selector = 'video[controls]'
                    await tab.waitForFunction((selector) => {
                      const video = document.querySelector(selector)
                      return video && (video.readyState >= 1 || video.error)
                    }, selector, { timeout: 10_000 })
                    const player = tab.locator(selector)
                    assert.deepEqual(await player.evaluate((video) => [video.duration, video.videoWidth, video.error]),
                      [3, 640, null])
                    await player.evaluate((video) => { video.currentTime = 1.5 })
                    await tab.waitForFunction((selector) => {
                      const video = document.querySelector(selector)
                      return video && !video.seeking && video.currentTime === 1.5
                    }, selector, { timeout: 10_000 })
                  }
                  await checkVideo()
                  const notebook = JSON.parse(Buffer.from(contents[notebookName]).toString())
                  const output = notebook.cells.find(({ id }) => id === 'geometry').outputs
                    .find(({ data }) => Object.hasOwn(data ?? {}, 'application/vnd.dealii.time-series+json'))
                  await tab.setContent(output.data['text/html'])
                  await checkVideo()
                  assert.equal(await tab.locator('img').count(), 3)
                } finally {
                  await browser.close()
                }
              }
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
        const guideRoute = `${prefix}guides/measure-integral/`
        const guidePage = [...elements(parse(await (await get(guideRoute)).text()))]
        const guideCells = guidePage.filter((node) => attrs(node)['data-notebook-cell'])
        assert.deepEqual(guideCells.map((node) => attrs(node)['data-notebook-cell']),
          ['intro', 'measure', 'interpretation', 'geometry'])
        const result = [...elements(guideCells[1])]
        assert.ok(result.some((node) => node.tagName === 'td' && text(node) === '2.500'))
        const guideImage = result.find((node) => node.tagName === 'img' && /Blue bar/.test(attrs(node).alt))
        assert.ok(guideImage)
        assert.match((await get(attrs(guideImage).src)).headers.get('content-type'), /^image\/png/)
        const worked = `${prefix}tutorials/step-1/#notebook-measure`
        assert.ok(guidePage.some((node) => attrs(node).href === worked))
        assert.ok(guidePage.some((node) => node.tagName === 'h2' && attrs(node).id === 'see-it-in-a-tutorial'))
        const tutorialPage = [...elements(parse(await (await get(`${prefix}tutorials/step-1/`)).text()))]
        assert.ok(tutorialPage.some((node) => attrs(node).id === 'notebook-measure'))
        const guideDownloads = `${prefix}downloads/guide/measure-integral/`
        const guideZip = unzipSync(new Uint8Array(await (await get(guideDownloads + 'bundle.zip')).arrayBuffer()))
        const guideNotebook = JSON.parse(new TextDecoder().decode(guideZip['measure.ipynb']))
        assert.match(guideNotebook.cells[0].source,
          /https:\/\/dealii.github.io\/py-dealii\/tutorials\/step-1\/#notebook-measure/)
        for (const name of ['measure.py', 'measure.ipynb', 'manifest.json', 'data/value.txt', 'helper.py', 'assets/reference.svg']) {
          const bytes = readFileSync(path.join(env.PY_DEALII_NOTEBOOKS, 'guide/measure-integral', name))
          assert.deepEqual(Buffer.from(guideZip[name]), bytes)
          if (!name.endsWith('.svg')) {
            assert.deepEqual(Buffer.from(await (await get(guideDownloads + name)).arrayBuffer()), bytes)
          }
        }
        const legacy = [...elements(parse(await (await get(`${prefix}tutorials/poisson/`)).text()))]
        const legacyDownload = `${prefix}downloads/tutorials/poisson/Poisson.ipynb`
        assert.ok(legacy.some((node) => attrs(node).href === legacyDownload))
        assert.deepEqual(Buffer.from(await (await get(legacyDownload)).arrayBuffer()),
          readFileSync(path.join(site, '../notebooks/Poisson.ipynb')))
        if (directory === 'project') {
          const clean = path.join(root, 'offline-guide')
          for (const [filename, bytes] of Object.entries(guideZip)) {
            const target = path.join(clean, filename)
            mkdirSync(path.dirname(target), { recursive: true })
            writeFileSync(target, bytes)
          }
          assert.equal((await run(python, ['measure.py'], { cwd: clean, env })).stdout, 'Measured <value> = 2.500\n')
          await run(python, [fixture, 'check', clean], { cwd: clean, env })
        }
        const { createInstance } = await import(pathToFileURL(path.join(outDir, 'pagefind/pagefind.js')))
        const search = createInstance({ basePath: origin + prefix + 'pagefind/', baseUrl: prefix })
        const query = await search.search('quadraturefixture')
        const urls = await Promise.all(query.results.map(async (result) => (await result.data()).url))
        assert.ok(urls.includes(prefix + 'tutorials/step-1/'), urls.join(', '))
        assert.ok(urls.includes(prefix + 'code-gallery/mcmc-laplace/'), urls.join(', '))
        assert.ok(urls.includes(guideRoute), urls.join(', '))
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
  const originalCatalog = readCatalog()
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

test('one committed percent script produces a checked chapter, downloads and the Jupyter index', {
  timeout: 180_000,
}, async (t) => {
  const project = path.resolve(site, '..')
  const build = path.join(project, 'build')
  mkdirSync(build, { recursive: true })
  const root = mkdtempSync(path.join(build, 'one-script-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const repository = path.join(root, 'repository')
  mkdirSync(repository)
  const env = {
    ...process.env,
    PY_DEALII_CATALOG_ROOT: repository,
    PY_DEALII_SITE_URL: 'https://manual.test',
    PY_DEALII_BASE: '/py-dealii/',
    PY_DEALII_RENDER_CACHE: '',
    PY_DEALII_RENDER_SEED: '',
    ASTRO_TELEMETRY_DISABLED: '1',
  }
  const py = (args, options = {}) => execFileSync(python, args, {
    cwd: repository, env, encoding: 'utf8', ...options,
  })
  const git = (...args) => execFileSync('git', args, { cwd: repository, encoding: 'utf8' }).trim()
  const put = (file, contents) => {
    const target = path.join(repository, file)
    mkdirSync(path.dirname(target), { recursive: true })
    writeFileSync(target, contents)
  }
  const commit = (message) => {
    git('add', '-A')
    git('commit', '--quiet', '-m', message)
    return git('rev-parse', 'HEAD')
  }

  git('init', '--quiet')
  git('config', 'user.name', 'Tutorial preview')
  git('config', 'user.email', 'tutorial-preview@example.invalid')
  for (const file of ['site/catalog/catalog.json', 'site/catalog/upstream.json',
    'site/catalog/guides.schema.json', 'notebooks/Start.ipynb']) {
    put(file, readFileSync(path.join(project, file)))
  }
  const guideFile = 'site/scripts/tutorial-guides.json'
  const guideRegistry = JSON.parse(readFileSync(path.join(project, guideFile)))
  guideRegistry.entries = guideRegistry.entries.filter(({ status }) => status === 'static')
    .map((guide) => ({ ...guide, related: [] }))
  put(guideFile, JSON.stringify(guideRegistry))
  put('examples/step2/step2.py', '# %% [markdown]\n# # Existing sibling\n# %%\nprint(7)\n')
  const base = commit('Publish an existing sibling')
  const script = 'examples/step104/step104.py'
  const source = readFileSync(path.join(project, 'tests/documentation/fixtures/teaching_curve.py'), 'utf8')
  const executions = path.join(root, 'executions')
  const cold = path.join(root, 'baseline')
  const stage = path.join(project, 'scripts/notebook_reuse.py')
  const produce = (output, seed) => py([stage, '--repository', repository, '--output', output,
    '--runtime-id', 'one-file-test', ...(seed ? ['--seed', seed] : [])])
  assert.match(produce(cold), /Execution summary: 0 reused, 1 executed/)

  put(script, source)
  const head = commit('Add the canonical script only')
  assert.equal(git('diff', '--name-status', base, head), 'A\t' + script)
  const entry = readCatalog(repository).entries.find(({ id }) => id === 'step-104')
  assert.equal(entry.title, 'Plot a quadratic')
  assert.deepEqual(entry.prerequisites, ['step-22', 'step-64'])
  assert.match(entry.description, /Portable matrix-free Stokes solver/)
  assert.match(entry.upstream.program, /examples\/step-104\/step-104\.cc$/)
  assert.equal(entry.page, null)

  const paths = Buffer.from(script + '\0')
  const plan = py([path.join(project, '.github/pr_checks.py'), '--revisions', base, head],
    { input: paths, stdio: ['pipe', 'pipe', 'pipe'] })
  for (const suite of ['notebook_generation', 'notebook', 'docs']) assert.match(plan, new RegExp(suite + '=true'))
  assert.match(plan, /compiler=false/)
  py(['-c', [
    'import sys',
    'sys.path.insert(0, sys.argv[1])',
    'from pages_publication import publication, trusted_event',
    'base, head = sys.argv[2:]',
    'assert publication(head, head, base, manual=False)[0]',
    'assert not publication(head, head, head, manual=False)[0]',
    'assert trusted_event("dealii/py-dealii", "refs/heads/main", "push")',
    'assert not trusted_event("dealii/py-dealii", "refs/pull/42/merge", "pull_request")',
    'assert not trusted_event("fork/py-dealii", "refs/heads/main", "push")',
  ].join('\n'), path.join(project, '.github'), base, head])

  assert.match(produce(executions, cold), /Execution summary: 1 reused, 1 executed/)
  const dist = path.join(root, 'dist')
  execFileSync(process.execPath, [astro, 'build', '--outDir', dist], {
    cwd: site, env: { ...env, PY_DEALII_NOTEBOOKS: executions }, stdio: 'pipe',
  })
  const prefix = 'tutorial/step-104'
  const chapter = 'tutorials/step-104/'
  const findLink = (html, title, href) => [...elements(parse(html))].some((node) =>
    node.tagName === 'a' && text(node).trim() === title && attrs(node).href === href)
  const home = readFileSync(path.join(dist, 'index.html'), 'utf8')
  assert.ok(findLink(home, 'Native tutorials', '/py-dealii/native-tutorials/'))
  assert.ok(findLink(home, 'Porting of deal.II tutorials', '/py-dealii/tutorials/'))
  const emptyNative = readFileSync(path.join(dist, 'native-tutorials/index.html'), 'utf8')
  assert.match(emptyNative, /No native tutorials have been published yet/)
  const landing = readFileSync(path.join(dist, 'tutorials/index.html'), 'utf8')
  assert.ok(landing.includes('/py-dealii/' + chapter))
  assert.ok(landing.includes('id="reading-step-104"'))
  assert.ok(landing.includes('id="reading-step-64"'))
  const article = readFileSync(path.join(dist, chapter, 'index.html'), 'utf8')
  const curve = [...elements(parse(article))].find((node) =>
    node.tagName === 'img' && attrs(node).alt === 'Figure from cell curve')
  assert.ok(curve, 'ordinary Matplotlib display appears inline with alt text')
  assert.ok(article.includes(entry.upstream.documentation))
  assert.ok(article.includes(entry.upstream.program))
  const map = [...elements(parse(article))].find(({ tagName }) => tagName === 'tutorial-map')
  assert.equal(attrs(map)['data-current'], entry.id)
  const mapNodes = [...elements(map)]
  const summary = mapNodes.find((node) => attrs(node)['data-summary'] === entry.id)
  assert.ok(text(summary).includes(entry.description))
  const step22 = readCatalog(repository).entries.find(({ id }) => id === 'step-22')
  const fallback = mapNodes.find((node) => attrs(node)['data-entry'] === step22.id)
  assert.match(text(fallback), /Upstream/)
  for (const section of [summary, fallback]) {
    assert.ok([...elements(section)].some((node) => node.tagName === 'a' &&
      attrs(node).href === step22.upstream.documentation))
  }
  const downloads = path.join(dist, 'downloads', prefix)
  const zip = unzipSync(readFileSync(path.join(downloads, 'bundle.zip')))
  for (const file of ['step104.py', 'step104.ipynb', 'manifest.json']) {
    assert.deepEqual(Buffer.from(zip[file]), readFileSync(path.join(downloads, file)))
  }
  assert.equal(Buffer.from(zip['step104.py']).toString(), source)
  const notebook = JSON.parse(Buffer.from(zip['step104.ipynb']))
  assert.match(notebook.cells[0].source, /Original C\+\+ tutorial/)
  assert.equal(notebook.cells[1].execution_count, 1)
  assert.ok(notebook.cells[1].source.includes('plt.show()'))
  assert.equal(notebook.cells.length, 2)
  const output = notebook.cells[1].outputs.find((output) => output.data?.['image/png'])
  assert.ok(output, 'the same figure is in the downloaded notebook')
  const siteFigure = readFileSync(path.join(dist, attrs(curve).src.replace(/^\/py-dealii\//, '')))
  const pixels = (bytes) => sharp(bytes).ensureAlpha().raw().toBuffer({ resolveWithObject: true })
  assert.deepEqual(await pixels(siteFigure), await pixels(Buffer.from(output.data['image/png'], 'base64')))
  assert.deepEqual(JSON.parse(Buffer.from(zip['manifest.json'])).execution.checks, [])

  const image = path.join(root, 'image')
  assert.match(py(['-c', [
    'import sys',
    'from pathlib import Path',
    'sys.path[:0] = [sys.argv[1], sys.argv[1] + "/docker"]',
    'from notebook_downloads import stage_downloads, verify_downloads',
    'root, image, seed = map(Path, sys.argv[2:])',
    'stage_downloads(root, image, seed, runtime_id="one-file-test")',
    'assert len(verify_downloads(root, image)) == 2',
  ].join('\n'), project, repository, image, executions]), /Execution summary: 2 reused, 0 executed/)
  assert.match(readFileSync(path.join(image, 'Start.ipynb'), 'utf8'), /downloads\/tutorial\/step-104\/step104.ipynb/)
  assert.deepEqual(readFileSync(path.join(image, 'downloads', prefix, 'step104.ipynb')),
    Buffer.from(zip['step104.ipynb']))

  const test = 'tests/documentation/test_curve.py'
  put(test, 'def test_curve():\n    assert True\n')
  const testOnly = commit('Add an external verification test')
  const selection = py([path.join(project, '.github/pr_checks.py'), '--revisions', head, testOnly], {
    input: Buffer.from(test + '\0'), stdio: ['pipe', 'pipe', 'pipe'],
  })
  assert.match(selection, /runtime=true/)
  assert.match(selection, /docs=false/)
  py(['-c', [
    'import sys',
    'sys.path.insert(0, sys.argv[1])',
    'from pages_publication import publication',
    'before, after = sys.argv[2:]',
    'assert not publication(after, after, before, manual=False)[0]',
  ].join('\n'), path.join(project, '.github'), head, testOnly])

  rmSync(path.join(repository, script))
  const deleted = commit('Remove the canonical script only')
  const removal = py([path.join(project, '.github/pr_checks.py'), '--revisions', testOnly, deleted],
    { input: paths, stdio: ['pipe', 'pipe', 'pipe'] })
  assert.match(removal, /notebook=true/)
  const clean = path.join(root, 'removed')
  assert.match(produce(clean, executions), /Execution summary: 1 reused, 0 executed/)
  assert.ok(!existsSync(path.join(clean, prefix)))
  const synthetic = [
    { file: 'examples/native/lesson/teach.py', route: 'native-tutorials/lesson', bundle: 'native/lesson',
      name: 'teach' },
    { file: 'examples/guides/lesson/answer.py', route: 'guides/lesson', bundle: 'guide/lesson',
      name: 'answer' },
  ]
  for (const { file } of synthetic) put(file, source)
  const localHead = commit('Add two independent one-file lessons')
  assert.deepEqual(git('diff', '--name-only', deleted, localHead).split('\n').sort(),
    synthetic.map(({ file }) => file).sort())
  for (const { file } of synthetic) {
    const selection = py([path.join(project, '.github/pr_checks.py'), '--revisions', deleted, localHead],
      { input: Buffer.from(file + '\0'), stdio: ['pipe', 'pipe', 'pipe'] })
    for (const suite of ['notebook_generation', 'notebook', 'docs']) {
      assert.match(selection, new RegExp(suite + '=true'))
    }
  }

  const localRuns = path.join(root, 'local-executions')
  assert.match(produce(localRuns, clean), /Execution summary: 1 reused, 2 executed/)
  const localDist = path.join(root, 'local-dist')
  for (const [prefix, directory] of [['/py-dealii/', localDist],
    ['/alternate/manual/', path.join(root, 'local-alternate')]]) {
    execFileSync(process.execPath, [astro, 'build', '--outDir', directory], {
      cwd: site, env: { ...env, PY_DEALII_BASE: prefix, PY_DEALII_NOTEBOOKS: localRuns,
        PY_DEALII_CATALOG_ROOT: repository, ASTRO_TELEMETRY_DISABLED: '1' },
    })
    const home = readFileSync(path.join(directory, 'index.html'), 'utf8')
    for (const [label, route] of [['Native tutorials', 'native-tutorials/lesson/'],
      ['Porting of deal.II tutorials', 'tutorials/'], ['Guides', 'guides/'], ['Code Gallery', 'code-gallery/']]) {
      assert.ok(findLink(home, label, prefix + route), `${prefix} home link for ${label}`)
    }
    const browserBinary = process.env.PY_DEALII_CHROMIUM
      ?? ['/usr/bin/google-chrome', '/usr/bin/chromium'].find(existsSync)
    await t.test(`collection navigation at ${prefix}`, {
      skip: !browserBinary && !process.env.GITHUB_ACTIONS && 'Set PY_DEALII_CHROMIUM to a Chromium executable',
    }, async () => {
      assert.ok(browserBinary, 'Chromium executable for the navigation regression')
      const server = await preview({
        root: site, outDir: directory, base: prefix, server: { host: '127.0.0.1', port: 0 }, logLevel: 'error',
      })
      const origin = `http://${server.host}:${server.port}${prefix}`
      let browser
      try {
        browser = await chromium.launch({ executablePath: browserBinary, headless: true })
        for (const [width, theme] of [[1440, 'light'], [390, 'dark']]) {
          const page = await browser.newPage({ viewport: { width, height: 900 }, colorScheme: theme })
          try {
            await page.goto(origin)
            const hero = page.locator('.hero')
            const native = hero.getByRole('link', { name: 'Native tutorials', exact: true })
            assert.equal(await native.getAttribute('href'), prefix + 'native-tutorials/lesson/')
            await native.press('Enter')
            await page.waitForURL(origin + 'native-tutorials/lesson/')
            await page.getByRole('heading', { name: 'Plot a quadratic', level: 1 }).waitFor()
            assert.equal(await page.locator('html').getAttribute('data-theme'), theme)
            assert.ok(await page.locator(`main a[href="${prefix}downloads/native/lesson/teach.ipynb"]`).count())
            await page.reload()
            await page.getByRole('heading', { name: 'Plot a quadratic', level: 1 }).waitFor()
            await page.goBack()
            await page.waitForURL(origin)
            await hero.getByRole('link', { name: 'Porting of deal.II tutorials', exact: true }).press('Enter')
            await page.waitForURL(origin + 'tutorials/')
            await page.getByRole('heading', { name: 'Porting of deal.II tutorials', level: 1 }).waitFor()
            assert.ok(await page.locator('tutorial-map').count())
            const sidebar = page.locator('#starlight__sidebar')
            assert.equal(await sidebar.count(), 1)
            assert.equal(await sidebar.locator('a[href*="/tutorials/step-"]').count(), 0)
            assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true)
            await page.goBack()
            await page.goForward()
            await page.waitForURL(origin + 'tutorials/')
            for (const [name, route] of [['Guides', 'guides/'], ['Code Gallery', 'code-gallery/']]) {
              await page.goto(origin)
              await page.locator('main').getByRole('link', { name, exact: true }).click()
              await page.waitForURL(origin + route)
              await page.getByRole('heading', { name, level: 1 }).waitFor()
            }
          } finally {
            await page.close()
          }
        }
      } finally {
        await browser?.close()
        await server.stop()
      }
    })
    const native = readFileSync(path.join(directory, 'native-tutorials/lesson/index.html'), 'utf8')
    assert.ok(findLink(native, 'All native tutorials', prefix + 'native-tutorials/'))
    assert.ok(findLink(native, 'Porting of deal.II tutorials', prefix + 'tutorials/'))
    assert.doesNotMatch(native, /<tutorial-map/)
    for (const { route, bundle, name } of synthetic) {
      const html = readFileSync(path.join(directory, route, 'index.html'), 'utf8')
      assert.match(html, /id="notebook-curve"/)
      assert.match(html, /alt="Figure from cell curve"/)
      const folder = path.join(directory, 'downloads', bundle)
      const zip = unzipSync(readFileSync(path.join(folder, 'bundle.zip')))
      for (const member of [name + '.py', name + '.ipynb', 'manifest.json']) {
        assert.deepEqual(Buffer.from(zip[member]), readFileSync(path.join(folder, member)))
      }
    }
  }

  const localImage = path.join(root, 'local-image')
  assert.match(py(['-c', [
    'import sys',
    'from pathlib import Path',
    'sys.path[:0] = [sys.argv[1], sys.argv[1] + "/docker"]',
    'from notebook_downloads import stage_downloads, verify_downloads',
    'root, image, seed = map(Path, sys.argv[2:])',
    'stage_downloads(root, image, seed, runtime_id="one-file-test")',
    'assert len(verify_downloads(root, image)) == 3',
  ].join('\n'), project, repository, localImage, localRuns]), /Execution summary: 3 reused, 0 executed/)
  const start = readFileSync(path.join(localImage, 'Start.ipynb'), 'utf8')
  const startIndex = JSON.parse(start).cells.find(({ id }) => id === 'catalog-index').source
  const startText = Array.isArray(startIndex) ? startIndex.join('') : startIndex
  assert.match(startText, /^## Native tutorials\s+- .*downloads\/native\/lesson\/teach\.ipynb/)
  assert.match(startText, /## Porting of deal\.II tutorials\s+\[Open the tutorial map\]/)
  for (const { bundle, name } of synthetic) {
    assert.ok(start.includes(`downloads/${bundle}/${name}.ipynb`))
    assert.deepEqual(readFileSync(path.join(localImage, 'downloads', bundle, name + '.ipynb')),
      readFileSync(path.join(localDist, 'downloads', bundle, name + '.ipynb')))
  }
  put('examples/native/lesson/notebook.json', JSON.stringify({ order: 0 }))
  assert.match(produce(path.join(root, 'local-reordered'), localRuns), /Execution summary: 3 reused, 0 executed/)

})
