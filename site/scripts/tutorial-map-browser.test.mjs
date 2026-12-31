import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'
import { preview } from 'astro'
import { chromium } from 'playwright-core'
import { base } from './site-base.mjs'

const browserBinary = process.env.PY_DEALII_CHROMIUM
  ?? ['/usr/bin/google-chrome', '/usr/bin/chromium'].find(existsSync)
const root = fileURLToPath(new URL('../', import.meta.url))
const chapterContent = 'main .sl-markdown-content'
const mapLink = (page, id) => page.locator(`[data-entry="${id}"] > a`)
const numericPath = (step) => `${base}tutorials/step-${step}/`
const upstreamLink = (page) => page.locator('[data-entry] > a[href^="https://dealii.org/"]').first()

test('the tutorial map switches the complete verified chapter in Chromium', {
  skip: !browserBinary && !process.env.GITHUB_ACTIONS && 'Set PY_DEALII_CHROMIUM to a Chromium executable',
}, async (t) => {
  assert.ok(browserBinary, 'Chromium executable for the map browser regression')
  const server = await preview({
    root, base, server: { host: '127.0.0.1', port: 0 }, logLevel: 'error',
  })
  t.after(() => server.stop())
  const origin = `http://${server.host}:${server.port}`
  const browser = await chromium.launch({ executablePath: browserBinary, headless: true })
  t.after(() => browser.close())

  for (const [width, theme] of [[1440, 'light'], [390, 'dark']]) {
    await t.test(`${width} px in ${theme} mode`, async () => {
      const viewport = { width, height: 900 }
      const page = await browser.newPage({ viewport, colorScheme: theme })
      try {
        await page.goto(`${origin}${base}tutorials/`)
        await page.locator('tutorial-map input').waitFor({ state: 'visible' })
        assert.equal(await page.locator('html').getAttribute('data-theme'), theme)
        assert.equal(await page.locator('tutorial-map details > summary').textContent(), 'Tutorial map')
        assert.equal(await page.getByRole('heading', { name: 'Browse by number' }).count(), 0)
        const search = page.getByRole('searchbox', { name: 'Search the tutorial map' })
        await search.fill('square')
        await mapLink(page, 'step-1').press('Enter')
        const step1Source = page.locator(`${chapterContent} a[href$="/step1.py"]`)
        await step1Source.first().waitFor()
        const step1Figures = await page.locator(`${chapterContent} figcaption`).allTextContents()
        assert.ok(step1Figures.some((caption) => /annulus/i.test(caption)))
        assert.equal(await page.locator('main h1').count(), 1)
        assert.match(page.url(), /\/tutorials\/step-1\/$/)
        assert.equal(await search.inputValue(), 'square')
        await search.fill('')
        await mapLink(page, 'step-3').click()
        await page.locator(`${chapterContent} a[href$="/step3.ipynb"]`).first().waitFor()
        assert.equal(await step1Source.count(), 0)
        const figures = await page.locator(`${chapterContent} figcaption`).allTextContents()
        assert.ok(figures.length > 0)
        assert.ok(figures.every((caption) => !/annulus/i.test(caption)))
        assert.equal(await page.locator(`${chapterContent} img[src*="/step-1/"]`).count(), 0)
        assert.ok(await page.locator(`${chapterContent} img[src*="/step-3/"]`).count())
        assert.match(await page.locator('main h1').textContent(), /Poisson/)
        assert.equal(await page.locator('main h1').count(), 1)
        assert.equal(await page.locator(`${chapterContent} a[href$="/step3.py"]`).count(), 1)
        assert.ok(await page.locator(`${chapterContent} a[href*="step_3.html"]`).count())
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true)

        const unavailable = upstreamLink(page)
        const unavailableId = await unavailable.locator('..').getAttribute('data-entry')
        await unavailable.click()
        assert.equal(await page.locator(`${chapterContent} [data-notebook-cell]`).count(), 0)
        assert.match(await page.locator(`[data-summary="${unavailableId}"]`).textContent(), /Original C\+\+ tutorial/)
        assert.equal(new URL(page.url()).hash, `#reading-${unavailableId}`)
        await page.goBack()
        await page.locator(`${chapterContent} a[href$="/step3.ipynb"]`).first().waitFor()
        await page.goForward()
        assert.equal(await page.locator(`${chapterContent} [data-notebook-cell]`).count(), 0)
        await page.goto(`${origin}${numericPath(3)}#rendered-notebook`)
        await page.locator('#rendered-notebook').waitFor()
        assert.equal(await mapLink(page, 'step-3').getAttribute('aria-current'), 'page')
        await page.reload()
        await page.locator('#rendered-notebook').waitFor()
        assert.equal(await page.locator('main h1').count(), 1)
      } finally {
        await page.close()
      }
    })
  }

  await t.test('a slow or failed request never leaves another chapter visible', async () => {
    const page = await browser.newPage()
    try {
      await page.goto(`${origin}${base}tutorials/`)
      await page.locator('tutorial-map input').waitFor({ state: 'visible' })
      let resume
      const delay = new Promise((resolve) => { resume = resolve })
      await page.route(`**${numericPath(1)}`, async (route) => {
        await delay
        await route.continue().catch(() => {})
      })
      await mapLink(page, 'step-1').click()
      await page.getByText('Loading tutorial…').waitFor()
      assert.equal(await page.locator(`${chapterContent} [data-notebook-cell]`).count(), 0)
      await mapLink(page, 'step-3').click()
      await page.locator(`${chapterContent} a[href$="/step3.ipynb"]`).first().waitFor()
      resume()
      assert.equal(await page.locator(`${chapterContent} a[href$="/step1.py"]`).count(), 0)

      await page.unroute(`**${numericPath(1)}`)
      await page.route(`**${numericPath(1)}`, (route) => route.abort())
      await mapLink(page, 'step-1').click()
      const fallback = page.getByRole('link', { name: 'Open the tutorial directly' })
      await fallback.waitFor()
      assert.equal(await fallback.getAttribute('href'), numericPath(1))
      assert.equal(await page.locator(`${chapterContent} [data-notebook-cell]`).count(), 0)
    } finally {
      await page.close()
    }
  })

  await t.test('chapter links work without JavaScript', async () => {
    const page = await browser.newPage({ javaScriptEnabled: false })
    try {
      await page.goto(`${origin}${base}tutorials/`)
      await mapLink(page, 'step-1').click()
      await page.locator(`${chapterContent} a[href$="/step1.ipynb"]`).first().waitFor()
      assert.match(page.url(), /\/tutorials\/step-1\/$/)
      assert.match(await upstreamLink(page).getAttribute('href'), /^https:\/\/dealii\.org\//)
    } finally {
      await page.close()
    }
  })
})
