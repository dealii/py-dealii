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

async function panels(page) {
  return page.evaluate(async () => {
    await document.fonts.ready
    const box = (selector) => document.querySelector(selector)?.getBoundingClientRect().toJSON()
    const input = document.querySelector('tutorial-map input')
    const style = getComputedStyle(input)
    const context = document.createElement('canvas').getContext('2d')
    context.font = style.font
    const hint = context.measureText(input.placeholder).width
    const searchWidth = input.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)
    return {
      grid: box('.tutorial-map-grid'),
      map: box('details.tutorial-map-panel'),
      summary: box('.tutorial-map-summary:not([hidden])'),
      hintFits: hint <= searchWidth,
      noOverflow: document.documentElement.scrollWidth <= innerWidth,
    }
  })
}

function sameEdge(actual, expected) {
  assert.ok(Math.abs(actual - expected) <= 1, `expected ${actual} to align with ${expected}`)
}

async function assertPanelLayout(page, sideBySide) {
  const { grid, map, summary, hintFits, noOverflow } = await panels(page)
  assert.ok(summary, 'expected a selected chapter summary')
  assert.ok(hintFits, 'search placeholder fits inside the input')
  assert.ok(noOverflow, 'page has no horizontal overflow')
  if (sideBySide) {
    assert.ok(summary.left >= map.right)
    sameEdge(map.width, summary.width)
    sameEdge(map.top, summary.top)
    sameEdge(map.bottom, summary.bottom)
  } else {
    sameEdge(map.width, grid.width)
    sameEdge(summary.width, grid.width)
    assert.ok(summary.top >= map.bottom)
  }
  return map
}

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

  for (const [width, height, theme, sideBySide] of [
    [1194, 743, 'light', true], [1440, 900, 'dark', true], [390, 844, 'dark', false],
  ]) {
    await t.test(`${width} × ${height} px in ${theme} mode`, async () => {
      const viewport = { width, height }
      const page = await browser.newPage({ viewport, colorScheme: theme })
      try {
        await page.goto(`${origin}${base}tutorials/`)
        await page.locator('tutorial-map input').waitFor({ state: 'visible' })
        assert.equal(await page.locator('html').getAttribute('data-theme'), theme)
        assert.equal(await page.locator('tutorial-map details > summary').textContent(), 'Tutorial map')
        assert.equal(await page.getByRole('heading', { name: 'Browse by number' }).count(), 0)
        const unselected = await panels(page)
        assert.equal(unselected.summary, undefined)
        sameEdge(unselected.map.width, unselected.grid.width)
        const search = page.getByRole('searchbox', { name: 'Search the tutorial map' })
        await search.fill('square')
        await mapLink(page, 'step-1').press('Enter')
        const step1Source = page.locator(`${chapterContent} a[href$="/step1.py"]`)
        await step1Source.first().waitFor()
        const step1Figures = page.locator(`${chapterContent} img[src*="/step-1/"]`)
        assert.equal(await step1Figures.count(), 3)
        assert.ok((await step1Figures.evaluateAll((images) => images.map((image) => image.alt)))
          .some((alt) => /annulus/i.test(alt)))
        assert.equal(await page.locator('main h1').count(), 1)
        assert.match(page.url(), /\/tutorials\/step-1\/$/)
        assert.equal(await search.inputValue(), 'square')
        await assertPanelLayout(page, sideBySide)
        const exactSearch = await page.locator('tutorial-map script[type="application/json"]').evaluate(
          (script) => JSON.parse(script.textContent).find(({ id }) => id === 'step-1').search,
        )
        await search.fill(exactSearch)
        assert.equal(await page.locator('[data-results]').textContent(), '1 match')
        const expanded = await assertPanelLayout(page, sideBySide)
        const toggle = page.locator('details.tutorial-map-panel > summary')
        await toggle.press('Enter')
        const collapsed = await panels(page)
        sameEdge(collapsed.map.width, collapsed.grid.width)
        assert.ok(collapsed.map.height < expanded.height, 'collapsed map stays compact')
        await toggle.press('Enter')
        await assertPanelLayout(page, sideBySide)
        await search.fill('')
        await mapLink(page, 'step-3').click()
        await page.locator(`${chapterContent} a[href$="/step3.ipynb"]`).first().waitFor()
        assert.equal(await step1Source.count(), 0)
        assert.equal(await step1Figures.count(), 0)
        assert.ok(await page.locator(`${chapterContent} img[src*="/step-3/"]`).count())
        assert.match(await page.locator('main h1').textContent(), /Poisson/)
        assert.equal(await page.locator('main h1').count(), 1)
        assert.equal(await page.locator(`${chapterContent} a[href$="/step3.py"]`).count(), 1)
        assert.ok(await page.locator(`${chapterContent} a[href*="step_3.html"]`).count())
        await assertPanelLayout(page, sideBySide)

        const unavailable = upstreamLink(page)
        const unavailableId = await unavailable.locator('..').getAttribute('data-entry')
        await unavailable.click()
        assert.equal(await page.locator(`${chapterContent} [data-notebook-cell]`).count(), 0)
        assert.match(await page.locator(`[data-summary="${unavailableId}"]`).textContent(), /Original C\+\+ tutorial/)
        assert.equal(new URL(page.url()).hash, `#reading-${unavailableId}`)
        await assertPanelLayout(page, sideBySide)
        await page.goBack()
        await page.locator(`${chapterContent} a[href$="/step3.ipynb"]`).first().waitFor()
        await assertPanelLayout(page, sideBySide)
        await page.goForward()
        assert.equal(await page.locator(`${chapterContent} [data-notebook-cell]`).count(), 0)
        await page.goto(`${origin}${numericPath(3)}#rendered-notebook`)
        await page.locator('#rendered-notebook').waitFor()
        await assertPanelLayout(page, sideBySide)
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
