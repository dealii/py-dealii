import assert from 'node:assert/strict'
import { test } from 'node:test'
import inventory from './catalog.json' with { type: 'json' }
import { catalogPages } from './pages.mjs'
import { tutorialMap } from './tutorial-map.mjs'
import { sitePath } from '../scripts/site-base.mjs'

test('the map follows catalog publication and upstream relationships', () => {
  const catalog = {
    entries: inventory.entries.map((entry) => ({ ...entry, status: 'planned', python: null })),
  }
  const step = catalog.entries.find(({ id }) => id === 'step-2')
  const fallback = tutorialMap(catalog, 'tutorials/step-2')
  assert.equal(fallback.current, undefined)
  assert.equal(fallback.byId.get(step.id).href, step.upstream.documentation)
  assert.ok(fallback.byId.get('step-1').followUps.includes(step.id))

  // Simulate the shared loader emitting a newly discovered standalone source.
  step.status = 'published'
  step.python = 'examples/step2/step2.py'
  step.description = 'Pinned chapter tooltip'
  step.kind = 'basic'
  const pages = catalogPages(catalog)
  const { current, byId, chapters } = tutorialMap(catalog, 'tutorials/step-2')
  assert.equal(current.href, sitePath('tutorials/step-2/'))
  assert.ok(pages.some(({ slug, entry }) => slug === 'tutorials/step-2' && entry === step))
  assert.equal(current.description, 'Pinned chapter tooltip')
  assert.equal(current.kind, 'basic')
  assert.equal(current.original, step.upstream.documentation)
  assert.equal(byId.get('MCMC-Laplace').href,
    'https://dealii.org/9.8.0/doxygen/deal.II/code_gallery_MCMC_Laplace.html')
  const landing = tutorialMap(catalog, 'tutorials')
  assert.equal(landing.collection, 'tutorial')
  assert.equal(landing.landing, sitePath('tutorials/'))
  assert.equal(landing.current, undefined)
  assert.equal(landing.byId.get(step.id).reading, sitePath('tutorials/#reading-step-2'))
  assert.deepEqual(['tutorial', 'gallery'].map((group) =>
    chapters.filter(({ collection }) => collection === group).length), [91, 32])
})
