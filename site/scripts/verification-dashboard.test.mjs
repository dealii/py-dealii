import assert from 'node:assert/strict'
import test from 'node:test'
import { compatibleRun, runOutcome, selectDashboardRuns, summarizeEvidence } from './verification-dashboard.mjs'

test('workflow elapsed time and aggregate runner time distinguish overlapping jobs', () => {
  const started_at = '2026-12-30T12:00:00Z'
  const completed_at = '2026-12-30T12:08:00Z'
  const summary = summarizeEvidence(null, {
    started_at, completed_at,
    jobs: [
      { started_at, completed_at: '2026-12-30T12:05:00Z' },
      { started_at: '2026-12-30T12:02:00Z', completed_at },
    ],
  })
  assert.deepEqual(summary.timings, { build: null, execution: null, workflow: 480, runners: 660 })
})

test('suite totals reflect attempted cases and exclude deselected cases from the inventory', () => {
  const cases = [
    { suite: 'native', outcome: 'passed', attempted: true, timings: { build_seconds: 5, execution_seconds: 9 } },
    { suite: 'native', outcome: 'failed', attempted: true, timings: { build_seconds: null, execution_seconds: 4 } },
    { suite: 'native', outcome: 'deselected', attempted: false, timings: {} },
    { suite: 'native', outcome: 'missing', attempted: false, timings: {} },
    { suite: 'compiler', outcome: 'skipped', attempted: false, timings: {} },
    { suite: 'compiler', outcome: 'timed_out', attempted: true, timings: {} },
    { suite: 'compiler', outcome: 'cancelled', attempted: false, timings: {} },
  ]
  const summary = summarizeEvidence({ cases })
  assert.deepEqual(summary.suites, [
    { name: 'compiler', executed: 1, eligible: 3 },
    { name: 'native', executed: 2, eligible: 3 },
  ])
  assert.deepEqual(summary.timings, { build: 5, execution: 13, workflow: null, runners: null })
  assert.deepEqual(summary.outcomes, {
    passed: 1, skipped: 1, deselected: 1, failed: 1, errored: 0, cancelled: 1, timed_out: 1, missing: 1,
  })
  assert.deepEqual(summary.slowest, [cases[0], cases[1]])
})

test('partial runs never replace the latest full result and retried attempts remain distinguishable', () => {
  const run = (id, attempt, kind, conclusion, evidence = null) => ({
    workflow: {
      id, attempt, conclusion, scope: { kind },
      started_at: `2026-12-30T12:0${id}:00Z`,
    },
    evidence,
  })
  const passed = { cases: [{ outcome: 'passed' }] }
  const first = run(1, 1, 'complete', 'success', passed)
  const previousAttempt = run(2, 1, 'complete', 'success', passed)
  const retried = run(2, 2, 'complete', 'cancelled')
  const partial = run(3, 1, 'partial', 'success', passed)
  assert.deepEqual(selectDashboardRuns([first, previousAttempt, retried, partial]), {
    latestFull: retried, lastCompleteSuccess: previousAttempt, latestPartial: partial, historicalComparison: undefined,
  })
  assert.equal(selectDashboardRuns([partial]).latestFull, undefined)
  assert.equal(runOutcome(retried), 'Cancelled')
  assert.equal(runOutcome(run(4, 1, 'complete', 'failure')), 'Failed')
  assert.equal(runOutcome(run(4, 1, 'complete', 'timed_out')), 'Timed out')
  assert.equal(runOutcome(run(4, 1, 'complete', 'success')), 'Incomplete')
  assert.equal(runOutcome(run(4, 1, 'complete', 'success', { cases: [{ outcome: 'missing' }] })), 'Incomplete')
})

test('historical comparisons require the same scope, case inventory and environment', () => {
  const configuration = {
    workflow: { scope: { kind: 'complete', selector: 'All selected' } },
    evidence: {
      environments: [{ id: 'linux', image_digest: 'sha256:example', toolchain: { gcc: '13', python: '3.12' } }],
      cases: [{ id: 'poisson', environment: 'linux', suite: 'native', outcome: 'passed' }],
    },
  }
  const earlier = structuredClone(configuration)
  earlier.evidence.environments[0].toolchain = { python: '3.12', gcc: '13' }
  assert.equal(compatibleRun(configuration, earlier), true)
  earlier.evidence.environments[0].image_digest = 'sha256:another'
  assert.equal(compatibleRun(configuration, earlier), false)
  earlier.evidence.environments = configuration.evidence.environments
  earlier.evidence.cases[0].outcome = 'deselected'
  assert.equal(compatibleRun(configuration, earlier), false)
  earlier.evidence.cases = configuration.evidence.cases
  earlier.workflow.scope = { kind: 'partial', selector: 'All selected' }
  assert.equal(compatibleRun(configuration, earlier), false)
})
