import assert from 'node:assert/strict'
import { test } from 'node:test'
import { errorPlot, studies, studyIds, tolerance } from './verification-studies.mjs'

const source = { job_id: 21, url: 'https://github.com/dealii/py-dealii/actions/runs/10/job/21' }
const revision = 'a'.repeat(40)
const base = {
  schema_version: 1,
  run: {
    id: 10, attempt: 2, timestamp: '2026-03-01T03:17:00Z', revision,
    repository: 'dealii/py-dealii', scope: { kind: 'complete', selector: 'full-verification' },
  },
  environments: [{ id: 'linux', toolchain: { 'deal.II': '9.8.0' }, image_digest: null }],
  cases: [{
    id: studyIds.step6, environment: 'linux', suite: 'native-reference',
    outcome: 'failed', reason: 'One observation exceeds its tolerance', attempted: true,
    expected_measurements: ['free/loops scaled solution L2 error'],
    timings: { build_seconds: null, execution_seconds: null }, source,
  }],
  measurements: [{
    case_id: studyIds.step6, environment: 'linux', name: 'free/loops scaled solution L2 error',
    reference: { type: 'independent_cpp', id: 'Native Step-6 study' }, unit: 'dimensionless',
    actual: 2e-9, expected: 0, atol: 1e-9, rtol: 0, source,
    sequence: [{ index: 0, actual: 0, expected: 0, atol: 1e-9, rtol: 0 },
      { index: 1, actual: 2e-9, expected: 0, atol: 1e-9, rtol: 0 }],
  }],
  coverage: { execution: { executed: 1, eligible: 1 },
    measurements: { received: 1, expected: 1, matched: 1, missing: [] }, code: [] },
}

test('distinguishes missing, historical, and failed observations', () => {
  assert.equal(studies(undefined, revision), null)
  const current = studies(base, revision)
  assert.equal(current.historical, false)
  assert.equal(current.byStudy[studyIds.poisson].length, 0)
  assert.equal(current.byStudy[studyIds.step6][0].test.outcome, 'failed')
  assert.equal(studies(base, 'b'.repeat(40)).historical, true)
  assert.throws(() => studies({ ...base, run: { ...base.run, repository: 'fork/py-dealii' } }), /upstream/)
})

test('places errors and acceptance limits on a finite log scale', () => {
  const plot = errorPlot(base.measurements)
  assert.equal(plot.widths[0].value, 2e-9)
  assert.equal(plot.widths[0].limit, 1e-9)
  assert.ok(plot.widths[0].valueWidth > plot.widths[0].limitWidth)
  assert.equal(tolerance({ atol: 0.1, rtol: 0.01, expected: -20 }), 0.30000000000000004)
  assert.equal(errorPlot([]), null)
})
