export const outcomeLabels = {
  passed: 'Passed',
  skipped: 'Skipped',
  deselected: 'Deselected',
  failed: 'Failed',
  errored: 'Error',
  cancelled: 'Cancelled',
  timed_out: 'Timed out',
  missing: 'Missing result',
}

function sumMeasured(items, value) {
  const values = items.map(value).filter(Number.isFinite)
  return values.length ? values.reduce((total, seconds) => total + seconds, 0) : null
}

function elapsed(start, end) {
  if (!start || !end) return null
  const seconds = (Date.parse(end) - Date.parse(start)) / 1_000
  return Number.isFinite(seconds) && seconds >= 0 ? seconds : null
}

export function summarizeEvidence(record, workflow) {
  const cases = record?.cases ?? []
  const outcomes = Object.fromEntries(Object.keys(outcomeLabels).map((outcome) => [outcome, 0]))
  const suites = new Map()
  for (const testCase of cases) {
    outcomes[testCase.outcome]++
    const suite = suites.get(testCase.suite) ?? { name: testCase.suite, executed: 0, eligible: 0 }
    suite.eligible += Number(testCase.outcome !== 'deselected')
    suite.executed += Number(testCase.attempted)
    suites.set(testCase.suite, suite)
  }

  return {
    outcomes,
    suites: [...suites.values()].sort((first, second) => first.name.localeCompare(second.name)),
    timings: {
      build: sumMeasured(cases, ({ timings }) => timings.build_seconds),
      execution: sumMeasured(cases, ({ timings }) => timings.execution_seconds),
      workflow: elapsed(workflow?.started_at, workflow?.completed_at),
      runners: sumMeasured(workflow?.jobs ?? [], (job) => elapsed(job.started_at, job.completed_at)),
    },
    slowest: cases.filter(({ timings }) => Number.isFinite(timings.execution_seconds))
      .sort((first, second) => second.timings.execution_seconds - first.timings.execution_seconds)
      .slice(0, 10),
  }
}

export function runOutcome({ workflow, evidence }) {
  const conclusion = workflow.conclusion
  if (conclusion === 'cancelled') return 'Cancelled'
  if (conclusion === 'timed_out') return 'Timed out'
  if (conclusion === 'failure') return 'Failed'
  if (conclusion !== 'success') return 'Incomplete'
  if (!evidence || evidence.cases.length === 0) return 'Incomplete'
  if (evidence.cases.some(({ outcome }) => outcome === 'timed_out')) return 'Timed out'
  if (evidence.cases.some(({ outcome }) => ['failed', 'errored'].includes(outcome))) return 'Failed'
  if (evidence.cases.some(({ outcome }) => ['cancelled', 'missing'].includes(outcome))) return 'Incomplete'
  return 'Succeeded'
}

export function selectDashboardRuns(entries) {
  const latestAttempts = new Map()
  for (const entry of entries) {
    const { id, attempt } = entry.workflow
    const previous = latestAttempts.get(id)
    if (!previous || attempt > previous.workflow.attempt) latestAttempts.set(id, entry)
  }
  const byTime = (first, second) =>
    Date.parse(second.workflow.started_at) - Date.parse(first.workflow.started_at)
      || second.workflow.id - first.workflow.id
  const runs = [...latestAttempts.values()].sort(byTime)
  const fullRuns = runs.filter(({ workflow }) => workflow.scope.kind === 'complete')
  const latestFull = fullRuns[0]
  const successes = [...entries]
    .filter((entry) => entry.workflow.scope.kind === 'complete' && runOutcome(entry) === 'Succeeded')
    .sort((first, second) => byTime(first, second) || second.workflow.attempt - first.workflow.attempt)
  return {
    latestFull,
    lastCompleteSuccess: successes[0],
    latestPartial: runs.find(({ workflow }) => workflow.scope.kind === 'partial'),
    historicalComparison: successes.find((entry) => entry !== latestFull && compatibleRun(latestFull, entry)),
  }
}

export function compatibleRun(current, previous) {
  if (!current?.evidence || !previous?.evidence) return false
  if (current.workflow.scope.kind !== previous.workflow.scope.kind ||
    current.workflow.scope.selector !== previous.workflow.scope.selector) return false
  const environmentKey = (entry) => JSON.stringify(entry.evidence.environments
    .map(({ id, image_digest, toolchain }) => [id, image_digest, Object.entries(toolchain).sort()])
    .sort(([first], [second]) => first.localeCompare(second)))
  const inventoryKey = (entry) => JSON.stringify(entry.evidence.cases
    .map(({ id, environment, suite, outcome }) => JSON.stringify([id, environment, suite, outcome === 'deselected']))
    .sort())
  return environmentKey(current) === environmentKey(previous) && inventoryKey(current) === inventoryKey(previous)
}
