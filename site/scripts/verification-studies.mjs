import { readFileSync } from 'node:fs'
import Ajv from 'ajv'
import evidenceSchema from '../../scripts/verification-evidence.schema.json' with { type: 'json' }

const validate = new Ajv({ formats: { 'date-time': true } }).compile(evidenceSchema)

export const studyIds = {
  poisson: 'poisson-full-reference',
  step6: 'step6-full-reference',
}

export function studies(input, documentedRevision) {
  if (!input) return null
  if (!validate(input)) throw new Error(`Invalid verification evidence: ${JSON.stringify(validate.errors)}`)
  const { run, cases, environments, measurements } = input
  if (run.repository !== 'dealii/py-dealii' || run.scope.kind !== 'complete') {
    throw new Error('Numerical verification requires complete upstream evidence')
  }
  const byStudy = Object.fromEntries(Object.values(studyIds).map((id) => [id, []]))
  for (const test of cases) {
    if (!Object.hasOwn(byStudy, test.id)) continue
    const environment = environments.find(({ id }) => id === test.environment)
    if (!environment) throw new Error(`Missing environment for ${test.id}`)
    const selected = measurements.filter(({ case_id, environment }) =>
      case_id === test.id && environment === test.environment)
    byStudy[test.id].push({ test, environment, measurements: selected })
  }
  return { run, historical: Boolean(documentedRevision && run.revision !== documentedRevision), byStudy }
}

export function loadStudies(filename, revision) {
  return studies(filename && JSON.parse(readFileSync(filename, 'utf8')), revision)
}

export function tolerance(sample) {
  return sample.atol + sample.rtol * Math.abs(sample.expected)
}

export function errorPlot(measurements) {
  const values = measurements.filter(({ name }) => name.endsWith('scaled solution L2 error'))
    .map(({ name, sequence }) => ({
      label: name.split(' ')[0],
      value: Math.max(...sequence.map(({ actual }) => actual)),
      limit: Math.max(...sequence.map(tolerance)),
    }))
  if (!values.length) return null
  const powers = values.flatMap(({ value, limit }) => [value, limit])
    .filter((value) => value > 0).map(Math.log10)
  if (!powers.length) return null
  const left = Math.min(-16, Math.floor(Math.min(...powers)))
  const right = Math.max(left + 1, Math.ceil(Math.max(...powers)))
  const width = (value) => value > 0 ? 100 * (Math.log10(value) - left) / (right - left) : 0
  return {
    left, right, widths: values.map(({ label, value, limit }) => ({
      label, value, limit, valueWidth: width(value), limitWidth: width(limit),
    })),
  }
}
