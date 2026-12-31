import { readFile } from 'node:fs/promises'
import type { APIRoute } from 'astro'

export const GET: APIRoute = async () => {
  const filename = process.env.PY_DEALII_VERIFICATION_EVIDENCE
  const data = filename ? await readFile(filename, 'utf8') : 'null\n'
  return new Response(data, { headers: { 'Content-Type': 'application/json' } })
}
