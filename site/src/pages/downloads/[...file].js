import { readFile } from 'node:fs/promises'
import { extname } from 'node:path'

const types = {
  '.ipynb': 'application/x-ipynb+json',
  '.png': 'image/png',
}

export function getStaticPaths() {
  return __PY_DEALII_GUIDE_DOWNLOADS__
}

export async function GET({ props }) {
  const contents = await readFile(new URL(props.url))
  const type = types[extname(props.source)] ?? 'application/octet-stream'
  return new Response(contents, { headers: { 'Content-Type': type } })
}
