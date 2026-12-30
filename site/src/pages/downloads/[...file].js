import { readFile } from 'node:fs/promises'
import { extname } from 'node:path'
import { guideDownloadFile, guides } from '../../../scripts/manual.mjs'

const types = {
  '.ipynb': 'application/x-ipynb+json',
  '.png': 'image/png',
}

export function getStaticPaths() {
  return guides.flatMap((guide) => (guide.downloads ?? []).map((source) => ({
    params: { file: guideDownloadFile(guide, source) },
    props: { source },
  })))
}

export async function GET({ props }) {
  const contents = await readFile(new URL(`../../../../${props.source}`, import.meta.url))
  const type = types[extname(props.source)] ?? 'application/octet-stream'
  return new Response(contents, { headers: { 'Content-Type': type } })
}
