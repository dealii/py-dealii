import { realpathSync } from 'node:fs'
import { catalogRepository } from '../catalog/validate.mjs'
import { readArtifact, readExecutedBundle, sha256 } from './notebook-artifacts.mjs'
import { renderNotebookChapter } from './notebook-chapters.mjs'
import { renderCacheEnabled, renderPagePart } from './page-render-cache.mjs'

// The override is also used by the synthetic preview so it can leave the live catalog intact.
export const publicationRepository = realpathSync(process.env.PY_DEALII_CATALOG_ROOT ?? catalogRepository)

export async function notebookChapter({ entry, slug }, notes) {
  const bundle = readExecutedBundle(entry, publicationRepository, process.env.PY_DEALII_NOTEBOOKS)
  const render = () => renderNotebookChapter(entry, bundle, publicationRepository, slug, notes)
  if (!renderCacheEnabled) return render()
  const assets = entry.assets.map((file) => [file, sha256(readArtifact(publicationRepository, file))])
  const result = await renderPagePart('notebook', slug,
    [entry, notes, assets, sha256(bundle.files.get('manifest.json'))], async () => {
      const { body, files } = await render()
      return { body, files: [...files].map(([file, bytes]) => [file, bytes.toString('base64')]) }
    })
  return { body: result.body, files: new Map(result.files.map(([file, bytes]) => [file, Buffer.from(bytes, 'base64')])) }
}
