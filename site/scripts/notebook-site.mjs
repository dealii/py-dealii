import { realpathSync } from 'node:fs'
import { catalogRepository } from '../catalog/validate.mjs'
import { readExecutedBundle } from './notebook-artifacts.mjs'
import { renderNotebookChapter } from './notebook-chapters.mjs'

// The override is also used by the synthetic preview so it can leave the live catalog intact.
export const publicationRepository = realpathSync(process.env.PY_DEALII_CATALOG_ROOT ?? catalogRepository)

export async function notebookChapter({ entry, slug }, notes) {
  const bundle = readExecutedBundle(entry, publicationRepository, process.env.PY_DEALII_NOTEBOOKS)
  return renderNotebookChapter(entry, bundle, publicationRepository, slug, notes)
}
