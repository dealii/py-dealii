import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { catalogPages } from '../catalog/pages.mjs'
import { readCatalog } from '../catalog/validate.mjs'
import { displayMath, readGuide } from './guides.mjs'
import { notebookChapter, publicationRepository } from './notebook-site.mjs'

export function notebookDownloads() {
  return {
    name: 'tutorial-downloads',
    hooks: {
      async 'astro:build:done'({ dir }) {
        const downloads = path.join(fileURLToPath(dir), 'downloads')
        const pages = catalogPages(readCatalog(publicationRepository))
        for (const page of pages.filter(({ entry }) => entry)) {
          const notes = page.source ? displayMath((await readGuide(page, publicationRepository)).body) : ""
          const { files } = await notebookChapter(page, notes)
          for (const [file, contents] of files) {
            const filename = path.join(downloads, file)
            await mkdir(path.dirname(filename), { recursive: true })
            await writeFile(filename, contents)
          }
        }
      },
    },
  }
}
