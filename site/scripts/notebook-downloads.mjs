import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { catalogPages } from '../catalog/pages.mjs'
import { readEffectiveCatalog } from '../catalog/validate.mjs'
import { guidePages, nativePages } from './guide-catalog.mjs'
import { displayMath, readGuide } from './guides.mjs'
import { notebookChapter, publicationRepository } from './notebook-site.mjs'

export function notebookDownloads() {
  return {
    name: 'tutorial-downloads',
    hooks: {
      async 'astro:build:done'({ dir }) {
        const downloads = path.join(fileURLToPath(dir), 'downloads')
        const effective = readEffectiveCatalog(publicationRepository)
        const native = effective.entries.filter(({ collection }) => collection === 'native')
        const standalone = effective.entries.filter(({ collection }) => collection === 'guide')
        const catalog = { ...effective, entries: effective.entries.filter(({ collection }) =>
          collection === 'tutorial' || collection === 'gallery') }
        const pages = [...catalogPages(catalog, standalone), ...nativePages(native, standalone), ...guidePages(catalog, standalone)]
        for (const page of pages.filter(({ entry }) => entry)) {
          const notes = page.source ? displayMath((await readGuide(page, publicationRepository)).body) : ''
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
