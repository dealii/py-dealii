import { existsSync, statSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import remarkParse from 'remark-parse'
import { unified } from 'unified'
import { visit } from 'unist-util-visit'
import { catalogPages, chapterPath } from '../catalog/pages.mjs'
import { readEffectiveCatalog } from '../catalog/validate.mjs'
import { guideDownloadFile, guides, standaloneGuides } from './manual.mjs'
import { notebookChapter, publicationRepository } from './notebook-site.mjs'
import { sha256 } from './notebook-artifacts.mjs'
import { renderCacheEnabled, renderPagePart } from './page-render-cache.mjs'
import { guideCatalog, guidePages, nativePages } from './guide-catalog.mjs'
import { github, sitePath } from './site-base.mjs'

const repository = fileURLToPath(new URL('../../', import.meta.url))
const routes = new Map(guides.map((guide) => [guide.source, guide]))
const publicManual = 'https://dealii.github.io/py-dealii/'
// Remark can run in a separate module instance from the content loader.
const legacyRoutes = new Map(standaloneGuides.filter(({ legacySource }) => legacySource)
  .map((guide) => [guide.legacySource, guide]))
const tutorialRoutes = new Set(guideCatalog(publicationRepository).map(({ route }) => route))
const markdownParser = unified().use(remarkParse)
const linkedSource = ({ source, legacySource }) => source ?? legacySource

function mapOutsideFences(lines, transform) {
  let fence
  return lines.map((line, index) => {
    const match = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/)
    if (match) {
      const [, marker, tail] = match
      if (!fence) fence = marker
      else if (fence[0] === marker[0] && marker.length >= fence.length && !tail.trim()) {
        fence = undefined
      }
      return line
    }
    return fence ? line : transform(line, index)
  })
}

export function guideContent(source, { section, sections, source: filename }) {
  const lines = source.replaceAll('\r\n', '\n').split('\n')
  const headings = []
  mapOutsideFences(lines, (line, index) => {
    const heading = line.match(/^(#{1,2}) (.+)$/)
    if (heading) headings.push({ index, level: heading[1].length, title: heading[2] })
    return line
  })

  const range = (i) => lines.slice(headings[i].index + 1, headings[i + 1]?.index)
  const findSection = (title) => {
    const index = headings.findIndex((heading) => heading.level === 2 && heading.title === title)
    if (index < 0) throw new Error(`Guide section "${title}" missing in ${filename}`)
    return index
  }

  if (section) {
    return { title: section, body: range(findSection(section)).join('\n').trim() }
  }
  if (headings[0]?.level !== 1 || headings[0].index !== 0) {
    throw new Error(`Guide heading missing in ${filename}`)
  }
  const body = sections
    ? range(0).concat(...sections.map((title) => [`## ${title}`, ...range(findSection(title))]))
    : lines.slice(1)
  return { title: headings[0].title, body: body.join('\n').trim() }
}

export async function readGuide(guide, root = repository) {
  const filename = path.resolve(root, guide.source)
  const source = await readFile(filename, 'utf8').catch((error) => {
    if (error.code !== 'ENOENT') throw error
    throw new Error(`Guide source "${guide.source}" missing for "${guide.slug}"`, { cause: error })
  })
  return guideContent(source, guide)
}

// GitHub-style display delimiters in existing guides become remark-math blocks.
export function displayMath(text) {
  return mapOutsideFences(text.split('\n'), (line) =>
    /^ {0,3}\\[\[\]]\s*$/.test(line) ? '$$' : line
  ).join('\n')
}

function rewriteGuideLinks(tree, source, images) {
  const currentGuide = source && routes.get(path.relative(repository, source))
  let publishedChapters
  visit(tree, ['link', 'image', 'definition'], (node) => {
    const url = node.url
    if (node.type !== 'image' && url.startsWith(publicManual)) {
      const target = url.slice(publicManual.length)
      const [pathname] = target.split(/[?#]/, 1)
      const slug = pathname.replace(/\/$/, '')
      if (guides.some((guide) => guide.slug === slug)) {
        node.url = sitePath(target)
        return
      }
      publishedChapters ??= new Set(readEffectiveCatalog(publicationRepository).entries
        .filter(({ status }) => status === 'published').map((entry) => entry.route ?? chapterPath(entry)))
      if (publishedChapters.has(slug)) node.url = sitePath(target)
      return
    }
    if (!currentGuide || /^(?:[a-z][a-z+.-]*:|\/|#|\?)/i.test(url)) return

    const [relativeURL] = url.split(/[?#]/, 1)
    const target = path.resolve(path.dirname(source), decodeURIComponent(relativeURL))
    const relativePath = path.relative(repository, target)
    if (relativePath === '..' || relativePath.startsWith('../') || !existsSync(target)) {
      throw new Error(`Invalid guide link ${url} in ${path.relative(repository, source)}`)
    }

    const suffix = url.slice(relativeURL.length)
    if (currentGuide.downloads?.includes(relativePath)) {
      node.url = sitePath(`downloads/${guideDownloadFile(currentGuide, relativePath)}`) + suffix
      if (node.type === 'link') {
        node.data ??= {}
        node.data.hProperties = { ...node.data.hProperties, download: true }
      }
      return
    }

    // Keep other relative images so Astro can process and bundle them locally.
    if (node.type === 'image' || /\.(avif|gif|jpe?g|png|svg|webp)$/i.test(target)) {
      images?.add(target)
      return
    }

    const guide = routes.get(relativePath) ?? legacyRoutes.get(relativePath)
    const encoded = relativePath.split(path.sep).map(encodeURIComponent).join('/')
    const repoRoute = statSync(target).isDirectory() ? 'tree' : 'blob'
    const top = guide?.section?.toLowerCase().replaceAll(' ', '-')
    node.url = guide
      ? sitePath(`${guide.slug}/`) + (top && suffix === '#' + top ? '' : suffix)
      : `${github}/${repoRoute}/main/${encoded}${suffix}`
  })
}

export function linkFromGuide() {
  return (tree, file) => {
    rewriteGuideLinks(tree, file.path ? path.resolve(file.path) : undefined)
  }
}

async function guideLinkInputs(body, filename) {
  const tree = markdownParser.parse(body)
  const images = new Set()
  rewriteGuideLinks(tree, filename, images)
  const links = []
  visit(tree, ['link', 'image', 'definition'], ({ url }) => { links.push(url) })
  return [links, await Promise.all([...images].map((image) => readFile(image).then(sha256)))]
}

export function withGuides(local) {
  return {
    ...local,
    name: 'project-manual',
    async load(context) {
      await local.load(context)

      async function loadPage(page) {
        const { slug, source, entry, description, tableOfContents } = page
        let { title, body } = page
        let filename
        let filePath
        if (entry) {
          const notes = source ? displayMath((await readGuide(page, publicationRepository)).body) : ''
          const chapter = await notebookChapter(page, notes)
          body = [chapter.body, page.attribution, page.after].filter(Boolean).join('\n\n')
        } else if (source) {
          filename = path.resolve(repository, source)
          filePath = path.relative(fileURLToPath(context.config.root), filename)
          const guide = await readGuide(page)
          title ??= guide.title
          body = [page.before, guide.body, page.after].filter(Boolean).join('\n\n')
        }
        const data = await context.parseData({
          id: slug,
          data: { title, description, tableOfContents },
          filePath,
        })
        const markdown = displayMath(body)
        const render = () => context.renderMarkdown(markdown, {
          fileURL: filename ? pathToFileURL(filename) : undefined,
        })
        const cacheable = entry || page.collection || tutorialRoutes.has(slug)
        const rendered = renderCacheEnabled && cacheable
          ? await renderPagePart('markdown', slug, [
            markdown, filePath,
            filename || markdown.includes(publicManual) ? await guideLinkInputs(markdown, filename) : null,
          ], render)
          : await render()
        context.store.set({
          id: slug, body, data, filePath, rendered,
          assetImports: rendered.metadata?.imagePaths,
        })
      }

      const guideSlugs = new Set(guides.map(({ slug }) => slug))
      let previousCatalogPages = new Map()
      async function loadCatalog() {
        const effective = readEffectiveCatalog(publicationRepository)
        const native = effective.entries.filter(({ collection }) => collection === 'native')
        const standalone = effective.entries.filter(({ collection }) => collection === 'guide')
        const catalog = { ...effective, entries: effective.entries.filter(({ collection }) =>
          collection === 'tutorial' || collection === 'gallery') }
        const pages = [...catalogPages(catalog, standalone), ...nativePages(native, standalone),
          ...guidePages(catalog, standalone).filter(({ source }) => !source)]
        const previousSources = new Set([...previousCatalogPages.values()].map(linkedSource))
        const sources = new Set()
        for (const page of pages) {
          const { slug } = page
          const source = linkedSource(page)
          if (guideSlugs.has(slug) || (context.store.has(slug) && !previousCatalogPages.has(slug))) {
            throw new Error(`Catalog route "${slug}" conflicts with a manual page`)
          }
          if (source) {
            if (sources.has(source) || (routes.has(source) && !previousSources.has(source))) {
              throw new Error(`Catalog source "${source}" conflicts with a manual page`)
            }
            sources.add(source)
          }
        }
        for (const page of previousCatalogPages.values()) {
          const source = linkedSource(page)
          if (source) routes.delete(source)
        }
        for (const page of pages) {
          const source = linkedSource(page)
          if (source) routes.set(source, page)
        }
        await Promise.all(pages.map(loadPage))
        const newCatalogPages = new Map(pages.map((page) => [page.slug, page]))
        for (const slug of previousCatalogPages.keys()) {
          if (!newCatalogPages.has(slug)) context.store.delete(slug)
        }
        previousCatalogPages = newCatalogPages
        if (context.watcher) {
          for (const source of sources) context.watcher.add(path.resolve(publicationRepository, source))
        }
      }

      await loadCatalog()
      await Promise.all(guides.map(loadPage))
      if (context.watcher) {
        const catalogFile = path.join(publicationRepository, 'site/catalog/catalog.json')
        const pinsFile = path.join(publicationRepository, 'site/catalog/upstream.json')
        const examples = path.join(publicationRepository, 'examples')
        context.watcher.add([catalogFile, pinsFile, examples])
        context.watcher.on('all', async (event, changed) => {
          if (!['add', 'change', 'unlink'].includes(event)) return
          if (changed !== catalogFile && changed !== pinsFile && !changed.startsWith(examples + path.sep)
            && ![...previousCatalogPages.values()].map(linkedSource).some((source) =>
              source && changed === path.resolve(publicationRepository, source))) return
          try {
            await loadCatalog()
          } catch (error) {
            context.logger.error(error.message)
          }
        })
        for (const guide of guides) {
          const filename = path.resolve(repository, guide.source)
          context.watcher.add(filename)
          context.watcher.on('change', async (changed) => {
            if (changed !== filename) return
            try {
              await loadPage(guide)
            } catch (error) {
              context.logger.error(error.message)
            }
          })
        }
      }
    },
  }
}
