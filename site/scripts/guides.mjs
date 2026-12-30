import { existsSync, statSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { visit } from 'unist-util-visit'
import { guides } from './manual.mjs'
import { github, sitePath } from './site-base.mjs'

const repository = fileURLToPath(new URL('../../', import.meta.url))
const routes = new Map(guides.map(({ source, slug }) => [source, slug]))

export function guideContent(source, { section, source: filename }) {
  const lines = source.replaceAll('\r\n', '\n').split('\n')
  const start = section ? lines.indexOf('## ' + section) : 0
  const heading = start >= 0 && lines[start].match(/^#+ (.+)$/)
  if (!heading) throw new Error(`Guide heading missing in ${filename}`)
  const nextSection = section && lines.findIndex((line, i) => i > start && /^#{1,2} /.test(line))
  const end = nextSection > 0 ? nextSection : lines.length

  const body = lines.slice(start + 1, end).join('\n').trim()
  return { title: heading[1], body }
}

// GitHub-style display delimiters in existing guides become remark-math blocks.
export function displayMath(text) {
  let fence
  return text.split('\n').map((line) => {
    const match = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/)
    if (match) {
      const [, marker, tail] = match
      if (!fence) fence = marker
      else if (fence[0] === marker[0] && marker.length >= fence.length && !tail.trim()) {
        fence = undefined
      }
      return line
    }
    return !fence && /^ {0,3}\\[\[\]]\s*$/.test(line) ? '$$' : line
  }).join('\n')
}

export function linkFromGuide() {
  return (tree, file) => {
    if (!file.path) return
    const source = path.resolve(file.path)
    if (!routes.has(path.relative(repository, source))) return

    visit(tree, ['link', 'image', 'definition'], (node) => {
      const url = node.url
      if (/^(?:[a-z][a-z+.-]*:|\/|#|\?)/i.test(url)) return

      const [relativeURL] = url.split(/[?#]/, 1)
      const target = path.resolve(path.dirname(source), decodeURIComponent(relativeURL))
      const relativePath = path.relative(repository, target)
      if (relativePath === '..' || relativePath.startsWith('../') || !existsSync(target)) {
        throw new Error(`Invalid guide link ${url} in ${path.relative(repository, source)}`)
      }

      // Keep relative images so Astro can process and bundle them locally.
      if (node.type === 'image' || /\.(avif|gif|jpe?g|png|svg|webp)$/i.test(target)) return

      const suffix = url.slice(relativeURL.length)
      const route = routes.get(relativePath)
      const encoded = relativePath.split(path.sep).map(encodeURIComponent).join('/')
      const repoRoute = statSync(target).isDirectory() ? 'tree' : 'blob'
      node.url = route
        ? sitePath(`${route}/`) + suffix
        : `${github}/${repoRoute}/main/${encoded}${suffix}`
    })
  }
}

export function withGuides(local) {
  return {
    ...local,
    name: 'project-manual',
    async load(context) {
      await local.load(context)

      async function loadGuide(guide) {
        const { slug, source, description } = guide
        const filename = path.resolve(repository, source)
        const markdown = await readFile(filename, 'utf8')
        const { title, body } = guideContent(markdown, guide)
        const filePath = path.relative(fileURLToPath(context.config.root), filename)
        const data = await context.parseData({
          id: slug,
          data: { title, description },
          filePath,
        })
        const rendered = await context.renderMarkdown(displayMath(body), {
          fileURL: pathToFileURL(filename),
        })
        context.store.set({
          id: slug, body, data, filePath, rendered,
          assetImports: rendered.metadata?.imagePaths,
        })
      }

      await Promise.all(guides.map(loadGuide))
      if (context.watcher) {
        for (const guide of guides) {
          const filename = path.resolve(repository, guide.source)
          context.watcher.add(filename)
          context.watcher.on('change', async (changed) => {
            if (changed !== filename) return
            try {
              await loadGuide(guide)
            } catch (error) {
              context.logger.error(error.message)
            }
          })
        }
      }
    },
  }
}
