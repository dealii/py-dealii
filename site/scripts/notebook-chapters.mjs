import path from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { Zip, ZipDeflate } from 'fflate'
import katex from 'katex'
import rehypeParse from 'rehype-parse'
import rehypeSanitize from 'rehype-sanitize'
import rehypeStringify from 'rehype-stringify'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import remarkParse from 'remark-parse'
import remarkStringify from 'remark-stringify'
import sharp from 'sharp'
import { unified } from 'unified'
import { visit } from 'unist-util-visit'
import { notebookText, readArtifact, sha256, timeSeriesMime } from './notebook-artifacts.mjs'
import { base, sitePath } from './site-base.mjs'

const markdown = unified().use(remarkParse).use(remarkGfm).use(remarkMath).use(remarkStringify)
const html = unified().use(rehypeParse, { fragment: true }).use(rehypeStringify)
const safeHTML = html().use(rehypeSanitize, {
  tagNames: ['a', 'abbr', 'b', 'blockquote', 'br', 'caption', 'code', 'dd', 'div', 'dl', 'dt',
    'em', 'figcaption', 'figure', 'i', 'img', 'li', 'ol', 'p', 'pre', 's', 'span', 'strong',
    'sub', 'sup', 'table', 'tbody', 'td', 'tfoot', 'th', 'thead', 'tr', 'ul'],
  attributes: {
    a: ['href', 'title'], img: ['src', 'alt', 'title'], td: ['colSpan', 'rowSpan'],
    th: ['colSpan', 'rowSpan', ['scope', 'row', 'col', 'rowgroup', 'colgroup']],
  },
  protocols: { href: ['https', 'http', 'mailto'], src: [] },
  strip: ['script', 'style', 'iframe', 'object', 'template', 'svg', 'math'],
})
// SVG is rasterized after cleaning. Paint, clipping, and use may reference only local IDs.
const fragment = /^#[\w:.-]+$/
const localPaint = /^(?:url\(#[\w:.-]+\)|#[\da-fA-F]{3,8}|[a-zA-Z]+|rgba?\([\d.,%\s]+\))$/
const safeSVG = html().use(rehypeSanitize, {
  tagNames: ['svg', 'defs', 'g', 'title', 'desc', 'path', 'rect', 'circle', 'ellipse', 'line',
    'polyline', 'polygon', 'text', 'tspan', 'use', 'clipPath', 'linearGradient', 'radialGradient', 'stop'],
  attributes: {
    '*': ['id', 'transform', ['fill', localPaint], ['stroke', localPaint], 'strokeWidth',
      'strokeDashArray', 'strokeLineCap', 'strokeLineJoin', 'fillRule', 'fillOpacity',
      'strokeOpacity', 'opacity', ['clipPath', localPaint]],
    svg: ['viewBox', 'width', 'height', 'preserveAspectRatio', ['xmlns', 'http://www.w3.org/2000/svg'],
      ['xmlnsXLink', 'http://www.w3.org/1999/xlink']],
    path: ['d'], rect: ['x', 'y', 'width', 'height', 'rx', 'ry'], circle: ['cx', 'cy', 'r'],
    ellipse: ['cx', 'cy', 'rx', 'ry'], line: ['x1', 'x2', 'y1', 'y2'],
    polygon: ['points'], polyline: ['points'], use: [['href', fragment], ['xLinkHref', fragment], 'x', 'y'],
    text: ['x', 'y', 'textAnchor', 'fontSize', 'fontWeight', 'fontStyle'],
    tspan: ['x', 'y', 'dx', 'dy'], clipPath: ['clipPathUnits'],
    linearGradient: ['x1', 'x2', 'y1', 'y2', 'gradientUnits', 'gradientTransform'],
    radialGradient: ['cx', 'cy', 'r', 'fx', 'fy', 'gradientUnits', 'gradientTransform'],
    stop: ['offset', ['stopColor', localPaint], 'stopOpacity'],
  },
  clobber: [],
  strip: ['script', 'style', 'foreignObject', 'image', 'iframe', 'a', 'filter'],
})
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (char) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char])
const htmlBlock = (content) => `<div>${content.replaceAll('\r', '&#13;').replaceAll('\n', '&#10;')}</div>`
const codeBlock = (value, lang) => markdown.stringify({ type: 'root', children: [{ type: 'code', lang, value }] })

// Only inert types are linked directly. The archive retains all inputs with their original names.
const directInputs = new Set(['.bin', '.csv', '.dat', '.inp', '.json', '.md', '.msh', '.py', '.tsv',
  '.txt', '.vtk', '.vtu', '.pvtu', '.pvd'])
const imageTypes = new Set(['.png', '.jpeg', '.jpg', '.webp', '.svg'])
const localOrigin = 'https://manual.invalid'

function cleanURL(value) {
  return typeof value === 'string' && value !== '' && !/[\u0000-\u0020\u007f\\]/.test(value)
    && !value.startsWith('//')
}

function downloadFiles(bundle) {
  const { files, sourcePath, notebookPath, prefix } = bundle
  const chunks = []
  const archive = new Zip((error, chunk) => {
    if (error) throw error
    chunks.push(chunk)
  })
  for (const [filename, bytes] of files) {
    const member = new ZipDeflate(filename)
    member.mtime = new Date(1980, 0, 1)
    archive.add(member)
    member.push(bytes, true)
  }
  archive.end()
  return new Map([
    ...[...files].filter(([filename]) => filename === sourcePath || filename === notebookPath
      || filename === 'manifest.json' || directInputs.has(path.posix.extname(filename).toLowerCase())
      || /^series\/media\/[\w.-]+\.(png|webm)$/.test(filename))
      .map(([filename, bytes]) => [`${prefix}/${filename}`, bytes]),
    [`${prefix}/bundle.zip`, Buffer.concat(chunks)],
  ])
}

function chapterMedia(entry, bundle, repository, slug, files) {
  const { prefix } = bundle
  const assetLocations = [entry.page, entry.python].filter(Boolean).map(path.posix.dirname)
  const bundlesURL = `downloads/${prefix}/`
  const manual = 'https://dealii.github.io/py-dealii/'
  const workedLinks = new Set((entry.related_links ?? []).filter(({ worked }) => worked)
    .map(({ route, section }) => `${manual}${route}/#${section}`))

  async function image(bytes, extension) {
    if (extension === '.svg') {
      const tree = safeSVG.runSync(safeSVG.parse(bytes.toString('utf8')))
      const roots = tree.children.filter(({ type }) => type === 'element')
      if (roots.length !== 1 || roots[0].tagName !== 'svg') throw new Error('expected an SVG image')
      roots[0].properties.xmlns = 'http://www.w3.org/2000/svg'
      bytes = Buffer.from(safeSVG.stringify(roots[0]))
    }
    const input = sharp(bytes, { failOn: 'warning', limitInputPixels: 16_000_000 })
    const { format } = await input.metadata()
    const expected = { '.jpg': 'jpeg', '.jpeg': 'jpeg' }[extension] ?? extension.slice(1)
    if (format !== expected) throw new Error(`expected ${expected} image content`)
    const { data, info } = await input.png().toBuffer({ resolveWithObject: true })
    const filename = `_images/${prefix}/${sha256(data)}.png`
    files.set(filename, data)
    return { src: sitePath(`downloads/${filename}`), width: info.width, height: info.height }
  }

  async function relativeImage(value) {
    if (!cleanURL(value) || /[:?#]/.test(value) || value.startsWith('/')) {
      throw new Error(`expected a declared local image, got ${value}`)
    }
    const filename = decodeURIComponent(value)
    const extension = path.posix.extname(filename).toLowerCase()
    const target = path.posix.normalize(filename)
    const asset = assetLocations.map((folder) => path.posix.join(folder, filename))
      .find((candidate) => entry.assets.includes(candidate))
    const bytes = bundle.files.get(target) ?? (asset && readArtifact(repository, asset))
    if (!bytes || !imageTypes.has(extension)) throw new Error(`missing or unsupported image ${value}`)
    return image(bytes, extension)
  }

  function href(value) {
    if (!cleanURL(value)) return undefined
    if (workedLinks.has(value)) return sitePath(value.slice(manual.length))
    if (/^[A-Za-z][A-Za-z0-9+.-]*:/.test(value)) {
      return /^(https?:\/\/|mailto:)/i.test(value) ? value : undefined
    }
    if (value.startsWith('#')) return value
    const location = new URL(sitePath(`${slug}/`), localOrigin)
    if (value.startsWith('/')) {
      value = value.startsWith(base) ? value : sitePath(value)
    } else {
      const [relative] = value.split(/[?#]/, 1)
      const target = path.posix.normalize(decodeURIComponent(relative))
      if (files.has(`${prefix}/${target}`)) {
        return sitePath(bundlesURL + target) + value.slice(relative.length)
      }
    }
    const url = new URL(value, location)
    return url.origin === localOrigin && url.pathname.startsWith(base)
      ? url.pathname + url.search + url.hash : undefined
  }

  return { image, relativeImage, href }
}

async function markdownCell(value, media, dropTitle = false) {
  const tree = markdown.parse(value)
  if (dropTitle) tree.children.shift()
  const images = []
  const imageReferences = new Set()
  visit(tree, 'imageReference', ({ identifier }) => imageReferences.add(identifier))
  visit(tree, ['html', 'link', 'image', 'definition'], (node, index, parent) => {
    if (node.type === 'html') {
      // Preserve Markdown block boundaries when escaping authored HTML.
      if (['root', 'blockquote', 'listItem'].includes(parent.type)) {
        parent.children[index] = { type: 'paragraph', children: [{ type: 'text', value: node.value }] }
      } else {
        node.type = 'text'
      }
    } else if (node.type === 'image' || (node.type === 'definition' && imageReferences.has(node.identifier))) {
      images.push(node)
    } else {
      node.url = media.href(node.url) ?? '#'
    }
  })
  for (const node of images) node.url = (await media.relativeImage(node.url)).src
  return markdown.stringify(tree).trim()
}

async function richHTML(value, media) {
  const tree = safeHTML.runSync(safeHTML.parse(value))
  const images = []
  let hasTable = false
  visit(tree, 'element', (node) => {
    if (node.tagName === 'a') node.properties.href = media.href(node.properties.href)
    if (node.tagName === 'img') images.push(node)
    if (node.tagName === 'td' || node.tagName === 'th') {
      visit(node, 'text', ({ value }) => { hasTable ||= !!value.trim() })
    }
  })
  for (const { properties } of images) {
    Object.assign(properties, await media.relativeImage(properties.src))
    if (!properties.alt?.trim()) throw new Error('HTML output image is missing alternate text')
    properties.loading = 'lazy'
  }
  const content = safeHTML.stringify(tree).trim()
  const kinds = [...(hasTable ? ['table'] : []), ...(images.length ? ['image'] : [])]
  if (!kinds.length && tree.children.some((node) => node.type === 'text' && node.value.trim()
    || node.type === 'element' && node.children.length)) kinds.push('text')
  return { content: kinds.length ? htmlBlock(content) : '', kinds }
}

function timeSeriesOutput(bundle, entry) {
  const { time_series: series } = bundle.manifest
  const url = sitePath(`downloads/${bundle.prefix}/`)
  const { title, time_unit: timeUnit } = entry.run_profile.time_series
  const stills = series.stills.map(({ index, path }) => {
    const label = `Physical time ${series.times[index]} ${timeUnit}`
    return `<figure><img src="${url}${path}" width="640" height="480" loading="lazy" alt="${escapeHTML(`${title}, ${label}`)}"><figcaption>${escapeHTML(label)}</figcaption></figure>`
  })
  return htmlBlock(`<section class="notebook-time-series">`
    + `<figure><video controls preload="metadata" playsinline aria-label="${escapeHTML(title)}" poster="${url}${series.stills[0].path}">`
    + `<source src="${url}${series.video}" type="video/webm"></video>`
    + '<figcaption>Use the playback slider to inspect the physical time shown in each frame.</figcaption></figure>'
    + `<div class="notebook-time-states">${stills.join('')}</div>`
    + `<p><a href="${url}${series.video}">Download animation</a> · <a href="${url}${series.pvd}">PVD series index</a> · <a href="${url}bundle.zip">Bundle with all VTK snapshots</a></p></section>`)
}

async function codeOutput(output, cell, media, bundle, entry) {
  const kinds = new Set()
  const parts = []
  const add = (kind, content) => {
    kinds.add(kind)
    parts.push(content)
  }
  if (output.output_type === 'error') throw new Error('contains an execution error')
  if (output.output_type === 'stream') {
    const value = notebookText(output.text)
    if (value.trim()) add('text', htmlBlock(`<pre>${escapeHTML(value)}</pre>`))
  } else if (['display_data', 'execute_result'].includes(output.output_type)) {
    const data = output.data
    if (Object.hasOwn(data, timeSeriesMime)) {
      add('time_series', timeSeriesOutput(bundle, entry))
      return { kinds, parts }
    }
    const mime = ['image/png', 'image/svg+xml'].find((type) => Object.hasOwn(data, type))
    if (mime) {
      const value = notebookText(data[mime])
      const svg = mime === 'image/svg+xml'
      const bytes = svg ? Buffer.from(value) : Buffer.from(value, 'base64')
      const { src, width, height } = await media.image(bytes, svg ? '.svg' : '.png')
      const { alt, caption } = output.metadata?.[mime] ?? {}
      const label = typeof alt === 'string' && alt.trim() ? alt : `Figure from cell ${cell}`
      const legend = typeof caption === 'string' && caption.trim()
        ? `<figcaption>${escapeHTML(caption)}</figcaption>` : ''
      add('image', htmlBlock(`<figure><img src="${src}" width="${width}" height="${height}" loading="lazy" alt="${escapeHTML(label)}">${legend}</figure>`))
    }
    if (Object.hasOwn(data, 'text/html')) {
      const rendered = await richHTML(notebookText(data['text/html']), media)
      if (rendered.content) parts.push(rendered.content)
      for (const kind of rendered.kinds) kinds.add(kind)
    }
    if (Object.hasOwn(data, 'text/latex')) {
      const value = notebookText(data['text/latex']).trim()
        .replace(/^\$\$([\s\S]*)\$\$$|^\$([^$]*)\$$|^\\\[([\s\S]*)\\\]$/, '$1$2$3')
      if (value.trim()) add('math', htmlBlock(katex.renderToString(value, { displayMode: true, trust: false })))
    }
    if (Object.hasOwn(data, 'text/markdown')) {
      const value = await markdownCell(notebookText(data['text/markdown']), media)
      if (value) add('text', value)
    }
    if (Object.hasOwn(data, 'text/plain')) {
      const value = notebookText(data['text/plain'])
      if (value.trim()) {
        // A MIME bundle can include a plain-text fallback for a richer representation.
        if (!kinds.size) parts.push(htmlBlock(`<pre>${escapeHTML(value)}</pre>`))
        kinds.add('text')
      }
    }
  } else {
    throw new Error(`unsupported output type ${output.output_type}`)
  }
  return { kinds, parts }
}

export async function renderNotebookChapter(entry, bundle, repository, slug, notes) {
  const files = downloadFiles(bundle)
  const media = chapterMedia(entry, bundle, repository, slug, files)
  const { manifest, notebook, prefix, sourcePath, notebookPath } = bundle
  const url = sitePath(`downloads/${prefix}/`)
  const downloads = [
    '<div class="notebook-downloads">',
    `[Python source](${url}${sourcePath}) · [View rendered notebook](#rendered-notebook) · [Download executed notebook (.ipynb)](${url}${notebookPath}) · [Complete bundle (ZIP)](${url}bundle.zip) · [Execution manifest](${url}manifest.json)`,
    `Recorded profile: **${manifest.execution.profile}**. Run from the extracted bundle directory.`,
    ...(manifest.execution.mpi
      ? [`Execution used **${manifest.execution.mpi.ranks} MPI ranks**. The notebook runs the source once and shows the rank-zero result.`]
      : []),
    codeBlock(entry.run_profile.command, 'sh'),
    '</div>',
  ].join('\n\n')
  const sections = []
  const outputs = []
  for (const [index, cell] of notebook.cells.entries()) {
    try {
      const parts = []
      const kinds = new Set()
      if (cell.cell_type === 'markdown') {
        parts.push(await markdownCell(cell.source, media, index === 0))
        if (index === 0) parts.push(downloads)
      } else {
        parts.push(codeBlock(cell.source, 'python'))
        for (const output of cell.outputs) {
          const rendered = await codeOutput(output, cell.id, media, bundle, entry)
          for (const kind of rendered.kinds) kinds.add(kind)
          parts.push(...rendered.parts)
        }
      }
      if (kinds.size) outputs.push({ cell: cell.id, kinds: [...kinds].sort() })
      const id = index === 1 ? 'rendered-notebook' : `notebook-${cell.id}`
      if (index === 1) parts.unshift(`<span id="notebook-${cell.id}"></span>`)
      sections.push([`<div id="${id}" class="notebook-cell" data-notebook-cell="${cell.id}">`,
        ...parts, '</div>'].join('\n\n'))
    } catch (error) {
      throw new Error(`${entry.id} cell ${cell.id}: ${error.message}`, { cause: error })
    }
  }

  for (const { cell, kind } of entry.expected_outputs) {
    if (!outputs.some((output) => output.cell === cell && output.kinds.includes(kind))) {
      throw new Error(`${entry.id}: missing ${kind} output in cell ${cell}`)
    }
  }
  const declared = manifest.outputs?.map(({ cell, kinds }) => ({ cell, kinds: [...kinds].sort() }))
  if (!isDeepStrictEqual(declared, outputs)) {
    throw new Error(`${entry.id}: manifest output cells and kinds do not match rendered outputs`)
  }
  if (notes) sections.push(await markdownCell(notes, media))
  return { body: sections.join('\n\n'), files }
}
