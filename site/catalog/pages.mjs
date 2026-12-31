import { github, sitePath } from '../scripts/site-base.mjs'
import { guideCatalog } from '../scripts/guide-catalog.mjs'

export const catalogLandings = [
  { collection: 'tutorial', slug: 'tutorials', title: 'Tutorials',
    description: 'Browse the numbered deal.II tutorials, topics and reading prerequisites.' },
  { collection: 'gallery', slug: 'code-gallery', title: 'Code Gallery',
    description: 'Browse contributed deal.II projects, topics and reading prerequisites.' },
]

const collections = new Map(catalogLandings.map((landing) => [landing.collection, landing]))
const statusText = { planned: 'Planned', implemented: 'Runnable Python source', published: 'Published Python port' }

function escapeMarkdown(value) {
  return value.replace(/[\\`*_\[\]<>|&]/g, '\\$&')
}

function link(label, url) {
  return `[${escapeMarkdown(label)}](${url})`
}

export function chapterPath(entry) {
  return `${collections.get(entry.collection).slug}/${entry.slug}`
}

function label(entry) {
  if (entry.collection !== 'tutorial') return entry.title
  const startsWithStep = new RegExp(`^step[ -]+${entry.id.slice(5)}\\b`, 'i')
  return startsWithStep.test(entry.title) ? entry.title : `${entry.id} · ${entry.title}`
}

function readingURL(entry) {
  return sitePath(`${collections.get(entry.collection).slug}/#reading-${entry.slug}`)
}

function readingLink(entry) {
  return link(label(entry), readingURL(entry))
}

function originals(entry) {
  const { upstream } = entry
  const description = entry.collection === 'tutorial' ? 'Original C++ tutorial' : 'Original Code Gallery entry'
  return [
    link(description, upstream.documentation),
    link('Pinned source', upstream.source),
    ...(upstream.program ? [link('Original C++ source', upstream.program)] : []),
  ].join(' · ') + ` · ${attribution(entry)}`
}

function attribution({ upstream }) {
  const credit = `Original authors: ${upstream.authors.map(escapeMarkdown).join(', ')}.`
  return [
    link('Upstream license', upstream.license),
    ...(upstream.citation ? [link('Citation', upstream.citation)] : []),
  ].join(' · ') + `\n\n${credit}` +
    (upstream.data_credit ? ' ' + escapeMarkdown(upstream.data_credit) : '')
}

function entryLink(entry) {
  const href = entry.status === 'published' ? sitePath(chapterPath(entry) + '/')
    : entry.status === 'implemented' ? `${github}/blob/main/${entry.python}`
    : entry.upstream.documentation
  return link(label(entry), href)
}

function browseEntry(entry) {
  return `- ${entryLink(entry)} · ${statusText[entry.status]}` +
    ` · ${link('Reading links for ' + (entry.collection === 'tutorial' ? entry.id : entry.title), readingURL(entry))}`
}

function reading(sources, text) {
  return `**${text}** ${sources.length > 0 ? sources.map(readingLink).join(', ') : 'None.'}`
}

function catalogGraph(entries) {
  const byId = new Map(entries.map((entry) => [entry.id, entry]))
  const followUps = new Map(entries.map((entry) => [entry.id, []]))
  for (const entry of entries) {
    for (const id of entry.prerequisites) followUps.get(id).push(entry)
  }
  return new Map(entries.map((entry) => [entry.id, [
    reading(entry.prerequisites.map((id) => byId.get(id)), 'Read before this entry'),
    reading(entry.followups?.map((id) => byId.get(id)) ?? followUps.get(entry.id), 'Read after this entry'),
  ]]))
}

function landingPage(landing, entries, graph, guides) {
  const topics = new Map()
  for (const entry of entries) {
    if (!topics.has(entry.topic)) topics.set(entry.topic, [])
    topics.get(entry.topic).push(entry)
  }

  return [
    landing.collection === 'tutorial'
      ? guides.filter(({ landingLabel, status }) => landingLabel && status !== 'implemented')
        .map(({ landingLabel, route }) => link(landingLabel, sitePath(`${route}/`))).join(' · ')
      : '',
    'Planned entries link to the original deal.II documentation.',
    landing.collection === 'tutorial' ? '## Browse by number' : '## Browse by title',
    entries.map(browseEntry).join('\n'),
    '## Browse by topic',
    ...[...topics.keys()].sort().flatMap((topic) => [
      `### ${escapeMarkdown(topic)}`,
      topics.get(topic).map(browseEntry).join('\n'),
    ]),
    '## Reading dependency graph',
    'Follow a prerequisite or follow-up to move to that entry in the graph.',
    ...entries.flatMap((entry) => [
      `<a id="reading-${entry.slug}"></a>`,
      `### ${entryLink(entry)}`,
      `**${statusText[entry.status]}**`,
      entry.description ? escapeMarkdown(entry.description) : '',
      originals(entry),
      ...graph.get(entry.id),
    ]),
  ].filter(Boolean).join('\n\n')
}

export function catalogPages(catalog, guides = guideCatalog()) {
  const entries = catalog.entries
  const graph = catalogGraph(entries)
  const landings = catalogLandings.map((landing) => {
    const group = entries.filter((entry) => entry.collection === landing.collection)
    group.sort(landing.collection === 'tutorial'
      ? (left, right) => Number(left.id.slice(5)) - Number(right.id.slice(5))
      : (left, right) => left.title.localeCompare(right.title, 'en'))
    return { ...landing, body: landingPage(landing, group, graph, guides), tableOfContents: { maxHeadingLevel: 2 } }
  })
  const published = entries.filter((entry) => entry.status === 'published').map((entry) => {
    const related = guides.filter((guide) => guide.status !== 'implemented' && guide.related.some((target) => target.split('#', 1)[0] === entry.id))
      .map((guide) => `- ${link(guide.title, sitePath(`${guide.route}/`))}`)
    const readingLinks = ['## Reading links', ...graph.get(entry.id)]
    if (related.length) readingLinks.push('## Related guides', related.join('\n'))
    return {
      slug: chapterPath(entry),
      entry,
      title: label(entry),
      source: entry.page,
      description: entry.description,
      tableOfContents: false,
      before: originals(entry),
      attribution: attribution(entry),
      after: readingLinks.join('\n\n'),
    }
  })
  return [...landings, ...published]
}
