import { catalogLandings, chapterPath, readingURL } from './pages.mjs'
import { github, sitePath } from '../scripts/site-base.mjs'

export function tutorialMap(catalog, currentRoute) {
  const chapters = catalog.entries.map((entry) => {
    const { id, collection, title, slug, topic, kind, description, upstream, prerequisites } = entry
    const route = chapterPath(entry)
    const published = entry.status === 'published'
    return {
      id, collection, title, slug, topic, kind, description, prerequisites, route,
      published,
      href: published ? sitePath(route + '/') : upstream.documentation,
      reading: readingURL(entry),
      original: upstream.documentation,
      source: upstream.program ?? upstream.source,
      python: !published && entry.python ? `${github}/blob/main/${entry.python}` : null,
      profile: published ? entry.run_profile?.description : null,
      followUps: [],
    }
  })
  chapters.sort((a, b) => {
    if (a.collection !== b.collection) return a.collection.localeCompare(b.collection, 'en')
    return a.collection === 'tutorial' ? Number(a.id.slice(5)) - Number(b.id.slice(5))
      : a.title.localeCompare(b.title, 'en')
  })

  const byId = new Map(chapters.map((chapter) => [chapter.id, chapter]))
  for (const chapter of chapters) {
    for (const id of chapter.prerequisites) byId.get(id).followUps.push(chapter.id)
  }
  const current = chapters.find((chapter) => chapter.route === currentRoute && chapter.published)
  const activeLanding = catalogLandings.find(({ slug }) => slug === currentRoute)
    ?? catalogLandings.find(({ collection }) => collection === current?.collection)
  return {
    current, chapters, byId,
    collection: activeLanding?.collection,
    landing: activeLanding && sitePath(activeLanding.slug + '/'),
    landingTitle: activeLanding?.title,
  }
}

export function mapTitle(chapter) {
  return chapter.collection === 'tutorial' ? `${chapter.id} · ${chapter.title}` : chapter.title
}

export function originalLabel(chapter) {
  return chapter.collection === 'tutorial' ? 'Original C++ tutorial' : 'Original Code Gallery entry'
}
