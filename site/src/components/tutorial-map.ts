type Entry = {
  id: string
  title: string
  topic: string
  published: boolean
  href: string
  reading: string
  search: string
}

type Chapter = {
  title: string
  documentTitle: string
  body: Element
}

type MapHistory = { tutorialMap?: { pageTop: number; listTop: number } }

const contentSelector = 'main .sl-markdown-content'
const titleSelector = '[data-chapter-title] h1'

class TutorialMap extends HTMLElement {
  connectedCallback() {
    const current = this.dataset.current
    const originalURL = new URL(location.href)
    const landing = new URL(this.dataset.landing!, location.origin)
    const entries = JSON.parse(this.querySelector('script')!.textContent!) as Entry[]
    const byId = new Map(entries.map((entry) => [entry.id, entry]))
    const rows = new Map([...this.querySelectorAll<HTMLLIElement>('[data-entry]')]
      .map((row) => [row.dataset.entry!, row]))
    const summaries = new Map([...this.querySelectorAll<HTMLElement>('[data-summary]')]
      .map((summary) => [summary.dataset.summary!, summary]))
    const details = this.querySelector('details')!
    const input = this.querySelector('input')!
    const topic = this.querySelector('select')!
    const result = this.querySelector<HTMLElement>('[data-results]')!
    const message = this.querySelector<HTMLElement>('[data-chapter-message]')!
    const list = this.querySelector('ul')!
    const title = this.querySelector<HTMLHeadingElement>(titleSelector)!
    const body = document.querySelector<HTMLElement>(contentSelector)!
    const original: Chapter = { title: title.textContent!, documentTitle: document.title, body: body.cloneNode(true) as Element }
    const landingTitle = this.dataset.landingTitle!
    let active = current
    let pending: AbortController | undefined

    function filter() {
      const terms = input.value.toLowerCase().trim().split(/\s+/)
      let matches = 0
      for (const entry of entries) {
        const show = (!topic.value || entry.topic === topic.value)
          && terms.every((term) => entry.search.includes(term))
        rows.get(entry.id)!.hidden = !show
        if (show) matches++
      }
      result.textContent = matches === 1 ? '1 match' : `${matches} matches`
    }

    function selected(id: string | undefined) {
      for (const key of new Set([active, id])) {
        if (!key) continue
        const link = rows.get(key)!.querySelector('a')!
        if (key === id) link.setAttribute('aria-current', 'page')
        else link.removeAttribute('aria-current')
        summaries.get(key)!.hidden = key !== id
      }
      active = id
    }

    function publish(chapter: Chapter) {
      title.textContent = chapter.title
      document.title = chapter.documentTitle
      body.replaceChildren(...chapter.body.cloneNode(true).childNodes)
      message.hidden = true
    }

    async function readChapter(entry: Entry, signal: AbortSignal): Promise<Chapter> {
      const response = await fetch(entry.href, { signal })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const page = new DOMParser().parseFromString(await response.text(), 'text/html')
      const map = page.querySelector('tutorial-map')
      const chapterTitle = map?.querySelector(titleSelector)?.textContent
      const chapterBody = page.querySelector(contentSelector)
      if (map?.getAttribute('data-current') !== entry.id || !chapterTitle || !chapterBody)
        throw new Error('Invalid chapter document')
      // Remove scripts from the static document before adopting its chapter.
      chapterBody.querySelectorAll('script').forEach((script) => script.remove())
      return { title: chapterTitle, documentTitle: page.title, body: chapterBody }
    }

    function restoreScroll(snapshot: MapHistory['tutorialMap'], anchor: string, focus: boolean) {
      if (snapshot) {
        list.scrollTop = snapshot.listTop
        window.scrollTo({ top: snapshot.pageTop, behavior: 'instant' })
        return
      }
      if (anchor && !anchor.startsWith('#reading-')) {
        const target = document.getElementById(anchor.slice(1))
        if (target) {
          target.scrollIntoView()
          return
        }
      }
      if (focus) {
        title.tabIndex = -1
        title.focus({ preventScroll: true })
        if (matchMedia('(max-width: 57.99rem)').matches) {
          const entry = active && byId.get(active)
          const target = entry && !entry.published ? summaries.get(entry.id)! : title
          target.scrollIntoView()
        }
      }
    }

    async function render(entry: Entry | undefined, focus = false, snapshot?: MapHistory['tutorialMap']) {
      const anchor = location.hash
      pending?.abort()
      pending = undefined
      selected(entry?.id)
      if (entry?.id === current) {
        publish(original)
        restoreScroll(snapshot, anchor, focus)
        return
      }
      title.textContent = entry?.title ?? landingTitle
      document.title = `${title.textContent} | py-dealii`
      body.replaceChildren()
      if (!entry?.published) {
        message.hidden = true
        restoreScroll(snapshot, anchor, focus)
        return
      }
      const request = new AbortController()
      pending = request
      message.textContent = 'Loading tutorial…'
      message.hidden = false
      try {
        const chapter = await readChapter(entry, request.signal)
        if (request.signal.aborted) return
        pending = undefined
        publish(chapter)
      } catch {
        if (request.signal.aborted) return
        pending = undefined
        const link = document.createElement('a')
        link.href = entry.href
        link.textContent = 'Open the tutorial directly'
        message.replaceChildren('Could not load this tutorial. ', link)
      }
      restoreScroll(snapshot, anchor, focus)
    }

    function fromURL(url: URL) {
      if (url.pathname === landing.pathname && url.hash.startsWith('#reading-')) {
        return entries.find(({ reading }) => reading === url.hash)
      }
      const legacy = url.searchParams.get('chapter')
      if (legacy && byId.has(legacy)) return byId.get(legacy)
      return entries.find((entry) => entry.published && new URL(entry.href, location.origin).pathname === url.pathname)
    }

    this.addEventListener('click', (event) => {
      if (!(event instanceof MouseEvent) || event.button || event.metaKey || event.ctrlKey
          || event.shiftKey || event.altKey || !(event.target instanceof Element)) return
      const link = event.target.closest<HTMLAnchorElement>('[data-entry] a, a[data-chapter]')
      if (!link) return
      const id = link.dataset.chapter ?? link.closest<HTMLElement>('[data-entry]')!.dataset.entry!
      const entry = byId.get(id)!
      event.preventDefault()
      const url = new URL(entry.published ? entry.href : landing.href, location.origin)
      if (!entry.published) url.hash = entry.reading
      if (url.href !== location.href) {
        history.replaceState({ ...history.state, tutorialMap: { pageTop: scrollY, listTop: list.scrollTop } }, '')
        history.pushState(null, '', url)
      }
      void render(entry, true)
    })

    input.addEventListener('input', filter)
    topic.addEventListener('change', filter)
    window.addEventListener('popstate', (event: PopStateEvent) => {
      const entry = fromURL(new URL(location.href))
      const snapshot = (event.state as MapHistory | null)?.tutorialMap
      if (entry?.id === active && !pending) restoreScroll(snapshot, location.hash, false)
      else void render(entry, false, snapshot)
    })
    this.querySelector<HTMLElement>('.tutorial-map-controls')!.hidden = false
    filter()
    const initial = fromURL(originalURL)
    if (initial?.id !== current) void render(initial)
  }
}

customElements.define('tutorial-map', TutorialMap)
