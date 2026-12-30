type Entry = { id: string; collection: string; search: string }

class TutorialMap extends HTMLElement {
  connectedCallback() {
    const current = this.dataset.current!
    const entries = JSON.parse(this.querySelector('script')!.textContent!) as Entry[]
    const byId = new Map(entries.map((entry) => [entry.id, entry]))
    const rows = new Map([...this.querySelectorAll<HTMLLIElement>('[data-entry]')]
      .map((row) => [row.dataset.entry!, row]))
    const summaries = new Map([...this.querySelectorAll<HTMLElement>('[data-summary]')]
      .map((summary) => [summary.dataset.summary!, summary]))
    const buttons = [...this.querySelectorAll<HTMLButtonElement>('button[data-collection]')]
    const details = this.querySelector('details')!
    const input = this.querySelector('input')!
    const result = this.querySelector<HTMLElement>('[role="status"]')!
    const list = this.querySelector('ul')!
    const titleHome = this.querySelector('[data-title-home]')!
    const chapterTitle = this.querySelector('[data-chapter-title]')!
    const desktop = matchMedia('(min-width: 58rem)')
    let active = current

    function filter() {
      const terms = input.value.toLowerCase().trim().split(/\s+/)
      const collection = byId.get(active)!.collection
      let matches = 0
      for (const { id, collection: group, search } of entries) {
        const show = group === collection && terms.every((term) => search.includes(term))
        rows.get(id)!.hidden = !show
        if (show) matches++
      }
      result.textContent = matches === 1 ? '1 match' : `${matches} matches`
    }

    function show(id: string) {
      const previous = active
      active = id
      if (byId.get(previous)!.collection !== byId.get(active)!.collection) input.value = ''
      for (const button of buttons) {
        button.setAttribute('aria-pressed', String(button.dataset.collection === byId.get(active)!.collection))
      }
      for (const selection of [previous, active]) {
        const row = rows.get(selection)!.querySelector('a')!
        if (selection === active) row.setAttribute('aria-current', active === current ? 'page' : 'true')
        else row.removeAttribute('aria-current')
        summaries.get(selection)!.hidden = selection !== active
      }
      const from = active === current ? chapterTitle : titleHome
      const to = active === current ? titleHome : chapterTitle
      if (from.firstElementChild) to.append(from.firstElementChild)
      filter()
      const row = rows.get(active)!
      if (details.open && !row.hidden) {
        list.scrollTop += row.getBoundingClientRect().top - list.getBoundingClientRect().top
      }
    }

    function restore() {
      const id = new URL(location.href).searchParams.get('chapter') ?? current
      input.value = ''
      show(byId.has(id) ? id : current)
    }

    function select(id: string) {
      if (id === active) return
      const url = new URL(location.href)
      if (id === current) url.searchParams.delete('chapter')
      else url.searchParams.set('chapter', id)
      history.pushState(null, '', url)
      show(id)
    }

    for (const button of buttons) {
      button.addEventListener('click', () => {
        const collection = button.dataset.collection
        const destination = [byId.get(current)!, ...entries].find((entry) => entry.collection === collection)
        if (destination) {
          input.value = ''
          select(destination.id)
          filter()
        }
      })
    }

    this.addEventListener('click', (event) => {
      if (!(event instanceof MouseEvent) || event.button || event.metaKey || event.ctrlKey
          || event.shiftKey || event.altKey || !(event.target instanceof Element)) return
      const anchor = event.target.closest<HTMLAnchorElement>('[data-entry] a, a[data-chapter]')
      if (!anchor) return
      const id = anchor.dataset.chapter ?? anchor.closest<HTMLElement>('[data-entry]')!.dataset.entry!
      event.preventDefault()
      if (anchor.dataset.chapter) input.value = ''
      select(id)
      if (anchor.dataset.chapter) {
        filter()
        const summary = summaries.get(id)!
        const target = summary.querySelector<HTMLElement>('[tabindex="-1"], a')!
        target.focus()
      }
    })

    input.addEventListener('input', filter)
    window.addEventListener('popstate', restore)
    desktop.addEventListener('change', () => { details.open = desktop.matches })
    details.open = desktop.matches
    this.querySelector<HTMLElement>('.tutorial-map-controls')!.hidden = false
    restore()
  }
}

customElements.define('tutorial-map', TutorialMap)
