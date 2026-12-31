import { defineConfig } from 'astro/config'
import { unified } from '@astrojs/markdown-remark'
import starlight from '@astrojs/starlight'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { linkFromGuide } from './scripts/guides.mjs'
import { guideDownloadFile, guides, sections, tutorialNavigation } from './scripts/manual.mjs'
import { publicationRepository } from './scripts/notebook-site.mjs'
import { notebookDownloads } from './scripts/notebook-downloads.mjs'
import { base, github } from './scripts/site-base.mjs'

const guideDownloads = guides.flatMap((guide) => (guide.downloads ?? []).map((source) => ({
  params: { file: guideDownloadFile(guide, source) },
  props: { url: new URL(`../${source}`, import.meta.url).href, source },
})))

export default defineConfig({
  site: process.env.PY_DEALII_SITE_URL,
  base,
  trailingSlash: 'always',
  devToolbar: { enabled: false },
  vite: {
    // The prerender bundle lives outside the repository source tree.
    define: {
      __PY_DEALII_GUIDE_DOWNLOADS__: JSON.stringify(guideDownloads),
      __PY_DEALII_TUTORIAL_NAVIGATION__: JSON.stringify(tutorialNavigation),
      __PY_DEALII_CATALOG__: JSON.stringify({
        root: publicationRepository,
        loader: new URL('./catalog/validate.mjs', import.meta.url).href,
      }),
    },
  },
  markdown: {
    processor: unified({
      remarkPlugins: [linkFromGuide, remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
  },
  integrations: [
    starlight({
      title: 'py-dealii',
      description: 'Write variational forms in UFL and solve them with deal.II.',
      favicon: '/favicon.svg',
      customCss: [
        '@fontsource-variable/space-grotesk',
        'katex/dist/katex.min.css',
        './src/styles/site.css',
      ],
      components: {
        PageTitle: './src/components/TutorialPageTitle.astro',
        SiteTitle: './src/components/SiteTitle.astro',
        Hero: './src/components/Hero.astro',
        Footer: './src/components/Footer.astro',
      },
      social: [{ icon: 'github', label: 'GitHub', href: github }],
      sidebar: sections.map(({ label, slug, guides }) =>
        slug ? { label, slug } : { label, items: guides.map(({ slug, link, label }) => link ? { label, link: `/${link}` } : { slug }) }),
    }),
    notebookDownloads(),
  ],
})
