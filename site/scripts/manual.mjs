import { existsSync } from 'node:fs'
import { posix } from 'node:path'
import { catalogLandings } from '../catalog/pages.mjs'
import { readEffectiveCatalog } from '../catalog/validate.mjs'
import { guidePages } from './guide-catalog.mjs'
import { publicationRepository } from './notebook-site.mjs'

const { entries } = readEffectiveCatalog(publicationRepository)
const firstNative = entries.find(({ collection, status }) => collection === 'native' && status === 'published')
const [ports, gallery] = catalogLandings

export const tutorialNavigation = [
  { label: 'Native tutorials', slug: firstNative?.route ?? 'native-tutorials' },
  { label: ports.title, slug: ports.slug },
  { label: 'Guides', slug: 'guides' },
  { label: gallery.title, slug: gallery.slug },
]

export const standaloneGuides = guidePages(
  { entries: entries.filter(({ collection }) => ['tutorial', 'gallery'].includes(collection)) },
  entries.filter(({ collection }) => collection === 'guide'),
)

export const sections = [
  {
    label: 'Start here',
    guides: [
      {
        slug: 'start/notebooks',
        source: 'README.md',
        section: 'Start Jupyter locally',
        description: 'Build the notebook image and run the installed Python examples locally.',
      },
    ],
  },
  {
    label: 'Installation',
    guides: [
      {
        slug: 'installation',
        source: 'docs/installation.md',
        description: 'Use the notebook image or install the compiler and native runtime from source.',
      },
    ],
  },
  ...tutorialNavigation,
  {
    label: 'Python API',
    guides: [
      {
        slug: 'reference/python',
        source: 'docs/reference/python.md',
        description: 'Construct runtime objects and use the public assembly, solve and action APIs.',
      },
    ],
  },
  {
    label: 'UFL compiler and JIT',
    guides: [
      {
        slug: 'reference/ufl',
        source: 'docs/reference/ufl.md',
        description: 'Find the form-lowering, standalone header and JIT entry points and supported forms.',
      },
    ],
  },
  {
    label: 'Numerical verification',
    guides: [
      {
        slug: 'verification/results',
        source: 'docs/development-status.md',
        sections: ['Tested configurations', 'Hyperelastic evidence', 'Measured costs', 'Dimension capabilities'],
        description: 'Review historical configurations, numerical outcomes and measured agreement.',
      },
      {
        slug: 'verification/plan',
        source: 'docs/verification.md',
        description: 'Read the proposed independent checks for each implementation milestone.',
      },
      {
        label: 'Numerical measurements',
        link: 'verification/measurements/',
      },
      ...(existsSync(new URL('../src/pages/verification/dashboard.astro', import.meta.url))
        ? [{ label: 'Test dashboard', link: 'verification/dashboard/' }]
        : []),
    ],
  },
  {
    label: 'Developers',
    guides: [
      {
        slug: 'developers/plan',
        source: 'docs/plan.md',
        description: 'Review design decisions, proposed work and milestone scope.',
      },
      {
        slug: 'developers/contracts',
        source: 'docs/contracts.md',
        description: 'Read the proposed interfaces between UFL, the compiler and the runtime.',
      },
      {
        slug: 'developers/adaptive-contract',
        source: 'docs/adaptive-contract.md',
        description: 'Read the proposed ownership and assembly contract for adaptive examples.',
      },
      {
        slug: 'developers/work-packages',
        source: 'docs/work-packages.md',
        description: 'See the planning baseline and the M6 package responsibilities.',
      },
    ],
  },
]

export const guides = [
  ...sections.flatMap((section) => section.guides ?? []),
  ...standaloneGuides,
].filter(({ source }) => source)

export function guideDownloadFile(guide, source) {
  return `${guide.slug}/${posix.basename(source)}`
}
