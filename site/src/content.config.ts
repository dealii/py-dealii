import { defineCollection } from 'astro:content'
import { docsLoader } from '@astrojs/starlight/loaders'
import { docsSchema } from '@astrojs/starlight/schema'
import { withGuides } from '../scripts/guides.mjs'

export const collections = {
  docs: defineCollection({ loader: withGuides(docsLoader()), schema: docsSchema() }),
}
