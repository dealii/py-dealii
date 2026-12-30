import { defineCollection } from 'astro:content'
import { docsLoader } from '@astrojs/starlight/loaders'
import { docsSchema } from '@astrojs/starlight/schema'
import { withGuides } from '../scripts/guides.mjs'
import { withApiReference } from '../scripts/api-reference.mjs'

export const collections = {
  docs: defineCollection({ loader: withApiReference(withGuides(docsLoader())), schema: docsSchema() }),
}
