const value = process.env.PY_DEALII_BASE ?? '/py-dealii/'

if (!/^\/(?:[A-Za-z0-9_-]+(?:\/[A-Za-z0-9_-]+)*\/?)?$/.test(value)) {
  throw new Error('PY_DEALII_BASE must be an absolute URL path, such as /py-dealii/.')
}

export const base = value.endsWith('/') ? value : value + '/'
export const github = 'https://github.com/dealii/py-dealii'

export function sitePath(slug = '') {
  return base + slug.replace(/^\//, '')
}
