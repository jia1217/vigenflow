// The pages in docs/ are written to work on GitHub. This maps their links so they also work on the site.
import fs from 'node:fs'
import path from 'node:path'
import type MarkdownIt from 'markdown-it'

const DOCS = path.resolve(import.meta.dirname ?? path.dirname(new URL(import.meta.url).pathname), '..')
const ASSETS = path.join(DOCS, '../assets')
const GITHUB = 'https://github.com/jia1217/vigenflow/blob/main/'

// Pages that stay on GitHub only: old, or for maintainers.
export const githubOnly = ['README_src.md', 'installation.md', 'npu_runner.md', 'openwebui.md', 'updated_logs.md']

// README sections that have a page here.
const readme: Record<string, string> = {
  '': 'index.md',
  '-supported-models': 'models.md',
  '-getting-started': 'get-started.md',
  '-install-the-npu-driver-one-time': 'get-started.md#install-the-npu-driver',
  '2-download-a-model-and-start-vigenflow': 'get-started.md#download-a-model-and-start-vigenflow',
}
const readmeZh: Record<string, string> = {
  '': 'zh/index.md',
  '-supported-models': 'zh/models.md',
  '-getting-started': 'zh/get-started.md',
  '-install-the-npu-driver-one-time': 'zh/get-started.md#安装-npu-驱动',
  '2-download-a-model-and-start-vigenflow': 'zh/get-started.md#下载模型并启动-vigenflow',
}

// Full-size images and videos that a page links to. They are served from /media/.
const media = new Set<string>()

// GitHub's heading IDs, so that one #link works in both places.
export const slugify = (s: string) =>
  s.trim().toLowerCase().replace(/[^\p{L}\p{N}\p{M}\s_-]/gu, '').replace(/\s/g, '-')

function mapHref(href: string, page: string, base: string, html: boolean): string {
  if (/^([a-z]+:|\/|#)/i.test(href)) return href
  const [file, hash = ''] = href.split('#')
  const from = path.posix.dirname(page)
  let target = path.posix.normalize(path.posix.join(from, file))
  let anchor = hash
  const zh = page.startsWith('zh/')
  if (target === '../README.md') {
    const sections = zh ? readmeZh : readme
    if (!(hash in sections)) throw new Error(`${page}: README section #${hash} has no page on the site`)
    ;[target, anchor = ''] = sections[hash].split('#')
  } else if (target.startsWith('../assets/')) {
    const name = target.slice('../assets/'.length)
    media.add(name)
    return `${html ? base : '/'}media/${name}`
  } else if (target.startsWith('../')) {
    return GITHUB + target.slice(3) + (hash && `#${hash}`)
  } else if (githubOnly.includes(target)) {
    return `${GITHUB}docs/${target}` + (hash && `#${hash}`)
  } else if (zh && target.startsWith('examples/')) {
    target = `zh/${target}` // the Chinese site has every example page, see zh/examples/
  }
  let rel = path.posix.relative(from, target)
  if (html) rel = rel.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '.html')
  return (rel.startsWith('.') ? rel : `./${rel}`) + (anchor && `#${anchor}`)
}

export function siteLinks(md: MarkdownIt, base: string) {
  md.core.ruler.push('site_links', (state) => {
    const page = state.env.relativePath as string | undefined
    if (!page) return
    const visit = (tokens: typeof state.tokens) => {
      for (const t of tokens) {
        if (t.type === 'link_open') t.attrSet('href', mapHref(t.attrGet('href')!, page, base, false))
        else if (t.type === 'html_block' || t.type === 'html_inline')
          t.content = t.content.replace(/(<a\s[^>]*?href=")([^"]+)"/g, (_, a, h) => `${a}${mapHref(h, page, base, true)}"`)
        if (t.children) visit(t.children)
      }
    }
    visit(state.tokens)
  })
}

export function copyMedia(outDir: string) {
  for (const name of media) {
    const to = path.join(outDir, 'media', name)
    fs.mkdirSync(path.dirname(to), { recursive: true })
    fs.copyFileSync(path.join(ASSETS, name), to)
  }
}

const types: Record<string, string> = {
  '.jpg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp', '.mp4': 'video/mp4',
}

export const serveMedia = {
  name: 'serve-media',
  configureServer(server: any) {
    server.middlewares.use((req: any, res: any, next: () => void) => {
      const at = (req.url ?? '').split('?')[0].match(/\/media\/(.+)$/)
      const file = at && path.join(ASSETS, decodeURIComponent(at[1]))
      if (!file || !file.startsWith(ASSETS + path.sep) || !fs.existsSync(file)) return next()
      res.setHeader('Content-Type', types[path.extname(file)] ?? 'application/octet-stream')
      fs.createReadStream(file).pipe(res)
    })
  },
}
