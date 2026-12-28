import { defineConfig } from 'vitepress'
import models from '../data/models.json' with { type: 'json' }
import { copyMedia, githubOnly, serveMedia, siteLinks, slugify } from './links.mts'

// GitHub Pages serves the site from /vigenflow/; the local preview uses /.
const base = process.env.DOCS_BASE ?? '/'

// Two tasks can share a page, such as Ideogram and Ideogram Edit.
const seen = new Set<string>()
const modelPages = (group: { name: string; page: string }[]) =>
  group
    .filter((m) => !seen.has(m.page) && seen.add(m.page))
    .map((m) => ({ text: m.name, link: `/examples/${m.page}` }))

export default defineConfig({
  base,
  lang: 'en-US',
  title: 'VigenFlow',
  description: 'Create, edit and upscale images, and make short videos, on an AMD Ryzen AI NPU.',
  head: [['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}favicon.svg` }]],
  srcExclude: githubOnly,
  ignoreDeadLinks: 'localhostLinks',
  markdown: {
    anchor: { slugify },
    toc: { slugify } as any,
    config: (md) => siteLinks(md as any, base),
  },
  vite: {
    plugins: [serveMedia],
    server: { fs: { allow: ['..'] } },
  },
  buildEnd: (site) => copyMedia(site.outDir),
  themeConfig: {
    logo: { light: '/logo.svg', dark: '/logo-dark.svg', alt: 'VigenFlow' },
    siteTitle: false, // the logo has the name in it
    nav: [
      { text: 'Get started', link: '/get-started', activeMatch: '^/(get-started|quick-install|docker|studio|upgrading)' },
      { text: 'Models', link: '/models', activeMatch: '^/(models|gallery|benchmark|performance|examples/)' },
      { text: 'Troubleshooting', link: '/troubleshooting' },
      { text: 'v0.2.4', link: 'https://github.com/jia1217/vigenflow/releases/tag/v0.2.4' },
    ],
    sidebar: [
      {
        text: 'Get started',
        items: [
          { text: 'Install and first image', link: '/get-started' },
          { text: 'Quick install', link: '/quick-install' },
          { text: 'Docker and Podman', link: '/docker' },
          { text: 'Use Studio', link: '/studio' },
          { text: 'Upgrade', link: '/upgrading' },
        ],
      },
      {
        text: 'Models',
        items: [
          { text: 'Compare models', link: '/models' },
          { text: 'Gallery', link: '/gallery' },
          { text: 'Text to image', collapsed: true, items: modelPages(models.image) },
          { text: 'Editing and upscaling', collapsed: true, items: modelPages(models.edit) },
          { text: 'Video', collapsed: true, items: modelPages(models.video) },
          { text: 'Benchmarks', link: '/benchmark' },
          { text: 'How we measure', link: '/performance' },
        ],
      },
      { text: 'Help', items: [{ text: 'Troubleshooting', link: '/troubleshooting' }] },
    ],
    outline: [2, 3],
    search: { provider: 'local' },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/jia1217/vigenflow' },
      { icon: 'discord', link: 'https://discord.gg/87DnMjsccu' },
    ],
    editLink: { pattern: 'https://github.com/jia1217/vigenflow/edit/main/docs/:path', text: 'Edit this page on GitHub' },
    footer: { message: 'Source code under the Apache License 2.0. Model weights have their own licenses.' },
  },
})
