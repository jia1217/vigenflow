import { defineConfig } from 'vitepress'
import models from '../data/models.json' with { type: 'json' }
import { en, searchZh, themeZh, tokenize, zh } from './text.mts'
import { copyMedia, githubOnly, serveMedia, siteLinks, slugify } from './links.mts'

// GitHub Pages serves the site from /vigenflow/; the local preview uses /.
const base = process.env.DOCS_BASE ?? '/'

// Two tasks can share a page, such as Ideogram and Ideogram Edit.
function modelPages(prefix: string) {
  const seen = new Set<string>()
  return (group: { name: string; page: string }[]) =>
    group
      .filter((m) => !seen.has(m.page) && seen.add(m.page))
      .map((m) => ({ text: m.name, link: `${prefix}/examples/${m.page}` }))
}

// The menus are the same in both languages; only the words and the /zh prefix differ.
function menus(prefix: string, t: typeof en) {
  const pages = modelPages(prefix)
  return {
    nav: [
      { text: t.getStarted, link: `${prefix}/get-started`, activeMatch: `^${prefix}/(get-started|quick-install|docker|studio|upgrading)` },
      { text: t.models, link: `${prefix}/models`, activeMatch: `^${prefix}/(models|gallery|benchmark|performance|examples/)` },
      { text: t.develop, link: `${prefix}/develop` },
      { text: t.troubleshooting, link: `${prefix}/troubleshooting` },
      { text: 'v0.2.5', link: 'https://github.com/jia1217/vigenflow/releases/tag/v0.2.5' },
    ],
    sidebar: [
      {
        text: t.getStarted,
        items: [
          { text: t.install, link: `${prefix}/get-started` },
          { text: t.quickInstall, link: `${prefix}/quick-install` },
          { text: t.docker, link: `${prefix}/docker` },
          { text: t.studio, link: `${prefix}/studio` },
          { text: t.upgrade, link: `${prefix}/upgrading` },
        ],
      },
      {
        text: t.models,
        items: [
          { text: t.compare, link: `${prefix}/models` },
          { text: t.gallery, link: `${prefix}/gallery` },
          { text: t.image, collapsed: true, items: pages(models.image) },
          { text: t.edit, collapsed: true, items: pages(models.edit) },
          { text: t.video, collapsed: true, items: pages(models.video) },
          { text: t.benchmarks, link: `${prefix}/benchmark` },
          { text: t.performance, link: `${prefix}/performance` },
        ],
      },
      { text: t.develop, items: [{ text: t.buildOn, link: `${prefix}/develop` }] },
      { text: t.help, items: [{ text: t.troubleshooting, link: `${prefix}/troubleshooting` }] },
    ],
  }
}

export default defineConfig({
  base,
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
    outline: [2, 3],
    search: {
      provider: 'local',
      options: {
        locales: { zh: { translations: searchZh } },
        miniSearch: { options: { tokenize } },
      },
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/jia1217/vigenflow' },
      { icon: 'discord', link: 'https://discord.gg/87DnMjsccu' },
    ],
  },
  locales: {
    root: {
      label: 'English',
      lang: 'en-US',
      themeConfig: {
        ...menus('', en),
        editLink: { pattern: 'https://github.com/jia1217/vigenflow/edit/main/docs/:path', text: 'Edit this page on GitHub' },
        footer: { message: 'Source code under the Apache License 2.0. Model weights have their own licenses.' },
      },
    },
    zh: {
      label: '简体中文',
      lang: 'zh-CN',
      description: '在 AMD Ryzen AI NPU 上生成、编辑和放大图像，制作短视频。',
      themeConfig: { ...menus('/zh', zh), ...themeZh },
    },
  },
})
