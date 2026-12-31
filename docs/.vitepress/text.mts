// Words for the menus in both languages, and the other theme texts in Chinese.
import type { DefaultTheme } from 'vitepress'

export const en = {
  getStarted: 'Get started',
  install: 'Install and first image',
  quickInstall: 'Quick install',
  docker: 'Docker and Podman',
  studio: 'Use Studio',
  upgrade: 'Upgrade',
  models: 'Models',
  compare: 'Compare models',
  gallery: 'Gallery',
  image: 'Text to image',
  edit: 'Editing and upscaling',
  video: 'Video',
  benchmarks: 'Benchmarks',
  performance: 'How we measure',
  develop: 'Develop',
  buildOn: 'Build on VigenFlow',
  help: 'Help',
  troubleshooting: 'Troubleshooting',
}

export const zh: typeof en = {
  getStarted: '快速上手',
  install: '安装和第一张图像',
  quickInstall: '一键安装',
  docker: 'Docker 和 Podman',
  studio: '使用 Studio',
  upgrade: '升级',
  models: '模型',
  compare: '比较模型',
  gallery: '示例图库',
  image: '文生图',
  edit: '编辑和放大',
  video: '视频',
  benchmarks: '基准测试',
  performance: '测试方法',
  develop: '开发',
  buildOn: '基于 VigenFlow 开发',
  help: '帮助',
  troubleshooting: '故障排查',
}

export const themeZh: DefaultTheme.Config = {
  editLink: {
    // The example pages come from the English files.
    pattern: ({ relativePath }) =>
      'https://github.com/jia1217/vigenflow/edit/main/docs/' + relativePath.replace(/^zh\/examples\//, 'examples/'),
    text: '在 GitHub 上编辑此页',
  },
  footer: { message: '源代码使用 Apache License 2.0。模型权重有各自的许可证。' },
  outline: { level: [2, 3], label: '本页内容' },
  docFooter: { prev: '上一页', next: '下一页' },
  langMenuLabel: '切换语言',
  returnToTopLabel: '返回顶部',
  sidebarMenuLabel: '菜单',
  darkModeSwitchLabel: '外观',
  lightModeSwitchTitle: '切换到浅色模式',
  darkModeSwitchTitle: '切换到深色模式',
  skipToContentLabel: '跳到正文',
  notFound: {
    title: '页面不存在',
    quote: '链接可能有误，或页面已经移动。',
    linkLabel: '返回首页',
    linkText: '返回首页',
  },
}

export const searchZh = {
  button: { buttonText: '搜索', buttonAriaLabel: '搜索' },
  modal: {
    displayDetails: '显示详细内容',
    resetButtonTitle: '清除搜索',
    backButtonTitle: '关闭搜索',
    noResultsText: '没有找到结果：',
    footer: {
      selectText: '选择',
      selectKeyAriaLabel: '回车键',
      navigateText: '切换',
      navigateUpKeyAriaLabel: '上箭头',
      navigateDownKeyAriaLabel: '下箭头',
      closeText: '关闭',
      closeKeyAriaLabel: 'Esc 键',
    },
  },
}

// Chinese has no spaces between words, so search uses pairs of characters. Other text is split as usual.
// VitePress copies this function into the page as text: it can't use anything from outside.
export function tokenize(text: string): string[] {
  const out: string[] = []
  for (const word of text.split(/[\n\r\p{Z}\p{P}]+/u))
    for (const part of word.match(/\p{Script=Han}+|[^\p{Script=Han}]+/gu) ?? []) {
      if (!/\p{Script=Han}/u.test(part) || part.length < 3) out.push(part)
      else for (let i = 0; i < part.length - 1; i++) out.push(part.slice(i, i + 2))
    }
  return out
}
