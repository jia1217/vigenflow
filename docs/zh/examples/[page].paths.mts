// Gives the Chinese site a page for every English example page, so that the menus stay Chinese
// and the language switch works. A Chinese file zh/examples/<page>.md takes its place.
import fs from 'node:fs'
import path from 'node:path'

const here = import.meta.dirname ?? path.dirname(new URL(import.meta.url).pathname)
const english = path.resolve(here, '../../examples')
const note = '::: info 本页为英文\n本页只有英文版。菜单和其他页面都有中文版。\n:::'

export default {
  watch: ['../../examples/*.md'],
  paths: () =>
    fs
      .readdirSync(english)
      .filter((f) => f.endsWith('.md') && !fs.existsSync(path.join(here, f)))
      .map((f) => ({
        params: { page: f.slice(0, -3) },
        content: fs
          .readFileSync(path.join(english, f), 'utf8')
          .replaceAll('../../', '../../../')
          .replace(/^# .*$/m, (title) => `${title}\n\n${note}`),
      })),
}
