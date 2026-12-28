// Settings for `npm run preview`. `vitepress preview` ignores --host and listens on every
// network interface, so the preview uses Vite directly and stays on this PC.
export default {
  appType: 'mpa',
  build: { outDir: '.vitepress/dist' },
  preview: { host: '127.0.0.1', port: 8791, strictPort: true }
}
