<script setup lang="ts">
// Home page picture. hero.svg and flow.json are drawn by a script; the pictures are in public/hero/.
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import svg from './hero.svg?raw'
import flow from './flow.json'

const html = svg.replace(/href="(\w+\.(?:webp|png))"/g, (_, f) => `href="${withBase('/hero/' + f)}"`)
const PLAY = 63_000 // two rounds of the three pictures, then the picture rests
const lines = flow.streams as [number, number[]][] // tiles on the line; x, y, angle, size at 97 places
const box = ref<HTMLElement>()
let seen: IntersectionObserver | undefined
let timer: ReturnType<typeof setTimeout> | undefined
let frame = 0
let played = 0 // ms the tiles have moved
let last = 0

// A rounded square, turned along its line.
function tile(x: number, y: number, angle: number, size: number) {
  const c = (Math.cos(angle) * size) / 2
  const s = (Math.sin(angle) * size) / 2
  const p = [[x - c + s, y - s - c], [x + c + s, y + s - c], [x + c - s, y + s + c], [x - c - s, y - s + c]]
  let d = ''
  for (let k = 0; k < 4; k++) {
    const [bx, by] = p[k], [ax, ay] = p[(k + 3) % 4], [cx, cy] = p[(k + 1) % 4]
    d += `${k ? 'L' : 'M'}${(bx + (ax - bx) * 0.22).toFixed(2)} ${(by + (ay - by) * 0.22).toFixed(2)}Q${bx.toFixed(2)} ${by.toFixed(2)} ${(bx + (cx - bx) * 0.22).toFixed(2)} ${(by + (cy - by) * 0.22).toFixed(2)}`
  }
  return d + 'Z'
}

// Move every tile along its line. All tiles are one path, which keeps the page light.
function move(now: number) {
  frame = requestAnimationFrame(move)
  played += Math.min(now - last, 100)
  last = now
  const step = played / 1000 / flow.slot
  let d = ''
  lines.forEach(([n, at], j) => {
    for (let k = 0; k < n; k++) {
      const t = (((k + j / 3 + step) / n) % 1) * 96
      const i = Math.floor(t) * 4
      const v = (m: number) => at[i + m] + (at[i + 4 + m] - at[i + m]) * (t % 1)
      d += tile(v(0), v(1), v(2), v(3))
    }
  })
  box.value?.querySelector('.tiles')?.setAttribute('d', d)
}

function run(on: boolean) {
  clearTimeout(timer)
  cancelAnimationFrame(frame)
  box.value?.firstElementChild?.classList.toggle('off', !on)
  if (!on) return
  timer = setTimeout(() => run(false), PLAY)
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
  last = performance.now()
  frame = requestAnimationFrame(move)
}
onMounted(() => {
  // Play only while the picture is on screen.
  seen = new IntersectionObserver(([e]) => run(e.isIntersecting))
  if (box.value) seen.observe(box.value)
})
onBeforeUnmount(() => {
  seen?.disconnect()
  clearTimeout(timer)
  cancelAnimationFrame(frame)
})
</script>

<template><div ref="box" class="image-src hero-box" @pointerenter="run(true)" v-html="html" /></template>
