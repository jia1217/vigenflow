<script setup lang="ts">
import { useData } from 'vitepress'
const { frontmatter } = useData()
</script>

<!-- Download links under the home page buttons, from "downloads" in index.md. -->
<template>
  <p v-if="frontmatter.downloads" class="downloads">
    <a v-for="d in frontmatter.downloads" :key="d.link" :href="d.link">{{ d.text }}</a>
  </p>
</template>
