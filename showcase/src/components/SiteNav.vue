<script setup>
import { onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from '../i18n.js'

const { state, toggleLang, t } = useI18n()

const sections = [
  'hero', 'hook', 'gallery', 'armsrace',
  'ceiling', 'breakthrough', 'phase2', 'bug',
]
const active = ref('hero')
let observer

onMounted(() => {
  observer = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) active.value = e.target.id
      }
    },
    { rootMargin: '-45% 0px -50% 0px', threshold: 0 },
  )
  sections.forEach((id) => {
    const el = document.getElementById(id)
    if (el) observer.observe(el)
  })
})
onUnmounted(() => observer && observer.disconnect())
</script>

<template>
  <nav class="nav">
    <div class="wrap nav-inner">
      <div class="brand">
        ADVIZ
        <small>{{ t('site.subtitle') }}</small>
      </div>
      <div class="nav-links">
        <a
          v-for="id in sections"
          :key="id"
          :href="`#${id}`"
          :class="{ active: active === id }"
          >{{ t(`nav.${id}`) }}</a
        >
      </div>
      <button class="lang-btn" @click="toggleLang">
        {{ state.lang === 'zh' ? 'EN' : '中' }}
      </button>
    </div>
  </nav>
</template>
