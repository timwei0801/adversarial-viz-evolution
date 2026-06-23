<script setup>
import { computed } from 'vue'
import { screens, route, go } from '../router.js'

// Full-width slate strip at the end of a screen, with a "NEXT" link.
defineProps({
  accent: { type: String, default: 'accent-method' },
})

const next = computed(() => {
  const i = screens.findIndex((s) => s.hash === route.hash)
  return i >= 0 && i < screens.length - 1 ? screens[i + 1] : null
})
</script>

<template>
  <div class="bg-primary text-white rounded-xl py-5 px-6 mt-section-gap">
    <div class="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
      <div class="font-headline-md text-headline-md text-white flex-1">
        <span :class="`text-${accent}`" class="font-bold">核心發現：</span>
        <slot />
      </div>
      <button
        v-if="next"
        @click="go(next.hash)"
        class="flex items-center gap-2 text-white/70 hover:text-white transition-colors whitespace-nowrap"
      >
        <span class="text-body-sm font-bold">NEXT: {{ next.zh }}</span>
        <span class="material-symbols-outlined">arrow_forward</span>
      </button>
    </div>
  </div>
</template>
