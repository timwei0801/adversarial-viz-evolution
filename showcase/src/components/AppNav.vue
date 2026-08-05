<script setup>
import { ref } from 'vue'
import { screens, route, go } from '../router.js'
import { state, toggleLang } from '../i18n.js'

const menuOpen = ref(false)
function nav(hash) {
  go(hash)
  menuOpen.value = false
}
</script>

<template>
  <header class="fixed top-0 w-full z-50 bg-surface/90 backdrop-blur border-b border-outline-variant">
    <div class="flex justify-between items-center px-gutter max-w-content mx-auto h-14">
      <button class="font-display text-display font-bold text-primary text-2xl leading-none" @click="nav('overview')">
        ADVIZ
      </button>

      <!-- desktop nav -->
      <nav class="hidden lg:flex gap-6 items-center h-full">
        <a
          v-for="s in screens"
          :key="s.hash"
          href="javascript:void(0)"
          @click="nav(s.hash)"
          class="font-body-sm text-body-sm transition-colors h-full flex items-center"
          :class="
            route.hash === s.hash
              ? 'text-primary font-bold border-b-2 border-primary'
              : 'text-on-surface-variant hover:text-primary'
          "
          >{{ s.zh }}</a
        >
      </nav>

      <div class="flex gap-3 items-center">
        <button
          class="text-[11px] font-bold px-2.5 py-1 rounded-full border border-outline-variant text-on-surface-variant hover:text-primary hover:border-primary transition-colors"
          @click="toggleLang"
        >
          {{ state.lang === 'zh' ? '中' : 'EN' }}
        </button>
        <a href="https://github.com/timwei0801/adversarial-viz-evolution" target="_blank"
           class="material-symbols-outlined text-on-surface-variant cursor-pointer hover:text-primary" title="GitHub">code</a>
        <span class="material-symbols-outlined text-on-surface-variant cursor-pointer hover:text-primary" title="Thesis PDF">description</span>
        <button class="lg:hidden material-symbols-outlined text-on-surface-variant" @click="menuOpen = !menuOpen">
          {{ menuOpen ? 'close' : 'menu' }}
        </button>
      </div>
    </div>

    <!-- mobile dropdown -->
    <nav v-if="menuOpen" class="lg:hidden bg-surface border-t border-outline-variant px-gutter py-2 flex flex-col">
      <a
        v-for="s in screens"
        :key="s.hash"
        href="javascript:void(0)"
        @click="nav(s.hash)"
        class="py-2 font-body-sm text-body-sm"
        :class="route.hash === s.hash ? 'text-primary font-bold' : 'text-on-surface-variant'"
        >{{ s.zh }}</a
      >
    </nav>
  </header>
</template>
