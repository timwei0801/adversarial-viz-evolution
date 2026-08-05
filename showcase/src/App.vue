<script setup>
import AppNav from './components/AppNav.vue'
import AppFooter from './components/AppFooter.vue'
import { route, activeScreen } from './router.js'
</script>

<template>
  <AppNav />
  <main class="mt-14 max-w-content mx-auto px-container-padding py-section-gap">
    <Transition name="page" mode="out-in">
      <component :is="activeScreen().component" :key="route.hash" />
    </Transition>
  </main>
  <AppFooter />
</template>
