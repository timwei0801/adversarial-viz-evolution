<script setup>
import { useI18n } from '../i18n.js'
const { t } = useI18n()
defineProps({
  id: { type: String, required: true },
  accent: { type: String, default: 'var(--c-motiv)' },
})
</script>

<template>
  <section :id="id" :style="{ '--accent': accent }">
    <div class="wrap">
      <span class="kicker">{{ t(`nav.${id}`) }}</span>
      <div class="stub">
        <h2>{{ t(`stub.${id}.title`) }}</h2>
        <p class="desc">{{ t(`stub.${id}.desc`) }}</p>
        <span class="soon">⚙ {{ t('stub.comingSoon') }}</span>
      </div>
    </div>
  </section>
</template>
