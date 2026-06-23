<script setup>
// Big number + caption. Used in rows of 3–4.
defineProps({
  value: String,
  captionZh: String,
  captionEn: String,
  accent: { type: String, default: 'accent-method' },
})
</script>

<template>
  <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm relative overflow-hidden">
    <div class="absolute inset-x-0 top-0 h-1" :class="`bg-${accent}`"></div>
    <div class="font-data-lg text-[34px] leading-tight tracking-tight text-primary">{{ value }}</div>
    <div class="font-body-sm text-body-sm text-on-surface-variant mt-2">
      {{ captionZh }}<span v-if="captionEn" class="en text-on-surface/50"> ({{ captionEn }})</span>
    </div>
  </div>
</template>
