<script setup>
// Honesty caveat / 但書 — accent left border, off-white background. Content via slot.
defineProps({
  accent: { type: String, default: 'accent-phase2' },
  labelZh: { type: String, default: '但書' },
  labelEn: { type: String, default: 'Caveat' },
})
</script>

<template>
  <div class="bg-surface-container-low border-l-4 p-4 rounded-r-lg flex items-start gap-3" :class="`border-${accent}`">
    <span class="material-symbols-outlined mt-0.5" :class="`text-${accent}`">priority_high</span>
    <div class="font-body-sm text-on-surface">
      <span class="font-bold">{{ labelZh }}<span class="en"> ({{ labelEn }})</span>：</span>
      <slot />
    </div>
  </div>
</template>
