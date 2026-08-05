<script setup>
// Reusable section header: kicker chip (accent) + title + lead.
defineProps({
  kickerZh: String,
  kickerEn: String,
  titleZh: String,
  titleEn: String,
  leadZh: String,
  leadEn: String,
  accent: { type: String, default: 'accent-method' },
})
</script>

<template>
  <section class="space-y-4 max-w-4xl">
    <span
      class="inline-block px-3 py-1 text-white font-kicker text-kicker rounded-full"
      :class="`bg-${accent}`"
    >
      {{ kickerZh }}<span class="en"> ({{ kickerEn }})</span>
    </span>
    <h1 class="font-headline-lg text-headline-lg text-primary">
      {{ titleZh }}<span v-if="titleEn" class="en text-on-surface-variant"> ({{ titleEn }})</span>
    </h1>
    <p v-if="leadZh" class="font-body-lg text-body-lg text-on-surface-variant leading-relaxed">
      {{ leadZh }}<span v-if="leadEn" class="en text-on-surface/60"> ({{ leadEn }})</span>
    </p>
    <slot />
  </section>
</template>
