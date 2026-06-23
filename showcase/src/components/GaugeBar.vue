<script setup>
import { computed } from 'vue'

// Horizontal green→amber→red gauge with a threshold marker and a value needle.
const props = defineProps({
  value: { type: Number, required: true }, // 0..1
  threshold: { type: Number, default: 0.232 },
})
const valuePct = computed(() => Math.min(100, Math.max(0, props.value * 100)))
const thrPct = computed(() => Math.min(100, Math.max(0, props.threshold * 100)))
</script>

<template>
  <div class="relative h-4 w-full gauge-gradient rounded-full">
    <!-- threshold marker -->
    <div class="absolute top-[-4px] bottom-[-4px] w-0.5 bg-primary z-10" :style="{ left: thrPct + '%' }">
      <div class="absolute top-[-24px] left-1/2 -translate-x-1/2 text-[10px] font-bold whitespace-nowrap bg-surface-container-highest px-1 rounded">
        閾值 {{ threshold.toFixed(3) }}
      </div>
    </div>
    <!-- needle -->
    <div class="absolute top-[-8px] bottom-[-8px] w-1 bg-primary shadow-lg ring-2 ring-white z-20" :style="{ left: valuePct + '%' }"></div>
  </div>
</template>
