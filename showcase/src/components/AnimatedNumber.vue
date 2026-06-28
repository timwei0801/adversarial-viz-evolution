<script setup>
// Smoothly tweens a number toward its target — used for the P(mis) readout so
// the score visibly "counts" when the user trips a misleader.
import { ref, watch, onUnmounted } from 'vue'

const props = defineProps({
  value: { type: Number, required: true },
  digits: { type: Number, default: 3 },
  duration: { type: Number, default: 450 },
})

const shown = ref(props.value)
let raf = null
let startVal = props.value
let startT = 0

function step(t) {
  if (!startT) startT = t
  const p = Math.min(1, (t - startT) / props.duration)
  // ease-out cubic
  const e = 1 - Math.pow(1 - p, 3)
  shown.value = startVal + (props.value - startVal) * e
  if (p < 1) raf = requestAnimationFrame(step)
}

watch(
  () => props.value,
  () => {
    cancelAnimationFrame(raf)
    startVal = shown.value
    startT = 0
    raf = requestAnimationFrame(step)
  },
)

onUnmounted(() => cancelAnimationFrame(raf))
</script>

<template>
  <span>{{ shown.toFixed(digits) }}</span>
</template>
