<script setup>
// Big number + caption. Used in rows of 3–4.
// The number counts up the first time the card scrolls into view. We parse the
// value string into prefix + number + suffix so formatting (decimals, %, etc.)
// is preserved exactly; multi-number strings like "0.349 / 0.506" are shown
// static (no count-up) so we never alter the displayed text.
import { ref, computed, watch, onMounted, onUnmounted } from 'vue'

const props = defineProps({
  value: String,
  captionZh: String,
  captionEn: String,
  accent: { type: String, default: 'accent-method' },
})

const reduced =
  typeof window !== 'undefined' &&
  window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

// Parse exactly ONE number out of the string, e.g. "5.3%" → {prefix:'', num:5.3,
// decimals:1, suffix:'%'}. Returns null if there isn't exactly one number.
const parsed = computed(() => {
  const v = props.value ?? ''
  const matches = v.match(/-?\d+(?:\.\d+)?/g)
  if (!matches || matches.length !== 1) return null
  const numStr = matches[0]
  const idx = v.indexOf(numStr)
  const decimals = numStr.includes('.') ? numStr.split('.')[1].length : 0
  return {
    prefix: v.slice(0, idx),
    suffix: v.slice(idx + numStr.length),
    num: parseFloat(numStr),
    decimals,
  }
})

const root = ref(null)
const shown = ref(parsed.value ? parsed.value.num : 0)
const display = computed(() => {
  if (!parsed.value) return props.value
  return parsed.value.prefix + shown.value.toFixed(parsed.value.decimals) + parsed.value.suffix
})

let raf = null
let observer = null
let revealed = false // becomes true after the first count-up; later value changes tween

function tweenTo(target, from, duration) {
  if (raf) cancelAnimationFrame(raf)
  let startT = 0
  const startVal = from
  const step = (t) => {
    if (!startT) startT = t
    const p = Math.min(1, (t - startT) / duration)
    const e = 1 - Math.pow(1 - p, 3) // ease-out cubic
    shown.value = startVal + (target - startVal) * e
    if (p < 1) raf = requestAnimationFrame(step)
    else shown.value = target
  }
  raf = requestAnimationFrame(step)
}

onMounted(() => {
  if (!parsed.value) return
  if (reduced || typeof IntersectionObserver === 'undefined') {
    shown.value = parsed.value.num
    revealed = true
    return
  }
  shown.value = 0
  observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        revealed = true
        tweenTo(parsed.value.num, 0, 900)
        observer.disconnect()
        observer = null
      }
    },
    { threshold: 0.4 },
  )
  observer.observe(root.value)
})

// When the value changes after the intro (e.g. a slider drives this card),
// smoothly tween to the new number instead of snapping or replaying from 0.
watch(
  () => (parsed.value ? parsed.value.num : null),
  (next, prev) => {
    if (next == null) return
    if (!revealed) return // still waiting for first reveal; onMounted handles it
    if (reduced) { shown.value = next; return }
    tweenTo(next, prev ?? shown.value, 450)
  },
)

onUnmounted(() => {
  if (raf) cancelAnimationFrame(raf)
  if (observer) observer.disconnect()
})
</script>

<template>
  <div ref="root" class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm relative overflow-hidden hover-lift">
    <div class="absolute inset-x-0 top-0 h-1" :class="`bg-${accent}`"></div>
    <div class="font-data-lg text-[34px] leading-tight tracking-tight text-primary tabular-nums">{{ display }}</div>
    <div class="font-body-sm text-body-sm text-on-surface-variant mt-2">
      {{ captionZh }}<span v-if="captionEn" class="en text-on-surface/50"> ({{ captionEn }})</span>
    </div>
  </div>
</template>
