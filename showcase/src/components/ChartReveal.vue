<script setup>
// Wraps a chart (any SVG-based chart component in its default slot) and plays a
// one-time "draw-in" when it first scrolls into view:
//   - <path data-draw> / <polyline data-draw> trace themselves
//   - bars / points / labels fade + rise in
// Animation classes live in style.css and are fully disabled under
// prefers-reduced-motion. We only add the data-draw attribute + dash length to
// elements that opt in, so existing chart markup is untouched.
import { ref, onMounted, onUnmounted } from 'vue'

const root = ref(null)
let observer = null

const reduced =
  typeof window !== 'undefined' &&
  window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

function markTraceTargets(el) {
  // Trace the main series strokes only: paths/polylines that actually draw data.
  const strokes = el.querySelectorAll('svg path[fill="none"], svg polyline[fill="none"]')
  strokes.forEach((s) => {
    // Skip strokes that are intentionally dashed (ref lines, staircase connector,
    // dashed series) — tracing would clobber their dash pattern. A value of "0"
    // / "none" / empty means "solid", so those still animate.
    const dash = (s.getAttribute('stroke-dasharray') || '').trim()
    if (dash && dash !== '0' && dash !== 'none') return
    let len = 0
    try {
      len = s.getTotalLength ? s.getTotalLength() : 0
    } catch (e) {
      len = 0
    }
    if (len > 0) {
      s.setAttribute('data-draw', '')
      s.style.setProperty('--draw-len', String(Math.ceil(len)))
    }
  })
}

onMounted(() => {
  const el = root.value
  if (!el) return
  if (reduced || typeof IntersectionObserver === 'undefined') {
    el.classList.add('chart-in') // show immediately, no animation
    return
  }
  el.classList.add('chart-draw')
  markTraceTargets(el)
  observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        el.classList.add('chart-in')
        observer.disconnect()
        observer = null
      }
    },
    { threshold: 0.2 },
  )
  observer.observe(el)
})

onUnmounted(() => {
  if (observer) observer.disconnect()
})
</script>

<template>
  <div ref="root">
    <slot />
  </div>
</template>
