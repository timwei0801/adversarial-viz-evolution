<script setup>
import { computed } from 'vue'

/**
 * bars: [{ label, value, color, sub? }]
 * yDomain: [min,max]; refLines: [{ y, label, color, dashed? }]
 * staircase: draw a stepped connector across bar tops
 */
const props = defineProps({
  bars: { type: Array, required: true },
  yDomain: { type: Array, required: true },
  yTicks: { type: Array, default: () => [] },
  refLines: { type: Array, default: () => [] },
  yLabel: { type: String, default: '' },
  staircase: { type: Boolean, default: false },
  height: { type: Number, default: 360 },
  valueDigits: { type: Number, default: 3 },
})

const W = 640
const H = computed(() => props.height)
const M = { l: 52, r: 20, t: 24, b: 56 }
const plotW = W - M.l - M.r

const sy = (y) => {
  const [a, b] = props.yDomain
  return H.value - M.b - ((y - a) / (b - a)) * (H.value - M.t - M.b)
}
const n = computed(() => props.bars.length)
const band = computed(() => plotW / n.value)
const barW = computed(() => band.value * 0.56)
const cx = (i) => M.l + band.value * i + band.value / 2
const top = (v) => sy(Math.max(v, props.yDomain[0]))
const baseY = computed(() => sy(props.yDomain[0]))

const stepPath = computed(() => {
  if (!props.staircase) return ''
  return props.bars
    .map((bar, i) => {
      const x0 = cx(i) - barW.value / 2
      const x1 = cx(i) + barW.value / 2
      const y = top(bar.value)
      return `${i ? 'L' : 'M'}${x0.toFixed(1)},${y.toFixed(1)} L${x1.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
})
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="w-full h-auto" font-family="Inter">
    <g>
      <line v-for="t in yTicks" :key="'yg' + t" :x1="M.l" :x2="W - M.r" :y1="sy(t)" :y2="sy(t)" stroke="#e0e3e5" stroke-width="1" />
      <text v-for="t in yTicks" :key="'yt' + t" :x="M.l - 8" :y="sy(t) + 4" text-anchor="end" font-size="11" fill="#76777d" font-family="JetBrains Mono">{{ t }}</text>
    </g>
    <line :x1="M.l" :x2="W - M.r" :y1="baseY" :y2="baseY" stroke="#76777d" stroke-width="1.5" />
    <!-- ref lines -->
    <g v-for="(r, i) in refLines" :key="'rl' + i">
      <line :x1="M.l" :x2="W - M.r" :y1="sy(r.y)" :y2="sy(r.y)" :stroke="r.color || '#9aa0aa'" stroke-width="1.5" stroke-dasharray="5 4" />
      <text v-if="r.label" :x="W - M.r" :y="sy(r.y) - 5" text-anchor="end" font-size="10.5" :fill="r.color || '#9aa0aa'" font-weight="600">{{ r.label }}</text>
    </g>
    <!-- bars -->
    <g v-for="(bar, i) in bars" :key="'b' + i">
      <rect :x="cx(i) - barW / 2" :y="top(bar.value)" :width="barW" :height="Math.max(0, baseY - top(bar.value))" :fill="bar.color || '#0d9488'" rx="2" />
      <text :x="cx(i)" :y="top(bar.value) - 6" text-anchor="middle" font-size="11" font-weight="700" fill="#191c1e" font-family="JetBrains Mono">{{ bar.value.toFixed(valueDigits) }}</text>
      <text :x="cx(i)" :y="H - M.b + 16" text-anchor="middle" font-size="10" fill="#45464d">{{ bar.label }}</text>
      <text v-if="bar.sub" :x="cx(i)" :y="H - M.b + 30" text-anchor="middle" font-size="9" fill="#76777d">{{ bar.sub }}</text>
    </g>
    <!-- staircase connector -->
    <path v-if="staircase" :d="stepPath" fill="none" stroke="#191c1e" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.5" />
    <text v-if="yLabel" :x="14" :y="(M.t + H - M.b) / 2" text-anchor="middle" font-size="11" fill="#45464d" :transform="`rotate(-90 14 ${(M.t + H - M.b) / 2})`">{{ yLabel }}</text>
  </svg>
</template>
