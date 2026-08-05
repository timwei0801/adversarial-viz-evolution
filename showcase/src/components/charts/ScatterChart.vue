<script setup>
import { computed } from 'vue'

/**
 * points: [{ x, y, color, r?, label? }]
 * diagonal: draw the y = x line (Youden J = 0)
 * annotations: [{ x, y, text, color, anchor? }]
 */
const props = defineProps({
  points: { type: Array, required: true },
  xDomain: { type: Array, default: () => [0, 1] },
  yDomain: { type: Array, default: () => [0, 1] },
  ticks: { type: Array, default: () => [0, 0.25, 0.5, 0.75, 1] },
  xLabel: { type: String, default: '' },
  yLabel: { type: String, default: '' },
  diagonal: { type: Boolean, default: true },
  diagonalLabel: { type: String, default: '' },
  annotations: { type: Array, default: () => [] },
  height: { type: Number, default: 380 },
})

const W = 560
const H = computed(() => props.height)
const M = { l: 52, r: 24, t: 20, b: 44 }
const sx = (x) => {
  const [a, b] = props.xDomain
  return M.l + ((x - a) / (b - a)) * (W - M.l - M.r)
}
const sy = (y) => {
  const [a, b] = props.yDomain
  return H.value - M.b - ((y - a) / (b - a)) * (H.value - M.t - M.b)
}
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="w-full h-auto" font-family="Inter">
    <!-- grid -->
    <g>
      <line v-for="t in ticks" :key="'gx' + t" :x1="sx(t)" :x2="sx(t)" :y1="M.t" :y2="H - M.b" stroke="#eceef0" stroke-width="1" />
      <line v-for="t in ticks" :key="'gy' + t" :x1="M.l" :x2="W - M.r" :y1="sy(t)" :y2="sy(t)" stroke="#eceef0" stroke-width="1" />
      <text v-for="t in ticks" :key="'tx' + t" :x="sx(t)" :y="H - M.b + 16" text-anchor="middle" font-size="10" fill="#76777d" font-family="JetBrains Mono">{{ t }}</text>
      <text v-for="t in ticks" :key="'ty' + t" :x="M.l - 8" :y="sy(t) + 3" text-anchor="end" font-size="10" fill="#76777d" font-family="JetBrains Mono">{{ t }}</text>
    </g>
    <!-- diagonal y=x -->
    <g v-if="diagonal">
      <line :x1="sx(xDomain[0])" :y1="sy(yDomain[0])" :x2="sx(xDomain[1])" :y2="sy(yDomain[1])" stroke="#9aa0aa" stroke-width="1.5" stroke-dasharray="6 4" />
      <text v-if="diagonalLabel" :x="sx(xDomain[1]) - 6" :y="sy(yDomain[1]) + 14" text-anchor="end" font-size="10" fill="#9aa0aa" font-weight="600">{{ diagonalLabel }}</text>
    </g>
    <!-- axes -->
    <line :x1="M.l" :x2="W - M.r" :y1="H - M.b" :y2="H - M.b" stroke="#76777d" stroke-width="1.5" />
    <line :x1="M.l" :x2="M.l" :y1="M.t" :y2="H - M.b" stroke="#76777d" stroke-width="1.5" />
    <!-- annotations (cluster labels) -->
    <text v-for="(a, i) in annotations" :key="'an' + i" :x="sx(a.x)" :y="sy(a.y)" :text-anchor="a.anchor || 'middle'" font-size="11" font-weight="700" :fill="a.color || '#45464d'">{{ a.text }}</text>
    <!-- points -->
    <circle v-for="(p, i) in points" :key="'p' + i" :cx="sx(p.x)" :cy="sy(p.y)" :r="p.r || 6" :fill="p.color" :fill-opacity="p.opacity ?? 0.85" :stroke="p.stroke || '#fff'" stroke-width="1.5" />
    <!-- axis labels -->
    <text v-if="xLabel" :x="(M.l + W - M.r) / 2" :y="H - 6" text-anchor="middle" font-size="11" fill="#45464d">{{ xLabel }}</text>
    <text v-if="yLabel" :x="14" :y="(M.t + H - M.b) / 2" text-anchor="middle" font-size="11" fill="#45464d" :transform="`rotate(-90 14 ${(M.t + H - M.b) / 2})`">{{ yLabel }}</text>
  </svg>
</template>
