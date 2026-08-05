<script setup>
import { computed } from 'vue'

/**
 * series: [{ label, color, dashed?, points: [[x,y], ...] }]
 * xDomain/yDomain: [min, max]; xTicks/yTicks: number[]
 * refLines: [{ y, label, color, dashed? }]
 */
const props = defineProps({
  series: { type: Array, required: true },
  xDomain: { type: Array, required: true },
  yDomain: { type: Array, required: true },
  xTicks: { type: Array, default: () => [] },
  yTicks: { type: Array, default: () => [] },
  xLabel: { type: String, default: '' },
  yLabel: { type: String, default: '' },
  refLines: { type: Array, default: () => [] },
  height: { type: Number, default: 360 },
})

const W = 640
const H = computed(() => props.height)
const M = { l: 52, r: 20, t: 16, b: 40 }

const sx = (x) => {
  const [a, b] = props.xDomain
  return M.l + ((x - a) / (b - a)) * (W - M.l - M.r)
}
const sy = (y) => {
  const [a, b] = props.yDomain
  return H.value - M.b - ((y - a) / (b - a)) * (H.value - M.t - M.b)
}
const pathFor = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ')
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="w-full h-auto" font-family="Inter">
    <!-- y gridlines + ticks -->
    <g>
      <line v-for="t in yTicks" :key="'yg' + t" :x1="M.l" :x2="W - M.r" :y1="sy(t)" :y2="sy(t)" stroke="#e0e3e5" stroke-width="1" />
      <text v-for="t in yTicks" :key="'yt' + t" :x="M.l - 8" :y="sy(t) + 4" text-anchor="end" font-size="11" fill="#76777d" font-family="JetBrains Mono">{{ t }}</text>
    </g>
    <!-- x ticks -->
    <g>
      <text v-for="t in xTicks" :key="'xt' + t" :x="sx(t)" :y="H - M.b + 18" text-anchor="middle" font-size="11" fill="#76777d" font-family="JetBrains Mono">{{ t }}</text>
    </g>
    <!-- axes -->
    <line :x1="M.l" :x2="W - M.r" :y1="H - M.b" :y2="H - M.b" stroke="#76777d" stroke-width="1.5" />
    <line :x1="M.l" :x2="M.l" :y1="M.t" :y2="H - M.b" stroke="#76777d" stroke-width="1.5" />
    <!-- reference lines -->
    <g v-for="(r, i) in refLines" :key="'rl' + i">
      <line :x1="M.l" :x2="W - M.r" :y1="sy(r.y)" :y2="sy(r.y)" :stroke="r.color || '#9aa0aa'" stroke-width="1.5" :stroke-dasharray="r.dashed === false ? '0' : '5 4'" />
      <text v-if="r.label" :x="W - M.r" :y="sy(r.y) - 5" text-anchor="end" font-size="10.5" :fill="r.color || '#9aa0aa'" font-weight="600">{{ r.label }}</text>
    </g>
    <!-- series -->
    <g v-for="(s, i) in series" :key="'s' + i">
      <path :d="pathFor(s.points)" fill="none" :stroke="s.color" stroke-width="2.5" :stroke-dasharray="s.dashed ? '6 4' : '0'" stroke-linejoin="round" stroke-linecap="round" />
      <circle v-for="(p, j) in s.points" :key="j" :cx="sx(p[0])" :cy="sy(p[1])" r="3" :fill="s.color" />
    </g>
    <!-- axis labels -->
    <text v-if="xLabel" :x="(M.l + W - M.r) / 2" :y="H - 4" text-anchor="middle" font-size="11" fill="#45464d">{{ xLabel }}</text>
    <text v-if="yLabel" :x="14" :y="(M.t + H - M.b) / 2" text-anchor="middle" font-size="11" fill="#45464d" :transform="`rotate(-90 14 ${(M.t + H - M.b) / 2})`">{{ yLabel }}</text>
  </svg>

  <!-- legend -->
  <div class="flex flex-wrap gap-4 mt-3 justify-center">
    <div v-for="(s, i) in series" :key="'lg' + i" class="flex items-center gap-2 text-body-sm">
      <span class="inline-block w-5 h-0.5 rounded" :style="{ background: s.color, borderTop: s.dashed ? `2px dashed ${s.color}` : 'none', height: s.dashed ? '0' : '2px' }"></span>
      <span class="text-on-surface-variant">{{ s.label }}</span>
    </div>
  </div>
</template>
