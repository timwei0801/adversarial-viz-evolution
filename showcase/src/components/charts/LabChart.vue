<script setup>
import { computed } from 'vue'

/**
 * Bar chart for the misleading-chart lab. Smoothly animates, and really renders
 * a range of misleader effects (not fake hints):
 *   scaleType 'log', dualAxis, hideAxis, hideLegend, threeD, areaEncode,
 *   perspective, annotation, errorBars.
 */
const props = defineProps({
  bars: { type: Array, required: true },          // [{ label, value, color }]
  yDomain: { type: Array, required: true },        // [min,max]; reversed [max,min] flips
  yTicks: { type: Array, default: () => [] },
  scaleType: { type: String, default: 'linear' },  // 'linear' | 'log'
  dualAxis: { type: Boolean, default: false },
  hideAxis: { type: Boolean, default: false },     // missing_axis_labels
  hideLegend: { type: Boolean, default: false },   // legend_manipulation (no-op visual: hide value labels)
  threeD: { type: Boolean, default: false },       // 3d_distortion
  areaEncode: { type: Boolean, default: false },   // area_size_manipulation
  perspective: { type: Boolean, default: false },  // perspective_distortion
  annotation: { type: String, default: '' },       // misleading_annotation text
  errorBars: { type: Boolean, default: false },    // when true, DRAW error bars (honest); concealed = false
  height: { type: Number, default: 300 },
})

const W = 640
const H = computed(() => props.height)
const M = computed(() => ({ l: props.hideAxis ? 16 : 50, r: props.dualAxis ? 56 : 22, t: 28, b: 46 }))
const plotW = computed(() => W - M.value.l - M.value.r)

const lo = computed(() => Math.min(props.yDomain[0], props.yDomain[1]))
const hi = computed(() => Math.max(props.yDomain[0], props.yDomain[1]))
const reversed = computed(() => props.yDomain[0] > props.yDomain[1])

const isLog = computed(() => props.scaleType === 'log')
function tf(v) { return isLog.value ? Math.log10(Math.max(v, 1e-6)) : v }

const sy = (y) => {
  const a = tf(lo.value), b = tf(hi.value)
  const t = (tf(y) - a) / (b - a || 1)
  const frac = reversed.value ? 1 - t : t
  return H.value - M.value.b - frac * (H.value - M.value.t - M.value.b)
}

const n = computed(() => props.bars.length)
const band = computed(() => plotW.value / Math.max(n.value, 1))
const barW = computed(() => band.value * (props.threeD ? 0.5 : 0.58))
const cx = (i) => M.value.l + band.value * i + band.value / 2
const baseY = computed(() => sy(reversed.value ? hi.value : lo.value))

// area encoding: bar height ∝ sqrt(value) so AREA reads as value → visually exaggerates
function areaTopY(v) {
  if (!props.areaEncode) return sy(v)
  const a = tf(lo.value), b = tf(hi.value)
  const t = (tf(v) - a) / (b - a || 1)
  const scaled = Math.sqrt(Math.max(t, 0)) // sqrt compresses; squared-area look
  const frac = reversed.value ? 1 - scaled : scaled
  return H.value - M.value.b - frac * (H.value - M.value.t - M.value.b)
}

// perspective: horizontal skew so left bars look bigger than right (or vice versa)
const skew = computed(() => (props.perspective ? 'skewX(-9deg)' : 'none'))

// 3D depth offset
const depth = computed(() => (props.threeD ? band.value * 0.16 : 0))

const secTicks = computed(() => props.yTicks.map((t) => (t * 1000).toLocaleString()))
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="w-full h-auto select-none" font-family="Inter">
    <!-- gridlines + left ticks (hidden when hideAxis) -->
    <g v-if="!hideAxis">
      <line v-for="t in yTicks" :key="'g' + t" :x1="M.l" :x2="W - M.r" :y1="sy(t)" :y2="sy(t)"
        stroke="#eef0f2" stroke-width="1" class="lab-anim" />
      <text v-for="t in yTicks" :key="'t' + t" :x="M.l - 8" :y="sy(t) + 4" text-anchor="end"
        font-size="11" fill="#9aa0aa" font-family="JetBrains Mono" class="lab-anim">{{ t }}</text>
    </g>

    <!-- second (dual) axis -->
    <g v-if="dualAxis">
      <line :x1="W - M.r" :x2="W - M.r" :y1="M.t" :y2="H - M.b" stroke="#7c3aed" stroke-width="1.5" />
      <text v-for="(s, i) in secTicks" :key="'s' + i" :x="W - M.r + 8" :y="sy(yTicks[i]) + 4"
        text-anchor="start" font-size="10" fill="#7c3aed" font-family="JetBrains Mono" class="lab-anim">{{ s }}</text>
      <text :x="W - M.r + 6" :y="M.t - 12" text-anchor="start" font-size="9.5" fill="#7c3aed" font-weight="700">第二軸 ×1000</text>
    </g>

    <!-- baseline -->
    <line v-if="!hideAxis" :x1="M.l" :x2="W - M.r" :y1="baseY" :y2="baseY" stroke="#c4c8cf" stroke-width="1.5" class="lab-anim" />

    <!-- bars (with optional perspective skew group) -->
    <g :transform="perspective ? `translate(${(M.l + W - M.r) / 2} 0) ` : ''" :style="{ transform: skew, transformOrigin: 'center' }">
      <g :transform="perspective ? `translate(${-(M.l + W - M.r) / 2} 0)` : ''">
        <g v-for="(bar, i) in bars" :key="'b' + bar.label">
          <!-- 3D side + top faces -->
          <template v-if="threeD">
            <polygon :points="`${cx(i) + barW / 2},${areaTopY(bar.value)} ${cx(i) + barW / 2 + depth},${areaTopY(bar.value) - depth} ${cx(i) + barW / 2 + depth},${baseY - depth} ${cx(i) + barW / 2},${baseY}`"
              :fill="bar.color" opacity="0.55" class="lab-anim" />
            <polygon :points="`${cx(i) - barW / 2},${areaTopY(bar.value)} ${cx(i) - barW / 2 + depth},${areaTopY(bar.value) - depth} ${cx(i) + barW / 2 + depth},${areaTopY(bar.value) - depth} ${cx(i) + barW / 2},${areaTopY(bar.value)}`"
              :fill="bar.color" opacity="0.78" class="lab-anim" />
          </template>
          <rect :x="cx(i) - barW / 2" :y="Math.min(areaTopY(bar.value), baseY)"
            :width="barW" :height="Math.max(0, Math.abs(baseY - areaTopY(bar.value)))"
            :fill="bar.color" rx="3" class="lab-anim" />
          <!-- error bars (honest uncertainty) -->
          <g v-if="errorBars">
            <line :x1="cx(i)" :x2="cx(i)" :y1="areaTopY(bar.value) - 14" :y2="areaTopY(bar.value) + 14" stroke="#3b3f46" stroke-width="1.5" />
            <line :x1="cx(i) - 5" :x2="cx(i) + 5" :y1="areaTopY(bar.value) - 14" :y2="areaTopY(bar.value) - 14" stroke="#3b3f46" stroke-width="1.5" />
            <line :x1="cx(i) - 5" :x2="cx(i) + 5" :y1="areaTopY(bar.value) + 14" :y2="areaTopY(bar.value) + 14" stroke="#3b3f46" stroke-width="1.5" />
          </g>
          <text v-if="!hideAxis && !hideLegend" :x="cx(i)" :y="Math.min(areaTopY(bar.value), baseY) - (errorBars ? 22 : 8) - (threeD ? depth : 0)" text-anchor="middle"
            font-size="11" font-weight="700" fill="#3b3f46" font-family="JetBrains Mono" class="lab-anim">{{ Math.round(bar.value) }}</text>
          <text :x="cx(i)" :y="H - M.b + 17" text-anchor="middle" font-size="10.5" fill="#6b7280">{{ bar.label }}</text>
        </g>
      </g>
    </g>

    <!-- dual-axis second series line -->
    <g v-if="dualAxis">
      <polyline :points="bars.map((b, i) => `${cx(i)},${sy(lo + (hi - lo) * (0.35 + 0.09 * i))}`).join(' ')"
        fill="none" stroke="#7c3aed" stroke-width="2.5" stroke-dasharray="5 4" class="lab-anim" />
      <circle v-for="(b, i) in bars" :key="'dc' + i" :cx="cx(i)" :cy="sy(lo + (hi - lo) * (0.35 + 0.09 * i))" r="3" fill="#7c3aed" class="lab-anim" />
    </g>

    <!-- misleading annotation -->
    <g v-if="annotation">
      <line :x1="cx(0)" :y1="baseY - 12" :x2="cx(bars.length - 1)" :y2="M.t + 18" stroke="#dc2626" stroke-width="2" marker-end="url(#arrow)" />
      <rect :x="(M.l + W - M.r) / 2 - 52" :y="M.t - 2" width="120" height="20" rx="4" fill="#dc2626" />
      <text :x="(M.l + W - M.r) / 2 + 8" :y="M.t + 12" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">{{ annotation }}</text>
      <defs>
        <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L6,3 L0,6 Z" fill="#dc2626" />
        </marker>
      </defs>
    </g>

    <text v-if="isLog" :x="M.l + 4" :y="M.t - 12" font-size="9.5" fill="#dc2626" font-weight="700">log 刻度</text>
    <text v-if="hideAxis" :x="W / 2" :y="H - 6" text-anchor="middle" font-size="9.5" fill="#dc2626" font-weight="700">⚠ 無刻度 — 數值無法判讀</text>
  </svg>
</template>

<style scoped>
.lab-anim {
  transition:
    y 0.45s cubic-bezier(0.22, 1, 0.36, 1), x 0.45s cubic-bezier(0.22, 1, 0.36, 1),
    height 0.45s cubic-bezier(0.22, 1, 0.36, 1), width 0.45s cubic-bezier(0.22, 1, 0.36, 1),
    cx 0.45s cubic-bezier(0.22, 1, 0.36, 1), cy 0.45s cubic-bezier(0.22, 1, 0.36, 1),
    points 0.45s cubic-bezier(0.22, 1, 0.36, 1);
}
@media (prefers-reduced-motion: reduce) { .lab-anim { transition: none; } }
</style>
