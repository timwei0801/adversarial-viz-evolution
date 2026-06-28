<script setup>
import { computed, ref, onMounted } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import ComparisonFrame from '../components/ComparisonFrame.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import GaugeBar from '../components/GaugeBar.vue'
import AnimatedNumber from '../components/AnimatedNumber.vue'
import BarChart from '../components/charts/BarChart.vue'
import LabChart from '../components/charts/LabChart.vue'
import LineChart from '../components/charts/LineChart.vue'
import { lintSpec, CATEGORIES, TYPES } from '../lib/linter.js'
import { live, probeBackend, scoreImage, svgToPngBlob } from '../lib/critic.js'

const HOOK = '#0891b2'
const THRESHOLD = 0.232

// ── Hero: truncated-axis interactive ───────────────────────────────────
const QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6']
const VALUES = [101, 102, 103, 105, 106, 107]
const bars = QUARTERS.map((label, i) => ({ label, value: VALUES[i], color: HOOK }))
const baseline = ref(0)
const yTop = 110
const yDomain = computed(() => [baseline.value, yTop])
const yTicks = computed(() => {
  const lo = baseline.value, step = (yTop - lo) / 4
  return [0, 1, 2, 3, 4].map((k) => Math.round(lo + step * k))
})
const isAttacked = computed(() => baseline.value >= 90)
const isHonest = computed(() => baseline.value <= 5)

// ══ Interactive lab ═════════════════════════════════════════════════════
const LAB_LABELS = ['一月', '二月', '三月', '四月', '五月', '六月']
const LAB_DATA = [30, 52, 78, 96, 71, 58]

// All controllable toggles/sliders (one per interactive misleader).
const c = ref({
  baseline: 0,       // truncated_axis / baseline_manipulation / misrepresentation
  keep: 6,           // context_omission
  aspect: 1.6,       // aspect_ratio_distortion
  reversed: false,   // inverted_axis
  uneven: false,     // inconsistent_intervals
  logScale: false,   // non_linear_scale
  dualAxis: false,   // dual_axis_manipulation
  hideAxis: false,   // missing_axis_labels
  threeD: false,     // 3d_distortion
  areaEncode: false, // area_size_manipulation
  perspective: false,// perspective_distortion
  cherry: false,     // cherry_picking
  hideOutlier: false,// outlier_hiding
  cumulative: false, // cumulative_misuse
  hideError: false,  // concealed_uncertainty (default shows error bars; toggle hides them)
  colorTrick: false, // color_manipulation
  annotation: false, // misleading_annotation
  hideLegend: false, // legend_manipulation
  framing: false,    // framing_bias
})

const dataMin = computed(() => Math.min(...LAB_DATA))
const dataMax = computed(() => Math.max(...LAB_DATA))
const yLabTop = computed(() => Math.ceil(dataMax.value + 6))

const honestBars = computed(() => LAB_DATA.map((v, i) => ({ label: LAB_LABELS[i], value: v, color: '#059669' })))
const honestTicks = computed(() => { const step = yLabTop.value / 4; return [0, 1, 2, 3, 4].map((k) => Math.round(step * k)) })

// derive the displayed values from data-manipulation toggles
const displayedValues = computed(() => {
  let vals = LAB_DATA.slice(0, c.value.keep)
  if (c.value.hideOutlier) vals = vals.filter((v) => v !== Math.max(...LAB_DATA)) // drop the peak
  if (c.value.cherry) vals = vals.filter((_, i) => i % 2 === 0) // keep alternate (favourable) points
  if (c.value.cumulative) { let s = 0; vals = vals.map((v) => (s += v)) }
  return vals
})
const shownBars = computed(() =>
  displayedValues.value.map((v, i) => ({
    label: LAB_LABELS[i] || `#${i + 1}`,
    value: v,
    color: c.value.colorTrick ? (i === displayedValues.value.length - 1 ? '#dc2626' : '#9ca3af') : HOOK,
  })),
)
const yoursTop = computed(() => Math.ceil(Math.max(...displayedValues.value, 1) + 6))
const yoursDomain = computed(() => (c.value.reversed ? [yoursTop.value, c.value.baseline] : [c.value.baseline, yoursTop.value]))
const yoursTicks = computed(() => {
  const lo = c.value.baseline, hi = yoursTop.value
  if (c.value.uneven) { const sp = hi - lo; return [lo, lo + sp * 0.1, lo + sp * 0.35, lo + sp * 0.8, hi].map((t) => Math.round(t)) }
  const step = (hi - lo) / 4
  return [0, 1, 2, 3, 4].map((k) => Math.round(lo + step * k))
})

const REF_W = 560
const yoursChartHeight = computed(() => Math.round(Math.max(150, Math.min(460, REF_W / c.value.aspect))))

const spec = computed(() => ({
  chartType: 'bar',
  yBaseline: c.value.baseline,
  yDataMin: dataMin.value,
  yReversed: c.value.reversed,
  scaleType: c.value.logScale ? 'log' : 'linear',
  tickValues: c.value.uneven ? yoursTicks.value : null,
  dualAxis: c.value.dualAxis,
  hideAxis: c.value.hideAxis,
  threeD: c.value.threeD,
  areaEncode: c.value.areaEncode,
  perspective: c.value.perspective,
  aspectRatio: c.value.aspect,
  cherry: c.value.cherry,
  hideOutlier: c.value.hideOutlier,
  cumulative: c.value.cumulative,
  hideError: c.value.hideError,
  colorTrick: c.value.colorTrick,
  annotation: c.value.annotation,
  hideLegend: c.value.hideLegend,
  framing: c.value.framing,
  pointsDropped: LAB_DATA.length - c.value.keep,
  totalPoints: LAB_DATA.length,
}))

const offlineReport = computed(() => lintSpec(spec.value))
const firedFindings = computed(() => offlineReport.value.findings.map((f) => ({
  ...f, accent: CATEGORIES[f.category]?.accent || '#dc2626',
})))
const discovered = computed(() => new Set(firedFindings.value.map((f) => f.rule)).size)
const totalInteractive = computed(() =>
  Object.entries(TYPES).filter(([k, t]) => t.mode === 'control' && TOGGLE_FOR[k]).length,
)

// map a misleader key -> the control-state key it toggles
const TOGGLE_FOR = {
  truncated_axis: 'baseline', baseline_manipulation: 'baseline', misrepresentation: 'baseline',
  context_omission: 'keep', aspect_ratio_distortion: 'aspect',
  inverted_axis: 'reversed', inconsistent_intervals: 'uneven', non_linear_scale: 'logScale',
  dual_axis_manipulation: 'dualAxis', missing_axis_labels: 'hideAxis', '3d_distortion': 'threeD',
  area_size_manipulation: 'areaEncode', perspective_distortion: 'perspective',
  cherry_picking: 'cherry', outlier_hiding: 'hideOutlier', cumulative_misuse: 'cumulative',
  concealed_uncertainty: 'hideError', color_manipulation: 'colorTrick',
  misleading_annotation: 'annotation', legend_manipulation: 'hideLegend', framing_bias: 'framing',
}
const SLIDERS = new Set(['baseline', 'keep', 'aspect'])
const SLIDER_LABEL = { baseline: '截斷 / 基線', keep: '只保留前幾月', aspect: '寬高比' }

// build the control list grouped by category. Several misleader types share the
// same underlying control (e.g. truncated_axis / baseline_manipulation /
// misrepresentation all ride the baseline slider) — merge those into ONE control
// and list every type it triggers, so the panel has no duplicate sliders.
const CONTROL_GROUPS = computed(() => {
  // one control per underlying toggle, GLOBALLY (a shared toggle like `baseline`
  // appears once, under the category of its first type), listing every misleader
  // type it triggers.
  const byToggle = {}
  const order = []
  for (const [key, meta] of Object.entries(TYPES)) {
    if (meta.mode !== 'control') continue
    const toggle = TOGGLE_FOR[key]
    if (!toggle) continue // guard: never render a control with no backing state
    if (byToggle[toggle]) {
      byToggle[toggle].types.push({ key, zh: meta.zh })
    } else {
      byToggle[toggle] = { toggle, primary: { key, ...meta }, cat: meta.category, types: [{ key, zh: meta.zh }] }
      order.push(toggle)
    }
  }
  const groups = {}
  for (const toggle of order) {
    const item = byToggle[toggle]
    ;(groups[item.cat] ||= []).push(item)
  }
  return Object.entries(CATEGORIES)
    .filter(([cat]) => groups[cat])
    .map(([cat, info]) => ({ cat, ...info, items: groups[cat] }))
})
const CARD_TYPES = computed(() =>
  Object.entries(TYPES).filter(([, m]) => m.mode === 'card').map(([key, m]) => ({ key, ...m, accent: CATEGORIES[m.category]?.accent })),
)

const narrative = computed(() => {
  if (!discovered.value) return null
  const has = (k) => firedFindings.value.some((f) => f.rule === k)
  if (has('context_omission') && c.value.keep <= 4) return '「業績一路狂飆！」——四月之後下滑的兩個月被裁掉了。'
  if (has('cumulative_misuse')) return '「永遠在成長！」——畫成累積值，本質上不可能下降。'
  if (has('outlier_hiding')) return '「表現很穩定！」——最突出的那個月被刪掉了。'
  if (has('truncated_axis') || has('aspect_ratio_distortion')) return '「差距非常懸殊！」——其實只是截軸／比例把高低差放大。'
  if (has('inverted_axis')) return '「越晚越好！」——其實 Y 軸被反轉，趨勢讀反了。'
  if (has('non_linear_scale')) return '「看起來很平穩？」——log 刻度把暴起暴落壓平了。'
  if (has('missing_axis_labels')) return '「相信我，差很多！」——刻度被拿掉，你根本無從驗證。'
  if (has('3d_distortion') || has('area_size_manipulation')) return '「前面那根超大！」——3D／面積把視覺份量灌水了。'
  return '這張圖正在用視覺技巧引導你得出特定結論。'
})

// exaggeration badge
const exaggeration = computed(() => {
  const vals = displayedValues.value
  const mn = Math.min(...vals), mx = Math.max(...vals)
  const honestRatio = mx / mn
  const b = c.value.baseline
  const truncRatio = (mx - b) > 0 ? (mx - b) / Math.max(mn - b, 0.001) : honestRatio
  return truncRatio / honestRatio
})
const showExaggeration = computed(() => c.value.baseline > 0 && exaggeration.value > 1.15)

// live critic
const labSvgWrap = ref(null)
const liveScore = ref(null)
const liveBusy = ref(false)
const liveErr = ref(false)
async function scoreLive() {
  if (!live.online || liveBusy.value) return
  const svg = labSvgWrap.value?.querySelector('svg')
  if (!svg) return
  liveBusy.value = true; liveErr.value = false
  try {
    const blob = await svgToPngBlob(svg, 2)
    if (!blob) throw new Error('rasterise failed')
    liveScore.value = await scoreImage(blob)
  } catch { liveErr.value = true; liveScore.value = null } finally { liveBusy.value = false }
}
const shownPmis = computed(() => (liveScore.value ? liveScore.value.p_mis : offlineReport.value.pMisEstimate))
const usingLive = computed(() => !!liveScore.value)
const isFlagged = computed(() => shownPmis.value >= THRESHOLD)

function resetLab() {
  c.value = { baseline: 0, keep: 6, aspect: 1.6, reversed: false, uneven: false, logScale: false,
    dualAxis: false, hideAxis: false, threeD: false, areaEncode: false, perspective: false,
    cherry: false, hideOutlier: false, cumulative: false, hideError: false, colorTrick: false,
    annotation: false, hideLegend: false, framing: false }
  liveScore.value = null; liveErr.value = false
}

const sliderMax = (key) => (key === 'baseline' ? dataMin.value : key === 'keep' ? 6 : 4)
const sliderMin = (key) => (key === 'aspect' ? 0.4 : key === 'keep' ? 2 : 0)
const sliderStep = (key) => (key === 'aspect' ? 0.1 : 1)

// control drawer (keeps the chart in view while you tweak)
const drawerOpen = ref(true)

onMounted(() => probeBackend())
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="研究動機" kicker-en="Motivation"
      title-zh="數據沒造假，圖卻在說謊" title-en="The data is honest — the chart lies"
      lead-zh="誤導是『渲染層的選擇』，不是資料層的造假。所以偵測器必須『看圖』，光驗數據抓不到。"
      lead-en="Misleadingness is a rendering choice, not data fabrication — so a detector must look at the pixels, not just the numbers."
      accent="accent-hook"
    />

    <!-- Hero -->
    <section class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
      <div class="flex flex-col lg:flex-row gap-8">
        <div class="flex-grow lg:w-[70%]">
          <BarChart :bars="bars" :y-domain="yDomain" :y-ticks="yTicks" y-label="季度營收 (Quarterly revenue)" :value-digits="0" :height="380" />
        </div>
        <div class="w-full lg:w-[30%] space-y-6">
          <div class="p-4 bg-surface-container-low border border-outline-variant rounded-lg">
            <label class="block font-headline-md text-headline-md mb-4 text-accent-hook">控制面板<span class="en"> (Controls)</span></label>
            <div class="space-y-4">
              <div class="flex justify-between items-center">
                <span class="font-body-sm text-body-sm text-on-surface">Y 軸起點<span class="en"> (Y-axis baseline)</span></span>
                <span class="font-data-lg text-data-lg text-accent-hook">{{ baseline }}</span>
              </div>
              <input v-model.number="baseline" type="range" min="0" max="101" step="1" class="w-full h-2 bg-surface-container rounded-full appearance-none cursor-pointer accent-cyan-600" />
              <div class="flex justify-between text-[10px] text-on-surface-variant uppercase tracking-wider"><span>Zero baseline</span><span>Truncated</span></div>
            </div>
          </div>
          <div class="p-4 border-l-4 space-y-2 rounded-r transition-colors" :class="isAttacked ? 'bg-error/5 border-error' : 'bg-emerald-500/5 border-emerald-600'">
            <span v-if="isAttacked" class="font-data-sm text-data-sm text-error bg-error/10 px-2 py-0.5 rounded">truncated_axis</span>
            <p class="font-body-sm text-body-sm text-on-surface-variant">
              <template v-if="isAttacked">攻擊版：Y 軸被截斷。數據真實，但漲幅被視覺放大。<span class="en"> (Truncated Y-axis exaggerates the growth.)</span></template>
              <template v-else-if="isHonest">誠實版：零基準線。六季 101→107，持平微漲。<span class="en"> (Zero baseline — basically flat.)</span></template>
              <template v-else>過渡狀態：拖動讓 Y 軸起點逼近 101。<span class="en"> (Drag toward 101.)</span></template>
            </p>
          </div>
        </div>
      </div>
    </section>

    <!-- ═══════════ LAB ═══════════ -->
    <section class="relative overflow-hidden bg-gradient-to-br from-surface-container-low via-white to-surface-container-low border-2 border-accent-hook/30 rounded-xl p-card-padding shadow-sm">
      <div class="flex items-start justify-between flex-wrap gap-3 mb-6">
        <div>
          <div class="inline-block px-3 py-1 bg-accent-hook/10 text-accent-hook font-kicker text-kicker uppercase rounded-full mb-2">動手玩<span class="en"> (Try it yourself)</span></div>
          <h2 class="font-headline-lg text-headline-lg text-primary">誤導圖實驗室<span class="en text-on-surface-variant font-normal"> (Misleading-chart lab)</span></h2>
          <p class="font-body-sm text-body-sm text-on-surface-variant mt-1 max-w-2xl">
            左邊是同一筆<b>真實數據</b>（半年業績：四月衝高後回落）。動下面的開關，<b>一個數字都不改</b>，看右圖怎麼被你變成誤導圖。涵蓋論文 28 種誤導手法。
            <span class="en"> (Same honest data; flip the switches to reproduce the thesis's 28 misleader types.)</span>
          </p>
        </div>
        <div class="flex items-center gap-3 shrink-0">
          <div class="text-center px-4 py-2 rounded-lg bg-surface-container border border-outline-variant">
            <div class="font-data-lg text-data-lg" :class="discovered > 0 ? 'text-error' : 'text-on-surface-variant'">{{ discovered }}<span class="text-on-surface-variant text-base">/{{ totalInteractive }}</span></div>
            <div class="text-[10px] text-on-surface-variant uppercase tracking-wider">手法 <span class="en">live</span></div>
          </div>
          <button @click="resetLab" class="inline-flex items-center gap-1.5 px-3 py-2 text-body-sm font-bold border border-outline-variant rounded-lg hover:bg-surface-container transition-colors">
            <span class="material-symbols-outlined text-base">restart_alt</span>重設<span class="en"> (Reset)</span>
          </button>
        </div>
      </div>

      <!-- LEFT: charts (always in view) · RIGHT: sticky control drawer -->
      <div class="flex flex-col lg:flex-row gap-gutter items-start">
        <!-- charts column -->
        <div class="flex-1 min-w-0 space-y-4 w-full">
          <div class="grid grid-cols-1 xl:grid-cols-2 gap-4 items-end">
            <div class="bg-white border border-emerald-500/30 rounded-lg p-4">
              <div class="flex items-center gap-2 mb-3">
                <span class="px-2 py-0.5 bg-emerald-500/10 text-emerald-700 font-kicker text-[10px] rounded border border-emerald-500/20">誠實<span class="en"> (Honest)</span></span>
                <span class="text-[11px] text-on-surface-variant">完整、零基準、附誤差棒</span>
              </div>
              <LabChart :bars="honestBars" :y-domain="[0, yLabTop]" :y-ticks="honestTicks" :error-bars="true" :height="300" />
            </div>
            <div class="bg-white rounded-lg p-4 border-2 transition-colors" :class="isFlagged ? 'border-error/40' : 'border-outline-variant'" ref="labSvgWrap">
              <div class="flex items-center gap-2 mb-3 flex-wrap">
                <span class="px-2 py-0.5 font-kicker text-[10px] rounded border transition-colors" :class="isFlagged ? 'bg-error/10 text-error border-error/20' : 'bg-surface-container text-on-surface-variant border-outline-variant'">你的版本<span class="en"> (Yours)</span></span>
                <span class="text-[11px] text-on-surface-variant">即時反映設定</span>
                <transition name="fade">
                  <span v-if="showExaggeration" class="ml-auto inline-flex items-center gap-1 px-2 py-0.5 bg-error/10 text-error font-data-sm text-[11px] rounded border border-error/20">
                    <span class="material-symbols-outlined text-[14px]">zoom_out_map</span>視覺放大 ×{{ exaggeration.toFixed(1) }}
                  </span>
                </transition>
              </div>
              <!-- framing_bias: a misleading title reframes the same chart -->
              <transition name="fade">
                <p v-if="c.framing" class="text-center font-bold text-error text-[15px] mb-1">📈 業績再創新高、勢不可擋！</p>
              </transition>
              <div class="flex items-end justify-center" :style="{ minHeight: yoursChartHeight + 'px' }">
                <LabChart :bars="shownBars" :y-domain="yoursDomain" :y-ticks="yoursTicks"
                  :scale-type="c.logScale ? 'log' : 'linear'" :dual-axis="c.dualAxis" :hide-axis="c.hideAxis"
                  :three-d="c.threeD" :area-encode="c.areaEncode" :perspective="c.perspective"
                  :hide-legend="c.hideLegend" :error-bars="!c.hideError"
                  :annotation="c.annotation ? '爆炸性成長！' : ''" :height="yoursChartHeight" />
              </div>
            </div>
          </div>

          <!-- chips + narrative -->
          <div class="space-y-3">
            <div class="flex flex-wrap gap-2 min-h-[30px]">
              <span v-for="f in firedFindings" :key="f.rule" class="inline-flex items-center gap-1.5 font-data-sm text-[11px] px-2.5 py-1 rounded border"
                :style="{ color: f.accent, borderColor: f.accent + '40', background: f.accent + '14' }" :title="f.evidence">
                <span class="w-1.5 h-1.5 rounded-full" :style="{ background: f.accent }"></span>{{ f.zh }} · {{ f.label }}
              </span>
              <span v-if="discovered === 0" class="font-data-sm text-[11px] text-emerald-700 bg-emerald-500/10 border border-emerald-500/20 px-2.5 py-1 rounded">honest — 還沒觸發任何誤導手法 <span class="en">(no misleader fired yet)</span></span>
            </div>
            <transition name="fade">
              <div v-if="narrative" class="bg-error/5 border-l-4 border-error rounded-r p-4">
                <div class="flex items-center gap-2 mb-1">
                  <span class="material-symbols-outlined text-error text-lg">campaign</span>
                  <span class="font-body-sm font-bold text-error">這張圖想讓你相信<span class="en"> (What it wants you to believe)</span></span>
                </div>
                <p class="font-body-sm text-body-sm text-on-surface">{{ narrative }}</p>
              </div>
            </transition>
          </div>

          <!-- card-only types (need real Critic) -->
          <div class="p-4 bg-surface-container border border-outline-variant rounded-lg">
            <div class="flex items-center gap-2 mb-2">
              <span class="material-symbols-outlined text-on-surface-variant text-base">psychology</span>
              <span class="font-body-sm font-bold text-on-surface">本實驗室無法即時示範的手法<span class="en"> (Not demoable here)</span></span>
            </div>
            <p class="text-[11px] text-on-surface-variant mb-3">這幾種無法靠長條圖的渲染參數即時示範（需理解資料語意，或需切換到其他圖型），交給真 Critic 判定：</p>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <div v-for="t in CARD_TYPES" :key="t.key" class="p-2.5 rounded border bg-white" :style="{ borderColor: t.accent + '33' }">
                <div class="flex items-center gap-1.5 mb-0.5">
                  <span class="w-1.5 h-1.5 rounded-full" :style="{ background: t.accent }"></span>
                  <span class="text-[12px] font-bold">{{ t.zh }}</span>
                  <span class="font-data-sm text-[10px] text-on-surface-variant">{{ t.key }}</span>
                </div>
                <p class="text-[10.5px] text-on-surface-variant leading-snug">{{ t.desc_zh }}</p>
              </div>
            </div>
          </div>
        </div>

        <!-- collapsed rail (when drawer closed) -->
        <button v-if="!drawerOpen" @click="drawerOpen = true"
          class="hidden lg:flex shrink-0 flex-col items-center gap-2 px-2 py-4 bg-accent-hook text-white rounded-lg shadow hover:opacity-90 transition self-stretch">
          <span class="material-symbols-outlined">tune</span>
          <span class="text-[11px] font-bold [writing-mode:vertical-rl]">展開控制台</span>
        </button>

        <!-- RIGHT: sticky control drawer -->
        <div v-show="drawerOpen" class="w-full lg:w-[360px] shrink-0 lg:sticky lg:top-20 self-start">
          <div class="bg-white border-2 border-accent-hook/30 rounded-xl shadow-lg overflow-hidden">
            <!-- drawer header -->
            <div class="flex items-center justify-between px-4 py-3 bg-accent-hook/10 border-b border-accent-hook/20">
              <div class="flex items-center gap-2">
                <span class="material-symbols-outlined text-accent-hook text-lg">tune</span>
                <span class="font-body-sm font-bold text-accent-hook">控制台<span class="en"> (Controls)</span></span>
              </div>
              <button @click="drawerOpen = false" class="hidden lg:inline-flex items-center text-on-surface-variant hover:text-primary" title="收合">
                <span class="material-symbols-outlined text-lg">right_panel_close</span>
              </button>
            </div>

            <!-- readout pinned at top so the score is always visible while tweaking -->
            <div class="px-4 py-3 border-b border-outline-variant transition-colors" :class="isFlagged ? 'bg-error/5' : 'bg-emerald-500/5'">
              <div class="flex items-center justify-between">
                <div class="flex items-end gap-2">
                  <div class="font-data-lg text-[34px] leading-none transition-colors" :class="isFlagged ? 'text-error' : 'text-emerald-600'"><AnimatedNumber :value="shownPmis" :digits="3" /></div>
                  <div class="font-body-sm text-on-surface-variant mb-0.5 text-[12px]">P(mis)</div>
                </div>
                <span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-bold" :class="usingLive ? 'bg-emerald-100 text-emerald-800' : 'bg-surface-container-highest text-on-surface-variant'">
                  <span class="w-1.5 h-1.5 rounded-full" :class="usingLive ? 'bg-emerald-500 animate-pulse' : 'bg-on-surface-variant/40'"></span>{{ usingLive ? '真 Critic' : '規則估計' }}
                </span>
              </div>
              <div class="mt-3"><GaugeBar :value="shownPmis" :threshold="THRESHOLD" /></div>
              <button v-if="live.online" @click="scoreLive" :disabled="liveBusy" class="mt-5 w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-[12px] font-bold bg-primary text-white rounded-lg hover:bg-on-surface-variant transition-colors disabled:opacity-50">
                <span class="material-symbols-outlined text-base">{{ liveBusy ? 'hourglass_empty' : 'sensors' }}</span>{{ liveBusy ? '評分中…' : '送真 Critic 評分' }}
              </button>
            </div>

            <!-- scrollable controls grouped by category -->
            <div class="max-h-[calc(100vh-15rem)] overflow-y-auto px-4 py-3 space-y-4">
              <div v-for="g in CONTROL_GROUPS" :key="g.cat">
                <div class="flex items-center gap-2 mb-2">
                  <span class="w-2 h-2 rounded-full" :style="{ background: g.accent }"></span>
                  <span class="font-body-sm font-bold text-[13px]" :style="{ color: g.accent }">{{ g.zh }}</span>
                </div>
                <div class="space-y-2.5 pl-1">
                  <template v-for="it in g.items" :key="it.toggle">
                    <div v-if="SLIDERS.has(it.toggle)">
                      <div class="flex justify-between items-center mb-1">
                        <span class="text-[12px]" :title="it.types.map(t=>t.zh).join('、')">
                          {{ SLIDER_LABEL[it.toggle] }}<span v-if="it.types.length>1" class="text-on-surface-variant"> ×{{ it.types.length }}</span>
                        </span>
                        <span class="font-data-sm text-[11px]" :class="(it.toggle==='keep'? c.keep<6 : it.toggle==='aspect' ? (c.aspect<0.7||c.aspect>3.2) : c[it.toggle]>0) ? 'text-error' : 'text-on-surface-variant'">
                          {{ it.toggle==='aspect' ? c.aspect.toFixed(1) : it.toggle==='keep' ? c.keep+'/6' : c[it.toggle] }}
                        </span>
                      </div>
                      <input v-model.number="c[it.toggle]" type="range" :min="sliderMin(it.toggle)" :max="sliderMax(it.toggle)" :step="sliderStep(it.toggle)"
                        class="w-full h-2 bg-surface-container rounded-full appearance-none cursor-pointer accent-cyan-600" />
                    </div>
                    <label v-else class="flex items-center gap-2 cursor-pointer text-[12px]" :title="it.primary.desc_zh">
                      <input type="checkbox" v-model="c[it.toggle]" class="accent-cyan-600 w-4 h-4 shrink-0" />
                      <span>{{ it.primary.zh }}</span>
                    </label>
                  </template>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- context_omission comparison -->
    <section class="space-y-6">
      <div class="text-center space-y-2">
        <div class="inline-block px-3 py-1 bg-surface-container-highest font-kicker text-kicker uppercase rounded-full">策略對比<span class="en"> (Strategy comparison)</span></div>
        <h2 class="font-headline-md text-headline-md text-primary">脈絡缺失<span class="en text-on-surface-variant font-normal"> (Context omission)</span></h2>
      </div>
      <ComparisonFrame honest-label-zh="誠實" mis-label-zh="誤導">
        <template #honest><div class="w-full p-2"><LineChart :series="[{ label: '完整序列 (Full series)', color: '#059669', points: [[0,3],[1,5],[2,7],[3,6],[4,4],[5,2]] }]" :x-domain="[0,5]" :y-domain="[0,8]" :x-ticks="[0,1,2,3,4,5]" :y-ticks="[0,2,4,6,8]" :height="220" /></div></template>
        <template #misleading><div class="w-full p-2"><LineChart :series="[{ label: '只畫前半段 (First half only)', color: '#dc2626', points: [[0,3],[1,5],[2,7]] }]" :x-domain="[0,5]" :y-domain="[0,8]" :x-ticks="[0,1,2,3,4,5]" :y-ticks="[0,2,4,6,8]" :height="220" /></div></template>
      </ComparisonFrame>
      <div class="flex items-center justify-center gap-3 -mt-2"><span class="font-data-sm text-data-sm text-error bg-error/10 px-2 py-0.5 rounded">context_omission</span></div>
      <div class="bg-surface-container p-6 rounded-lg border-l-4 border-primary">
        <p class="font-headline-md text-headline-md text-primary">只畫前半段，跌勢被裁掉 —— 一字未改，結論卻相反。</p>
        <p class="en text-body-sm text-on-surface-variant mt-2 italic">(Plot only the first half — the decline vanishes; not one datum changed, the conclusion flips.)</p>
      </div>
    </section>

    <!-- Why hard -->
    <section class="space-y-6">
      <h2 class="font-headline-lg text-headline-lg text-primary text-center">為什麼自動偵測很難？<span class="en text-on-surface-variant font-normal"> (Why it's hard)</span></h2>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-gutter">
        <div class="p-card-padding bg-white border border-outline-variant rounded-xl hover:shadow-lg transition-all">
          <span class="material-symbols-outlined text-accent-hook text-3xl mb-4 block">visibility</span>
          <h3 class="font-headline-md text-headline-md text-primary mb-2">人眼難辨<span class="en text-body-sm opacity-50 block font-normal"> (Humans struggle)</span></h3>
          <p class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">人類視覺系統高度依賴相對位置與面積讀圖，截斷軸等手段正是利用這種感知捷思來誤導大腦。</p>
        </div>
        <div class="p-card-padding bg-white border border-outline-variant rounded-xl hover:shadow-lg transition-all">
          <span class="material-symbols-outlined text-accent-hook text-3xl mb-4 block">smart_toy</span>
          <h3 class="font-headline-md text-headline-md text-primary mb-2">機器也弱<span class="en text-body-sm opacity-50 block font-normal"> (Machines too)</span></h3>
          <p class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">目前主流 7B 視覺模型只有約 40% 偵測準確率；從合成數據轉移到真實世界測試時表現驟降 56pp。</p>
        </div>
        <div class="p-card-padding bg-white border border-outline-variant rounded-xl hover:shadow-lg transition-all">
          <span class="material-symbols-outlined text-accent-hook text-3xl mb-4 block">gavel</span>
          <h3 class="font-headline-md text-headline-md text-primary mb-2">生成端無守門<span class="en text-body-sm opacity-50 block font-normal"> (No gatekeeper)</span></h3>
          <p class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">大型語言模型目前僅對使用者要求負責，系統中缺乏訊號告知它「這樣畫會誤導讀者」。</p>
        </div>
      </div>
    </section>

    <TakeawayBar accent="accent-hook">誤導是渲染層的選擇，不是資料造假 —— 這就是為什麼偵測器必須看圖。<span class="en"> (Misleadingness lives in the rendering, not the data — which is why the detector must see the chart.)</span></TakeawayBar>
  </div>
</template>

<style scoped>
.fade-enter-active, .fade-leave-active { transition: opacity .25s ease, transform .25s ease; }
.fade-enter-from, .fade-leave-to { opacity: 0; transform: translateY(-4px); }
</style>
