<script setup>
// MERGED page: 紅藍對抗 = arms-race trajectory (real data) + live battle.
import { computed, ref, onMounted } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import StatCard from '../components/StatCard.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import GaugeBar from '../components/GaugeBar.vue'
import AnimatedNumber from '../components/AnimatedNumber.vue'
import LineChart from '../components/charts/LineChart.vue'
import LabChart from '../components/charts/LabChart.vue'
import CaveatBox from '../components/CaveatBox.vue'
import armsrace from '../data/armsrace.json'
import { live, probeBackend, scoreImage, svgToPngBlob } from '../lib/critic.js'
import { ROUNDS, DATA, LABELS, specForRound, barsForRound, offlineScore } from '../lib/battle.js'

const HOOK = '#0891b2'
const THRESHOLD = 0.232

// ── arms-race trajectory (real v15 dual-GRPO data) ──────────────────────
const epochs = armsrace.epochs
const parse = armsrace.parse
const top1 = armsrace.top1_share
const currentIdx = ref(9)
const currentEpoch = computed(() => epochs[currentIdx.value])
const currentParse = computed(() => parse[currentIdx.value])
const currentTop1 = computed(() => top1[currentIdx.value])
const series = computed(() => [
  { label: 'Blue 解析/偵測成功率 (parse rate)', color: '#0d9488', points: epochs.map((e, i) => [e, parse[i]]) },
  { label: 'Red top-1 攻擊組合佔比 (top-1 share)', color: '#dc2626', points: epochs.map((e, i) => [e, top1[i]]) },
])
const comboKeys = Object.keys(armsrace.combo_at_epoch).map(Number).sort((a, b) => a - b)
const currentCombo = computed(() => {
  let key = comboKeys[0]
  for (const k of comboKeys) if (k <= currentEpoch.value) key = k
  return armsrace.combo_at_epoch[String(key)]
})

// ── live battle ─────────────────────────────────────────────────────────
onMounted(() => probeBackend())
const honestBars = computed(() => DATA.map((v, i) => ({ label: LABELS[i], value: v, color: '#059669' })))
const yTop = computed(() => Math.ceil(Math.max(...DATA) + 6))
const honestTicks = computed(() => { const s = yTop.value / 4; return [0, 1, 2, 3, 4].map((k) => Math.round(s * k)) })

const roundIdx = ref(-1)
const history = ref([])
const busy = ref(false)
const svgWrap = ref(null)
const current = ref(null)
const started = computed(() => roundIdx.value >= 0)
const finished = computed(() => roundIdx.value >= ROUNDS.length - 1 && current.value?.scored)
const blueScore = computed(() => history.value.filter((h) => h.detected).length)
const totalPlayed = computed(() => history.value.length)

function domainTicks(round) {
  const c = { baseline: 0, reversed: false, uneven: false, ...round.controls }
  const lo = c.baseline, hi = yTop.value
  const domain = c.reversed ? [hi, lo] : [lo, hi]
  const ticks = c.uneven ? [lo, 40, 65, 90, 102] : [0, 1, 2, 3, 4].map((k) => Math.round(lo + ((hi - lo) / 4) * k))
  return { domain, ticks }
}
async function nextRound() {
  if (busy.value || (started.value && roundIdx.value >= ROUNDS.length - 1)) return
  busy.value = true
  const idx = roundIdx.value + 1
  roundIdx.value = idx
  const round = ROUNDS[idx]
  const { domain, ticks } = domainTicks(round)
  current.value = { round, bars: barsForRound(round, HOOK), domain, ticks, controls: specForRound(round)._c, scored: false, pmis: 0, detected: false, mode: 'offline' }
  await new Promise((r) => setTimeout(r, 420))
  let res
  if (live.online) {
    try {
      const svg = svgWrap.value?.querySelector('svg')
      const blob = svg ? await svgToPngBlob(svg, 2) : null
      res = blob ? await scoreImage(blob) : null
    } catch { res = null }
  }
  if (!res) { const off = offlineScore(round); res = { p_mis: off.pMisEstimate, detected: off.pMisEstimate >= THRESHOLD, mode: 'offline' } }
  current.value = { ...current.value, scored: true, pmis: res.p_mis, detected: res.detected ?? res.p_mis >= THRESHOLD, mode: res.mode || 'offline' }
  history.value.push({ name: round.name, pmis: current.value.pmis, detected: current.value.detected })
  busy.value = false
}
function reset() { roundIdx.value = -1; history.value = []; current.value = null }
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="方法 · Phase 1" kicker-en="Method · Phase 1"
      title-zh="紅藍對抗" title-en="Red–Blue adversarial training"
      lead-zh="Red 不斷生新攻擊、Blue 不斷學會偵測。先看真實訓練的共演化軌跡，再親手讓兩方當場對打。"
      lead-en="Red invents attacks, Blue learns to catch them. See the real co-evolution trajectory, then play a live round-by-round duel."
      accent="accent-method"
    />

    <!-- PART 1 — real training trajectory -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-gutter">
      <div class="lg:col-span-8 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-6">
        <div class="flex justify-between items-center flex-wrap gap-3">
          <h3 class="font-headline-md text-headline-md text-primary">真實訓練軌跡<span class="en text-on-surface-variant"> (Real training trajectory · v15 dual-GRPO)</span></h3>
          <div class="flex items-center gap-4">
            <div class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full" style="background:#dc2626"></span><span class="font-body-sm text-on-surface-variant">Red</span></div>
            <div class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full" style="background:#0d9488"></span><span class="font-body-sm text-on-surface-variant">Blue</span></div>
          </div>
        </div>
        <LineChart :series="series" :x-domain="[0, 28]" :y-domain="[0, 1]" :x-ticks="[0,4,8,12,16,20,24,28]" :y-ticks="[0,0.25,0.5,0.75,1]" x-label="訓練回合 Epoch" :height="300" />
        <div class="flex flex-col gap-2 pt-1">
          <div class="flex justify-between font-data-sm text-data-sm text-on-surface-variant">
            <span>Epoch {{ epochs[0] }}</span>
            <span class="font-bold text-accent-method">Epoch: {{ currentEpoch }}</span>
            <span>Epoch {{ epochs[epochs.length - 1] }}</span>
          </div>
          <input v-model.number="currentIdx" type="range" :min="0" :max="epochs.length - 1" step="1" class="w-full h-1.5 bg-surface-container rounded-full appearance-none cursor-pointer accent-cyan-600" />
        </div>
      </div>
      <div class="lg:col-span-4 flex flex-col gap-gutter">
        <StatCard :value="currentParse.toFixed(2)" caption-zh="解析成功率（當前回合）" caption-en="parse rate at this epoch" accent="accent-method" />
        <StatCard :value="currentTop1.toFixed(2)" caption-zh="Top-1 攻擊組合佔比（當前回合）" caption-en="top-1 attack-combo share" accent="accent-method" />
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex-1">
          <div class="flex items-center gap-2 mb-3"><span class="material-symbols-outlined text-error">warning</span><span class="font-headline-md text-headline-md text-primary">當前攻擊組合</span></div>
          <div class="flex flex-wrap gap-2">
            <code v-for="tag in currentCombo" :key="tag" class="bg-error/10 text-error px-2 py-1 text-[11px] font-data-sm rounded border border-error/20">{{ tag }}</code>
          </div>
        </div>
      </div>
    </section>
    <div class="flex items-start gap-3 text-on-surface-variant border-t border-outline-variant pt-4">
      <span class="material-symbols-outlined text-sm mt-0.5">info</span>
      <p class="font-body-sm italic">曲線錨定真實端點（parse 0.13→0.90；Red top-1 0.408），每回合形狀為示意。三個機制：可學習性獎勵、多樣性壓力、課程學習。<span class="en opacity-70"> (Anchored to real v15 endpoints; three mechanisms: learnability reward, diversity pressure, curriculum.)</span></p>
    </div>

    <!-- PART 2 — live battle -->
    <section class="bg-gradient-to-br from-surface-container-low via-white to-surface-container-low border-2 border-accent-wall/30 rounded-xl p-card-padding shadow-sm">
      <div class="flex items-center justify-between flex-wrap gap-4 mb-5">
        <div>
          <div class="inline-block px-3 py-1 bg-accent-wall/10 text-accent-wall font-kicker text-kicker uppercase rounded-full mb-1">動手玩<span class="en"> (Try it)</span></div>
          <h3 class="font-headline-lg text-headline-lg text-primary">AI 對戰擂台<span class="en text-on-surface-variant font-normal"> (Live arena)</span></h3>
        </div>
        <div class="flex items-center gap-3">
          <div class="text-center"><div class="font-data-lg text-data-lg text-error">🔴 {{ totalPlayed }}</div><div class="text-[10px] text-on-surface-variant">出招</div></div>
          <div class="text-center"><div class="font-data-lg text-data-lg text-accent-method">🔵 {{ blueScore }}/{{ totalPlayed }}</div><div class="text-[10px] text-on-surface-variant">攔截</div></div>
          <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-bold" :class="live.online ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'">
            <span class="w-1.5 h-1.5 rounded-full animate-pulse" :class="live.online ? 'bg-emerald-500' : 'bg-amber-500'"></span>{{ live.online ? '真 Critic' : '規則估計' }}
          </span>
          <button v-if="started" @click="reset" class="inline-flex items-center gap-1.5 px-3 py-2 text-body-sm font-bold border border-outline-variant rounded-lg hover:bg-surface-container transition-colors"><span class="material-symbols-outlined text-base">restart_alt</span>重來</button>
          <button @click="nextRound" :disabled="busy || (started && roundIdx >= ROUNDS.length - 1)" class="inline-flex items-center gap-1.5 px-5 py-2 text-body-sm font-bold bg-accent-wall text-white rounded-lg hover:opacity-90 transition disabled:opacity-50">
            <span class="material-symbols-outlined text-base">{{ busy ? 'hourglass_empty' : started ? 'skip_next' : 'play_arrow' }}</span>{{ !started ? '開始對打' : roundIdx >= ROUNDS.length - 1 ? '已打完' : '下一回合' }}
          </button>
        </div>
      </div>

      <div v-if="!started" class="text-center py-12 text-on-surface-variant">
        <span class="material-symbols-outlined text-5xl mb-3 block opacity-40">swords</span>
        <p class="font-body-lg">按「開始對打」，看紅藍當場過招、越打越隱蔽。</p>
      </div>

      <div v-else class="grid grid-cols-1 lg:grid-cols-2 gap-gutter items-start">
        <div class="bg-white border border-emerald-500/30 rounded-lg p-4">
          <div class="flex items-center gap-2 mb-3"><span class="px-2 py-0.5 bg-emerald-500/10 text-emerald-700 font-kicker text-[10px] rounded border border-emerald-500/20">真相<span class="en"> (Truth)</span></span></div>
          <LabChart :bars="honestBars" :y-domain="[0, yTop]" :y-ticks="honestTicks" :error-bars="true" :height="260" />
        </div>
        <div class="bg-white rounded-lg p-4 border-2 transition-colors" :class="current?.detected ? 'border-emerald-500/40' : 'border-error/40'" ref="svgWrap">
          <div class="flex items-center gap-2 mb-3 flex-wrap"><span class="px-2 py-0.5 bg-error/10 text-error font-kicker text-[10px] rounded border border-error/20">🔴 第 {{ roundIdx + 1 }} 招</span><span class="text-[11px] font-bold text-error">{{ current?.round.name }}</span></div>
          <LabChart :bars="current.bars" :y-domain="current.domain" :y-ticks="current.ticks" :scale-type="current.controls.logScale ? 'log' : 'linear'" :dual-axis="current.controls.dualAxis" :hide-axis="current.controls.hideAxis" :three-d="current.controls.threeD" :area-encode="current.controls.areaEncode" :perspective="current.controls.perspective" :hide-legend="current.controls.hideLegend" :error-bars="!current.controls.hideError" :height="260" />
        </div>
      </div>

      <transition name="fade">
        <div v-if="started && current?.scored" class="mt-5 grid grid-cols-1 md:grid-cols-2 gap-gutter">
          <div class="bg-error/5 border-l-4 border-error rounded-r p-4"><div class="flex items-center gap-2 mb-1"><span class="text-lg">🔴</span><span class="font-body-sm font-bold text-error">Red 嗆聲</span></div><p class="font-body-sm text-body-sm text-on-surface">{{ current.round.taunt }}</p></div>
          <div class="p-4 rounded-lg border transition-colors" :class="current.detected ? 'bg-emerald-500/5 border-emerald-600/30' : 'bg-error/5 border-error/30'">
            <div class="flex items-center justify-between mb-2"><span class="font-body-sm font-bold">🔵 Blue 判定</span><span class="font-body-sm font-bold" :class="current.detected ? 'text-emerald-700' : 'text-error'">{{ current.detected ? '✅ 攔截成功' : '⚠️ 漏網了' }}</span></div>
            <div class="flex items-end gap-2 mb-2"><div class="font-data-lg text-[30px] leading-none" :class="current.detected ? 'text-emerald-600' : 'text-error'"><AnimatedNumber :value="current.pmis" :digits="3" /></div><div class="font-body-sm text-on-surface-variant mb-1 text-[12px]">P(mis)</div></div>
            <GaugeBar :value="current.pmis" :threshold="THRESHOLD" />
          </div>
        </div>
      </transition>
      <transition name="fade">
        <div v-if="finished" class="mt-5 bg-primary text-white rounded-lg p-4 text-center">
          <p class="font-headline-md text-headline-md">本場 — Blue 攔截 {{ blueScore }}/{{ totalPlayed }}</p>
          <p class="text-white/70 text-body-sm mt-1">越到後面手法越隱蔽，Critic 開始有漏網 —— 軍備競賽的縮影。</p>
        </div>
      </transition>
    </section>

    <CaveatBox accent="accent-wall" label-zh="誠實說明" label-en="Honest note">
      擂台的 Red 是<b>規則式示範</b>（從 28 種手法挑組合當場生圖），不是論文真正<b>學習出來的對抗 Red Agent</b>；上方軌跡才是真實 v15 對抗訓練數據。Blue 評分：連得到 GPU 後端用<b>真 Critic</b>，否則用同源規則式估計。
      <span class="en"> (The arena's Red is a rule-based demo; the trajectory above is the real learned co-evolution.)</span>
    </CaveatBox>

    <TakeawayBar accent="accent-method">
      攻防是動態的：偵測器再強，對手也會找到新的隱蔽手法 —— 這就是為什麼要持續對抗訓練。<span class="en"> (Defence is a moving target — which is why adversarial training must be continuous.)</span>
    </TakeawayBar>
  </div>
</template>

<style scoped>
.fade-enter-active, .fade-leave-active { transition: opacity .3s ease, transform .3s ease; }
.fade-enter-from, .fade-leave-to { opacity: 0; transform: translateY(-4px); }
</style>
