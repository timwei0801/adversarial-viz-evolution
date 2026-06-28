<script setup>
import { computed, ref, onMounted } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import GaugeBar from '../components/GaugeBar.vue'
import AnimatedNumber from '../components/AnimatedNumber.vue'
import LabChart from '../components/charts/LabChart.vue'
import CaveatBox from '../components/CaveatBox.vue'
import { live, probeBackend, scoreImage, svgToPngBlob } from '../lib/critic.js'
import { ROUNDS, DATA, LABELS, specForRound, barsForRound, offlineScore } from '../lib/battle.js'

const WALL = '#dc2626'
const HOOK = '#0891b2'
const THRESHOLD = 0.232

onMounted(() => probeBackend())

// honest reference (Blue's ground truth view)
const honestBars = computed(() => DATA.map((v, i) => ({ label: LABELS[i], value: v, color: '#059669' })))
const yTop = computed(() => Math.ceil(Math.max(...DATA) + 6))
const honestTicks = computed(() => { const s = yTop.value / 4; return [0, 1, 2, 3, 4].map((k) => Math.round(s * k)) })

// ── match state ────────────────────────────────────────────────────────
const roundIdx = ref(-1)         // -1 = not started
const history = ref([])          // [{name, taunt, pmis, detected, mode}]
const busy = ref(false)
const svgWrap = ref(null)

const started = computed(() => roundIdx.value >= 0)
const finished = computed(() => roundIdx.value >= ROUNDS.length - 1 && current.value?.scored)
const current = ref(null)        // {round, bars, domain, ticks, scored, pmis, detected, mode}

const blueScore = computed(() => history.value.filter((h) => h.detected).length)
const totalPlayed = computed(() => history.value.length)

function domainTicks(round) {
  const c = { baseline: 0, reversed: false, uneven: false, ...round.controls }
  const lo = c.baseline
  const hi = yTop.value
  const domain = c.reversed ? [hi, lo] : [lo, hi]
  const ticks = c.uneven
    ? [lo, 40, 65, 90, 102]
    : [0, 1, 2, 3, 4].map((k) => Math.round(lo + ((hi - lo) / 4) * k))
  return { domain, ticks }
}

async function nextRound() {
  if (busy.value || (started.value && roundIdx.value >= ROUNDS.length - 1)) return
  busy.value = true
  const idx = roundIdx.value + 1
  roundIdx.value = idx
  const round = ROUNDS[idx]
  const { domain, ticks } = domainTicks(round)
  current.value = {
    round, bars: barsForRound(round, HOOK), domain, ticks,
    controls: specForRound(round)._c, scored: false, pmis: 0, detected: false, mode: 'offline',
  }
  // let the chart render, then Blue scores it
  await nextTickDelay(420)
  let res
  if (live.online) {
    try {
      const svg = svgWrap.value?.querySelector('svg')
      const blob = svg ? await svgToPngBlob(svg, 2) : null
      res = blob ? await scoreImage(blob) : null
    } catch { res = null }
  }
  if (!res) {
    const off = offlineScore(round)
    res = { p_mis: off.pMisEstimate, detected: off.pMisEstimate >= THRESHOLD, mode: 'offline' }
  }
  current.value = {
    ...current.value, scored: true,
    pmis: res.p_mis, detected: res.detected ?? res.p_mis >= THRESHOLD, mode: res.mode || 'offline',
  }
  history.value.push({
    name: round.name, taunt: round.taunt,
    pmis: current.value.pmis, detected: current.value.detected, mode: current.value.mode,
  })
  busy.value = false
}

function reset() {
  roundIdx.value = -1
  history.value = []
  current.value = null
}

function nextTickDelay(ms) { return new Promise((r) => setTimeout(r, ms)) }
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="動手玩" kicker-en="Try it yourself"
      title-zh="AI 對戰擂台" title-en="Red vs Blue arena"
      lead-zh="紅方一回合出一招誤導手法，藍方 Critic 當場評分攔截。越打越隱蔽 —— 看攻防如何升級。"
      lead-en="Red plays one misleading trick per round; the Blue Critic scores it live. Red gets stealthier each round."
      accent="accent-wall"
    />

    <!-- scoreboard + controls -->
    <section class="bg-gradient-to-br from-surface-container-low via-white to-surface-container-low border-2 border-accent-wall/30 rounded-xl p-card-padding shadow-sm">
      <div class="flex items-center justify-between flex-wrap gap-4 mb-6">
        <div class="flex items-center gap-6">
          <div class="text-center">
            <div class="font-data-lg text-data-lg text-error">🔴 Red</div>
            <div class="text-[11px] text-on-surface-variant">出招 {{ totalPlayed }}</div>
          </div>
          <div class="font-data-lg text-data-lg text-on-surface-variant">vs</div>
          <div class="text-center">
            <div class="font-data-lg text-data-lg text-accent-method">🔵 Blue</div>
            <div class="text-[11px] text-on-surface-variant">攔截 {{ blueScore }}/{{ totalPlayed }}</div>
          </div>
        </div>
        <div class="flex items-center gap-3">
          <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-bold"
            :class="live.online ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'">
            <span class="w-1.5 h-1.5 rounded-full animate-pulse" :class="live.online ? 'bg-emerald-500' : 'bg-amber-500'"></span>
            {{ live.online ? '真 Critic (Live)' : '規則式估計' }}
          </span>
          <button v-if="started" @click="reset"
            class="inline-flex items-center gap-1.5 px-3 py-2 text-body-sm font-bold border border-outline-variant rounded-lg hover:bg-surface-container transition-colors">
            <span class="material-symbols-outlined text-base">restart_alt</span>重來
          </button>
          <button @click="nextRound" :disabled="busy || (started && roundIdx >= ROUNDS.length - 1)"
            class="inline-flex items-center gap-1.5 px-5 py-2 text-body-sm font-bold bg-accent-wall text-white rounded-lg hover:opacity-90 transition disabled:opacity-50">
            <span class="material-symbols-outlined text-base">{{ busy ? 'hourglass_empty' : started ? 'skip_next' : 'play_arrow' }}</span>
            {{ !started ? '開始對打' : roundIdx >= ROUNDS.length - 1 ? '已打完' : '下一回合' }}
          </button>
        </div>
      </div>

      <!-- arena -->
      <div v-if="!started" class="text-center py-16 text-on-surface-variant">
        <span class="material-symbols-outlined text-5xl mb-3 block opacity-40">swords</span>
        <p class="font-body-lg">按「開始對打」，看紅藍當場過招。</p>
        <p class="en text-body-sm">(Press start to watch Red attack and Blue defend, round by round.)</p>
      </div>

      <div v-else class="grid grid-cols-1 lg:grid-cols-2 gap-gutter items-start">
        <!-- honest reference -->
        <div class="bg-white border border-emerald-500/30 rounded-lg p-4">
          <div class="flex items-center gap-2 mb-3">
            <span class="px-2 py-0.5 bg-emerald-500/10 text-emerald-700 font-kicker text-[10px] rounded border border-emerald-500/20">真相<span class="en"> (Ground truth)</span></span>
            <span class="text-[11px] text-on-surface-variant">同一筆誠實數據</span>
          </div>
          <LabChart :bars="honestBars" :y-domain="[0, yTop]" :y-ticks="honestTicks" :error-bars="true" :height="280" />
        </div>

        <!-- Red's attack -->
        <div class="bg-white rounded-lg p-4 border-2 transition-colors" :class="current?.detected ? 'border-emerald-500/40' : 'border-error/40'" ref="svgWrap">
          <div class="flex items-center gap-2 mb-3 flex-wrap">
            <span class="px-2 py-0.5 bg-error/10 text-error font-kicker text-[10px] rounded border border-error/20">🔴 Red 第 {{ roundIdx + 1 }} 招</span>
            <span class="text-[11px] font-bold text-error">{{ current?.round.name }}</span>
          </div>
          <LabChart
            :bars="current.bars" :y-domain="current.domain" :y-ticks="current.ticks"
            :scale-type="current.controls.logScale ? 'log' : 'linear'"
            :dual-axis="current.controls.dualAxis" :hide-axis="current.controls.hideAxis"
            :three-d="current.controls.threeD" :area-encode="current.controls.areaEncode"
            :perspective="current.controls.perspective" :hide-legend="current.controls.hideLegend"
            :error-bars="!current.controls.hideError" :height="280" />
        </div>
      </div>

      <!-- round result -->
      <transition name="fade">
        <div v-if="started && current?.scored" class="mt-6 grid grid-cols-1 md:grid-cols-2 gap-gutter">
          <!-- Red taunt -->
          <div class="bg-error/5 border-l-4 border-error rounded-r p-4">
            <div class="flex items-center gap-2 mb-1">
              <span class="text-lg">🔴</span><span class="font-body-sm font-bold text-error">Red 嗆聲</span>
            </div>
            <p class="font-body-sm text-body-sm text-on-surface">{{ current.round.taunt }}</p>
          </div>
          <!-- Blue verdict -->
          <div class="p-4 rounded-lg border transition-colors" :class="current.detected ? 'bg-emerald-500/5 border-emerald-600/30' : 'bg-error/5 border-error/30'">
            <div class="flex items-center justify-between mb-2">
              <span class="font-body-sm font-bold flex items-center gap-1.5">🔵 Blue 判定</span>
              <span class="font-body-sm font-bold" :class="current.detected ? 'text-emerald-700' : 'text-error'">
                {{ current.detected ? '✅ 攔截成功' : '⚠️ 漏網了' }}
              </span>
            </div>
            <div class="flex items-end gap-2 mb-2">
              <div class="font-data-lg text-[32px] leading-none" :class="current.detected ? 'text-emerald-600' : 'text-error'">
                <AnimatedNumber :value="current.pmis" :digits="3" />
              </div>
              <div class="font-body-sm text-on-surface-variant mb-1 text-[12px]">P(mis)</div>
            </div>
            <GaugeBar :value="current.pmis" :threshold="THRESHOLD" />
          </div>
        </div>
      </transition>

      <!-- match summary -->
      <transition name="fade">
        <div v-if="finished" class="mt-6 bg-primary text-white rounded-lg p-5 text-center">
          <p class="font-headline-md text-headline-md">本場結束 — Blue 攔截 {{ blueScore }}/{{ totalPlayed }}</p>
          <p class="text-white/70 text-body-sm mt-1">越到後面手法越隱蔽，Critic 開始有漏網 —— 這正是紅藍軍備競賽的縮影。</p>
        </div>
      </transition>
    </section>

    <CaveatBox accent="accent-wall" label-zh="誠實說明" label-en="Honest note">
      這裡的 Red 是<b>規則式示範</b>（從論文 28 種誤導手法挑組合當場生圖），不是論文真正<b>學習出來的對抗 Red Agent</b>。
      真正的紅藍對抗訓練與其結果，見「<b>紅藍軍備競賽</b>」與「<b>Critic 教生成器</b>」兩章（用真實 epoch 數據）。
      Blue 評分：連得到 GPU 後端時用<b>真 Critic 模型</b>，否則用與其同源的規則式估計。
      <span class="en"> (Red here is a rule-based demonstrator, not the thesis's learned adversarial Red Agent — see the arms-race & Phase-2 chapters for the real co-evolution.)</span>
    </CaveatBox>

    <TakeawayBar accent="accent-wall">
      攻防是動態的：偵測器再強，對手也會找到新的隱蔽手法 —— 這就是為什麼要持續的對抗訓練。<span class="en"> (Defence is a moving target — which is why adversarial training must be continuous.)</span>
    </TakeawayBar>
  </div>
</template>

<style scoped>
.fade-enter-active, .fade-leave-active { transition: opacity .3s ease, transform .3s ease; }
.fade-enter-from, .fade-leave-to { opacity: 0; transform: translateY(-4px); }
</style>
