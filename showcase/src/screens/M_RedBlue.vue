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
import ChartReveal from '../components/ChartReveal.vue'
import armsrace from '../data/armsrace.json'
import { live, probeBackend, scoreImage, svgToPngBlob } from '../lib/critic.js'
import { DATA, LABELS, MOVES, MOVE_CATS, freshBase, buildPlayerSpec, scorePlayerOffline } from '../lib/battle.js'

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

// ── 你來當 Red：互動擂台 ──────────────────────────────────────────────────
onMounted(() => probeBackend())

// per-match base dataset (random each match). Seed from a counter so it's
// deterministic within a match but changes when you 重新洗牌. (No Math.random
// dependency issues here — this is the browser.)
const seedCounter = ref(1)
const base = ref(freshBase(7))               // honest "truth" chart for this match
const honestBars = computed(() => base.value.data.map((v, i) => ({ label: base.value.labels[i], value: v, color: '#059669' })))
const honestTop = computed(() => Math.ceil(Math.max(...base.value.data) + 6))
const honestTicks = computed(() => { const s = honestTop.value / 4; return [0, 1, 2, 3, 4].map((k) => Math.round(s * k)) })

// moves grouped for the picker
const MOVE_GROUPS = Object.entries(MOVE_CATS).map(([cat, info]) => ({
  cat, ...info, moves: MOVES.filter((m) => m.cat === cat),
}))

// player selection + live preview
const picked = ref(new Set())
const pickedCount = computed(() => picked.value.size)
function toggleMove(key) {
  const s = new Set(picked.value)
  s.has(key) ? s.delete(key) : s.add(key)
  picked.value = s
}
function clearMoves() { picked.value = new Set() }

// live-built chart from current selection (updates as you tick boxes)
const built = computed(() => buildPlayerSpec([...picked.value], base.value))

const busy = ref(false)
const svgWrap = ref(null)
const current = ref(null)              // last scored attempt
const history = ref([])                // [{ pmis, detected, genuinelyMisleading, win, moves }]

const totalPlayed = computed(() => history.value.length)
const blueCaught = computed(() => history.value.filter((h) => h.detected).length)
const playerWins = computed(() => history.value.filter((h) => h.win).length)

async function fire() {
  if (busy.value || pickedCount.value === 0) return
  busy.value = true
  const keys = [...picked.value]
  const built0 = buildPlayerSpec(keys, base.value)
  // small suspense beat
  current.value = { scored: false, pmis: 0 }
  await new Promise((r) => setTimeout(r, 480))

  let res = null
  if (live.online) {
    // real Critic: rasterise the rendered SVG and score the actual pixels
    try {
      const svg = svgWrap.value?.querySelector('svg')
      const blob = svg ? await svgToPngBlob(svg, 2) : null
      const r = blob ? await scoreImage(blob) : null
      if (r) res = { pmis: r.p_mis, detected: r.detected ?? r.p_mis >= THRESHOLD, mode: 'real' }
    } catch { res = null }
  }
  // offline linter estimate fallback (also tells us if it's GENUINELY misleading)
  const off = scorePlayerOffline(keys, built0.spec)
  if (!res) res = { pmis: off.pMisEstimate, detected: off.pMisEstimate >= THRESHOLD, mode: 'offline' }

  const genuinelyMisleading = off.genuinelyMisleading
  // PLAYER WIN = the chart really misleads (real linter findings) but Blue missed it
  const win = genuinelyMisleading && !res.detected

  current.value = {
    scored: true, pmis: res.pmis, detected: res.detected, mode: res.mode,
    genuinelyMisleading, win,
    moves: keys.map((k) => MOVES.find((m) => m.key === k)?.zh).filter(Boolean),
  }
  history.value.push({ pmis: res.pmis, detected: res.detected, genuinelyMisleading, win })
  busy.value = false

  // round over → auto-deal a fresh dataset + clear the selection so the next
  // attempt starts from a new honest chart. The result card above stays (it reads
  // from `current`), only the "yours" preview + picker reset.
  setTimeout(() => {
    if (busy.value) return // a new attempt already started; don't stomp it
    seedCounter.value += 1
    base.value = freshBase(seedCounter.value * 1009 + 7)
    picked.value = new Set()
  }, 1400)
}

function reshuffle() {
  seedCounter.value += 1
  base.value = freshBase(seedCounter.value * 1009 + 7)
  current.value = null
}
function resetMatch() {
  history.value = []
  current.value = null
  picked.value = new Set()
  reshuffle()
}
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
    <section v-reveal class="grid grid-cols-1 lg:grid-cols-12 gap-gutter">
      <div class="lg:col-span-8 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-6">
        <div class="flex justify-between items-center flex-wrap gap-3">
          <h3 class="font-headline-md text-headline-md text-primary">真實訓練軌跡<span class="en text-on-surface-variant"> (Real training trajectory · v15 dual-GRPO)</span></h3>
          <div class="flex items-center gap-4">
            <div class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full" style="background:#dc2626"></span><span class="font-body-sm text-on-surface-variant">Red</span></div>
            <div class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full" style="background:#0d9488"></span><span class="font-body-sm text-on-surface-variant">Blue</span></div>
          </div>
        </div>
        <ChartReveal>
          <LineChart :series="series" :x-domain="[0, 28]" :y-domain="[0, 1]" :x-ticks="[0,4,8,12,16,20,24,28]" :y-ticks="[0,0.25,0.5,0.75,1]" x-label="訓練回合 Epoch" :height="300" />
        </ChartReveal>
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
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex-1 hover-lift">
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

    <!-- PART 2 — 你來當 Red：互動擂台 -->
    <section v-reveal class="bg-gradient-to-br from-surface-container-low via-white to-surface-container-low border-2 border-accent-wall/30 rounded-xl p-card-padding shadow-sm">
      <div class="flex items-center justify-between flex-wrap gap-4 mb-5">
        <div>
          <div class="inline-block px-3 py-1 bg-accent-wall/10 text-accent-wall font-kicker text-kicker uppercase rounded-full mb-1">換你出招<span class="en"> (You play Red)</span></div>
          <h3 class="font-headline-lg text-headline-lg text-primary">你來當 Red，騙得過 AI 嗎？<span class="en text-on-surface-variant font-normal"> (Can you fool the Critic?)</span></h3>
          <p class="font-body-sm text-on-surface-variant mt-1 max-w-2xl">勾選誤導手法把右圖變造成誤導圖，再送 Blue Critic 評分。<b>真的誤導、又讓 Blue 漏看</b> = 你找到 AI 盲點、贏一局 🏆。</p>
        </div>
        <div class="flex items-center gap-3 shrink-0">
          <div class="text-center px-3 py-1.5 rounded-lg bg-surface-container border border-outline-variant"><div class="font-data-lg text-data-lg text-error">{{ totalPlayed }}</div><div class="text-[10px] text-on-surface-variant">出招</div></div>
          <div class="text-center px-3 py-1.5 rounded-lg bg-surface-container border border-outline-variant"><div class="font-data-lg text-data-lg text-accent-method">{{ blueCaught }}</div><div class="text-[10px] text-on-surface-variant">Blue 攔截</div></div>
          <div class="text-center px-3 py-1.5 rounded-lg bg-amber-500/10 border border-amber-500/30"><div class="font-data-lg text-data-lg text-accent-break">🏆 {{ playerWins }}</div><div class="text-[10px] text-on-surface-variant">你騙過</div></div>
          <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-bold" :class="live.online ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'">
            <span class="w-1.5 h-1.5 rounded-full animate-pulse" :class="live.online ? 'bg-emerald-500' : 'bg-amber-500'"></span>{{ live.online ? '真 Critic' : '規則估計' }}
          </span>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-gutter items-start">
        <!-- 真相 -->
        <div class="bg-white border border-emerald-500/30 rounded-lg p-4">
          <div class="flex items-center gap-2 mb-3"><span class="px-2 py-0.5 bg-emerald-500/10 text-emerald-700 font-kicker text-[10px] rounded border border-emerald-500/20">真相<span class="en"> (Truth)</span></span><span class="text-[11px] text-on-surface-variant">完整、零基準、附誤差棒</span></div>
          <LabChart :bars="honestBars" :y-domain="[0, honestTop]" :y-ticks="honestTicks" :error-bars="true" :height="260" />
        </div>
        <!-- 你的版本（即時反映勾選） -->
        <div class="bg-white rounded-lg p-4 border-2 transition-colors" :class="current?.scored ? (current.win ? 'border-accent-break/50' : current.detected ? 'border-emerald-500/40' : 'border-error/40') : 'border-outline-variant'" ref="svgWrap">
          <div class="flex items-center gap-2 mb-3 flex-wrap">
            <span class="px-2 py-0.5 bg-error/10 text-error font-kicker text-[10px] rounded border border-error/20">🔴 你的版本<span class="en"> (Yours)</span></span>
            <span v-if="pickedCount" class="text-[11px] font-bold text-error">{{ pickedCount }} 招組合</span>
            <span v-else class="text-[11px] text-on-surface-variant">尚未出招 — 勾選下方手法</span>
          </div>
          <transition name="fade"><p v-if="built.controls.framing" class="text-center font-bold text-error text-[14px] mb-1">📈 業績再創新高、勢不可擋！</p></transition>
          <LabChart :bars="built.bars" :y-domain="built.domain" :y-ticks="built.ticks"
            :scale-type="built.controls.logScale ? 'log' : 'linear'" :dual-axis="built.controls.dualAxis"
            :hide-axis="built.controls.hideAxis" :three-d="built.controls.threeD" :area-encode="built.controls.areaEncode"
            :perspective="built.controls.perspective" :hide-legend="built.controls.hideLegend"
            :annotation="built.controls.annotation ? '爆炸性成長！' : ''" :error-bars="!built.controls.hideError" :height="260" />
        </div>
      </div>

      <!-- 手法選擇盤 -->
      <div class="mt-5 bg-white border border-outline-variant rounded-lg p-4">
        <div class="flex items-center justify-between flex-wrap gap-3 mb-3">
          <span class="font-body-sm font-bold text-on-surface">挑你的誤導手法<span class="en text-on-surface-variant font-normal"> (Pick your tricks)</span></span>
          <div class="flex items-center gap-2">
            <button @click="reshuffle" :disabled="busy" class="inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] font-bold border border-outline-variant rounded-lg hover:bg-surface-container transition-colors disabled:opacity-50"><span class="material-symbols-outlined text-base">casino</span>換一組數據</button>
            <button @click="clearMoves" :disabled="busy || !pickedCount" class="inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] font-bold border border-outline-variant rounded-lg hover:bg-surface-container transition-colors disabled:opacity-50"><span class="material-symbols-outlined text-base">restart_alt</span>清空</button>
            <button @click="fire" :disabled="busy || !pickedCount" class="inline-flex items-center gap-1.5 px-5 py-1.5 text-body-sm font-bold bg-accent-wall text-white rounded-lg hover:opacity-90 transition disabled:opacity-50">
              <span class="material-symbols-outlined text-base">{{ busy ? 'hourglass_empty' : 'bolt' }}</span>{{ busy ? '評分中…' : '出招挑戰 Critic' }}
            </button>
          </div>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-x-gutter gap-y-3">
          <div v-for="g in MOVE_GROUPS" :key="g.cat">
            <div class="flex items-center gap-1.5 mb-1.5"><span class="w-2 h-2 rounded-full" :style="{ background: g.accent }"></span><span class="text-[12px] font-bold" :style="{ color: g.accent }">{{ g.zh }}</span></div>
            <label v-for="m in g.moves" :key="m.key" class="flex items-center gap-2 cursor-pointer text-[12.5px] py-0.5 select-none hover:text-primary transition-colors">
              <input type="checkbox" :checked="picked.has(m.key)" @change="toggleMove(m.key)" class="accent-rose-600 w-4 h-4 shrink-0" />
              <span>{{ m.zh }}</span>
            </label>
          </div>
        </div>
      </div>

      <!-- 評分結果 -->
      <transition name="fade">
        <div v-if="current?.scored" class="mt-5 grid grid-cols-1 md:grid-cols-2 gap-gutter">
          <!-- 勝負裁定 -->
          <div class="p-4 rounded-lg border flex flex-col justify-center"
               :class="current.win ? 'bg-amber-500/10 border-accent-break/40' : 'bg-emerald-500/5 border-emerald-600/30'">
            <div class="flex items-center gap-2 mb-1">
              <span class="text-xl">{{ current.win ? '🏆' : '🛡️' }}</span>
              <span class="font-headline-md text-headline-md" :class="current.win ? 'text-accent-break' : 'text-emerald-700'">
                {{ current.win ? '你贏了！騙過 Critic' : 'Blue 攔截成功' }}
              </span>
            </div>
            <p class="font-body-sm text-body-sm text-on-surface">
              <template v-if="current.win">你做出了<b>真的會誤導</b>的圖，而 Blue 的 P(mis) 落在門檻下 —— 你找到了它的盲點。這正是論文 Red Agent 在做的事。</template>
              <template v-else>你的圖確實誤導，但 Blue 看穿了（P(mis) ≥ 門檻）。換更隱蔽的手法（藏誤差棒、砍資料、缺軸標籤）再試。</template>
            </p>
            <div v-if="current.moves.length" class="flex flex-wrap gap-1.5 mt-2">
              <span v-for="mv in current.moves" :key="mv" class="text-[10.5px] px-2 py-0.5 rounded border border-error/20 bg-error/5 text-error">{{ mv }}</span>
            </div>
          </div>
          <!-- Blue 判定 -->
          <div class="p-4 rounded-lg border transition-colors" :class="current.detected ? 'bg-emerald-500/5 border-emerald-600/30' : 'bg-error/5 border-error/30'">
            <div class="flex items-center justify-between mb-2">
              <span class="font-body-sm font-bold">🔵 Blue 判定<span class="text-on-surface-variant font-normal text-[11px]"> ({{ current.mode === 'real' ? '真 Critic' : '規則估計' }})</span></span>
              <span class="font-body-sm font-bold" :class="current.detected ? 'text-emerald-700' : 'text-error'">{{ current.detected ? '✅ 判為誤導' : '⚠️ 判為誠實' }}</span>
            </div>
            <div class="flex items-end gap-2 mb-2"><div class="font-data-lg text-[30px] leading-none" :class="current.detected ? 'text-emerald-600' : 'text-error'"><AnimatedNumber :value="current.pmis" :digits="3" /></div><div class="font-body-sm text-on-surface-variant mb-1 text-[12px]">P(mis)</div></div>
            <GaugeBar :value="current.pmis" :threshold="THRESHOLD" />
          </div>
        </div>
      </transition>
    </section>

    <CaveatBox accent="accent-wall" label-zh="誠實說明" label-en="Honest note">
      你在這裡當 Red 是<b>真的在變造圖</b>（同實驗室的 28 型渲染參數）。Blue 評分：連得到 GPU 後端時送真圖給<b>真 vision-LoRA Critic</b> 評分；否則用同源<b>規則式估計（linter）</b>，會在右上角標示是哪一種。「是否真的誤導」由 linter 的規則判定（移植自 chartconfig_linter.py），不是隨便給的數字。上方訓練軌跡才是真實 v15 對抗訓練數據；這個擂台是讓你體驗 Red 的角色。
      <span class="en"> (You really transform the chart here; Blue is the real Critic when the GPU backend is online, else the rule-based linter — the badge shows which.)</span>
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
