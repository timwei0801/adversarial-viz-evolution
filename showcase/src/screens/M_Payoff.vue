<script setup>
// MERGED page: Critic 教生成器(因果 payoff) + 結語(貢獻/限制/收尾).
import { computed } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import StatCard from '../components/StatCard.vue'
import ComparisonFrame from '../components/ComparisonFrame.vue'
import CaveatBox from '../components/CaveatBox.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import LineChart from '../components/charts/LineChart.vue'
import ChartReveal from '../components/ChartReveal.vue'
import phase2 from '../data/phase2.json'

const ON = '#059669'
const OFF = '#dc2626'

const pilotSeries = computed(() => {
  const { epochs, on, off } = phase2.pilot
  return [
    { label: 'critic-ON (守住)', color: ON, points: epochs.map((e, i) => [e, on[i]]) },
    { label: 'critic-OFF (漂升)', color: OFF, points: epochs.map((e, i) => [e, off[i]]) },
  ]
})
const pairs = phase2.pairs
const fr = phase2.fullrun
const fullrunSeries = computed(() => [
  { label: 'ON s42', color: ON, points: fr.on_s42.epochs.map((e, i) => [e, fr.on_s42.p[i]]) },
  { label: 'ON s123', color: ON, dashed: true, points: fr.on_s123.epochs.map((e, i) => [e, fr.on_s123.p[i]]) },
  { label: 'OFF s42', color: OFF, points: fr.off_s42.epochs.map((e, i) => [e, fr.off_s42.p[i]]) },
])

const contributions = [
  { n: 1, zh: '第一個「對抗練 Critic → 回灌生成器」閉環系統，ablation 因果驗證', evidence: 'ON 0.349 vs OFF 0.506 方向相反；full run held-out ON −0.143 vs OFF −0.032' },
  { n: 2, zh: '混合偵測器：11 規則 linter × vision-LoRA critic 融合', evidence: 'Misviz BalAcc 0.8328 / J +0.666；複雜圖 AUC 0.971；真實圖 FPR 0.053' },
  { n: 3, zh: '社群級 bug 發現：transformers 靜默 generation-config 覆蓋', evidence: 'TRL #5783 + transformers #42762；4 行修復' },
  { n: 4, zh: '系統性負結果：7B RL stack 失效邊界、兩吸子、機制≠任務增益', evidence: '25+ 版本、12 次外部評測、3-seed 全程記錄' },
  { n: 5, zh: '可重現研究工法：28 型攻擊、預登記 GATE、盲評協議', evidence: 'repo 內 60+ 分析文件' },
]
const limitations = [
  'Phase 2 目前是 pilot 規模證據（full run 在跑）',
  '7B 單一模型家族',
  '語意框架類誤導（圖文不一致）仍最弱',
  '合成↔真實 gap 收窄但未消除',
  '尚無人類受試者評估',
]
const closingCards = [
  { value: '0.8328', zh: '最終 Critic Misviz BalAcc' },
  { value: '0.349 vs 0.506', zh: 'Phase 2 critic 開/關 終點 P(mis)' },
  { value: '−0.143', zh: 'full run ON 臂 held-out 變化 (live)' },
]
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="閉環驗證 · 結語" kicker-en="Closed-loop payoff · conclusion"
      title-zh="把 Critic 放進獎勵，生成器就學會不誤導" title-en="Put the Critic in the reward, the generator stops lying"
      lead-zh="全站最重要的因果驗證：兩臂唯一差別 = 獎勵含不含 Critic，方向相反才能乾淨歸因。"
      lead-en="The key causal test: the only difference between arms is whether the reward includes the Critic."
      accent="accent-phase2"
    />

    <!-- core payoff: dual line -->
    <section v-reveal class="grid grid-cols-1 lg:grid-cols-12 gap-gutter">
      <div class="lg:col-span-8 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
        <div class="flex items-start justify-between mb-2 flex-wrap gap-2">
          <div>
            <h3 class="font-headline-md text-headline-md text-primary">Critic 開/關 雙折線<span class="en text-on-surface-variant"> (ON/OFF, lower = honest)</span></h3>
            <p class="font-body-sm text-on-surface-variant mt-1">P(misleading) 軌跡 · epoch 0–7</p>
          </div>
          <div class="inline-flex items-center gap-2 bg-accent-phase2/10 border-l-4 border-accent-phase2 px-3 py-1.5 rounded-r">
            <span class="font-data-lg text-[20px] text-accent-phase2">Δ 0.16</span>
            <span class="font-body-sm text-on-surface-variant leading-tight">終點 ON 0.349 vs OFF 0.506</span>
          </div>
        </div>
        <ChartReveal>
          <LineChart :series="pilotSeries" :x-domain="[0, 7]" :y-domain="[0.3, 0.55]" :x-ticks="[0,1,2,3,4,5,6,7]" :y-ticks="[0.3,0.35,0.4,0.45,0.5,0.55]" x-label="訓練回合 Epoch" :height="300" />
        </ChartReveal>
      </div>
      <div class="lg:col-span-4 flex flex-col gap-gutter">
        <StatCard :value="phase2.pilot.reward_on" caption-zh="ON 全候選平均獎勵 (0.784→0.850)" caption-en="ON mean reward" accent="accent-phase2" />
        <StatCard :value="phase2.pilot.parse_on" caption-zh="ON 臂 parse rate (0.88→1.00)" caption-en="ON parse rate" accent="accent-phase2" />
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex-1">
          <div class="font-body-sm font-bold mb-1">Full-run (live)</div>
          <LineChart :series="fullrunSeries" :x-domain="[0, 10]" :y-domain="[0.2, 0.55]" :x-ticks="[0,5,10]" :y-ticks="[0.2,0.35,0.5]" :height="140" />
          <p class="text-[11px] text-on-surface-variant mt-2">同 seed 配對 ep10：ON 0.273 vs OFF 0.384，gap 0.11。</p>
        </div>
      </div>
    </section>

    <!-- Critic picks what -->
    <section v-reveal class="space-y-3">
      <h3 class="font-headline-md text-headline-md text-primary">Critic 偏好誠實、避開誤導<span class="en text-on-surface-variant font-normal"> (What the Critic steers toward)</span></h3>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
        <ComparisonFrame v-for="(p, i) in pairs" :key="i" :honest-pmis="p.honest" :mis-pmis="p.mis" honest-label-zh="critic 偏好" mis-label-zh="critic 避開">
          <template #honest><div class="text-center p-4 font-body-sm text-emerald-700">誠實版<div class="text-[11px] text-on-surface-variant mt-1">{{ p.attackZh }}</div></div></template>
          <template #misleading><div class="text-center p-4 font-body-sm text-error">{{ p.attackZh }}<div class="text-[11px] text-on-surface-variant mt-1">誤導版</div></div></template>
        </ComparisonFrame>
      </div>
    </section>

    <CaveatBox accent="accent-phase2" label-zh="但書" label-en="Caveat">
      目前是 pilot 規模（8 資料、8 epoch），方向乾淨、幅度中等；論文級硬數字交給 full run（初步方向一致）。
      <span class="en"> (Pilot scale — direction clean, magnitude moderate; hard numbers from the full run.)</span>
    </CaveatBox>

    <!-- conclusion: contributions -->
    <section v-reveal class="bg-white border border-outline-variant rounded-xl overflow-hidden shadow-sm">
      <div class="p-card-padding border-b border-outline-variant bg-surface-container-low flex items-center gap-2">
        <span class="material-symbols-outlined text-accent-conclusion">verified</span>
        <h3 class="font-headline-md text-headline-md text-primary">五項貢獻<span class="en text-on-surface-variant font-normal"> (Contributions)</span></h3>
      </div>
      <div class="divide-y divide-outline-variant">
        <div v-for="c in contributions" :key="c.n" class="p-card-padding flex gap-4">
          <span class="font-data-lg text-data-lg text-accent-conclusion leading-none shrink-0">{{ c.n }}</span>
          <div>
            <p class="font-body-sm font-bold text-on-surface">{{ c.zh }}</p>
            <p class="font-data-sm text-[12px] text-on-surface-variant mt-1">{{ c.evidence }}</p>
          </div>
        </div>
      </div>
    </section>

    <!-- limitations -->
    <CaveatBox accent="accent-conclusion" label-zh="限制（誠實列出）" label-en="Limitations">
      <ul class="list-disc pl-5 space-y-0.5 mt-1">
        <li v-for="(l, i) in limitations" :key="i" class="font-body-sm">{{ l }}</li>
      </ul>
    </CaveatBox>

    <!-- closing stat cards -->
    <section v-reveal class="grid grid-cols-1 md:grid-cols-3 gap-gutter">
      <StatCard v-for="(c, i) in closingCards" :key="i" :value="c.value" :caption-zh="c.zh" caption-en="" accent="accent-conclusion" />
    </section>

    <TakeawayBar accent="accent-conclusion">
      能 —— 但贏不是靠把 RL 調更好，而是把每一次失敗挖到底；偵測→生成的對抗閉環，因果驗證成立。<span class="en"> (Yes — the adversarial detect→generate loop is causally validated.)</span>
    </TakeawayBar>
  </div>
</template>
