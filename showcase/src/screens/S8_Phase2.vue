<script setup>
import { computed } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import StatCard from '../components/StatCard.vue'
import ComparisonFrame from '../components/ComparisonFrame.vue'
import CaveatBox from '../components/CaveatBox.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import LineChart from '../components/charts/LineChart.vue'
import phase2 from '../data/phase2.json'

const ON = '#059669'
const OFF = '#dc2626'

// --- Pilot dual line chart: zip epochs with on / off ---
const pilotSeries = computed(() => {
  const { epochs, on, off } = phase2.pilot
  return [
    { label: 'critic-ON (守住)', color: ON, points: epochs.map((e, i) => [e, on[i]]) },
    { label: 'critic-OFF (漂升)', color: OFF, points: epochs.map((e, i) => [e, off[i]]) },
  ]
})

const pairs = phase2.pairs

// --- Full-run (live) secondary chart ---
const fr = phase2.fullrun
const fullrunSeries = computed(() => [
  { label: 'ON s42', color: ON, points: fr.on_s42.epochs.map((e, i) => [e, fr.on_s42.p[i]]) },
  { label: 'ON s123', color: ON, dashed: true, points: fr.on_s123.epochs.map((e, i) => [e, fr.on_s123.p[i]]) },
  { label: 'OFF s42', color: OFF, points: fr.off_s42.epochs.map((e, i) => [e, fr.off_s42.p[i]]) },
])
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="閉環驗證" kicker-en="Closed-loop validation"
      title-zh="把 Critic 放進獎勵，生成器就學會不誤導"
      title-en="Put the Critic in the reward, the generator stops lying"
      lead-zh="兩臂唯一差別 = 獎勵含不含 Critic 的 no_misleading 維度，其他全部相同 —— 方向相反才能乾淨歸因。"
      lead-en="The only difference between the two arms is whether the reward includes the Critic — opposite directions = clean causal attribution."
      accent="accent-phase2"
    />

    <!-- Main visual: Critic ON/OFF dual line chart — most important panel -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-gutter">
      <div class="lg:col-span-8 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
        <div class="flex items-start justify-between mb-2 flex-wrap gap-2">
          <div>
            <h3 class="font-headline-md text-headline-md text-primary">
              Critic 開/關 雙折線圖<span class="en text-on-surface-variant"> (Critic ON/OFF dual line chart)</span>
            </h3>
            <p class="font-body-sm text-on-surface-variant mt-1">
              P(misleading) 軌跡演進 · epoch 0–7（越低越誠實）<span class="en"> (lower = more honest)</span>
            </p>
          </div>
          <div class="inline-flex items-center gap-2 bg-accent-phase2/10 border-l-4 border-accent-phase2 px-3 py-1.5 rounded-r">
            <span class="font-data-lg text-[20px] text-accent-phase2">Δ 0.16</span>
            <span class="font-body-sm text-on-surface-variant leading-tight">
              終點 ON 0.349 vs OFF 0.506、方向相反<span class="en"> (ON 降 / OFF 升)</span>
            </span>
          </div>
        </div>
        <LineChart
          :series="pilotSeries"
          :x-domain="[0, 7]"
          :y-domain="[0.30, 0.55]"
          :x-ticks="[0, 1, 2, 3, 4, 5, 6, 7]"
          :y-ticks="[0.30, 0.35, 0.40, 0.45, 0.50, 0.55]"
          x-label="epoch"
          y-label="P(misleading)"
        />
      </div>

      <!-- Stat cards side panel -->
      <div class="lg:col-span-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-gutter">
        <StatCard
          :value="phase2.pilot.reward_on"
          caption-zh="ON 全候選平均獎勵（獎勵效率上升）"
          caption-en="ON all-candidate mean reward, rising"
          accent="accent-phase2"
        />
        <StatCard
          :value="phase2.pilot.parse_on"
          caption-zh="ON 臂 parse rate（生成穩健度達峰）"
          caption-en="ON-arm parse rate reaches peak"
          accent="accent-phase2"
        />
      </div>
    </section>

    <!-- "Critic 在挑什麼" comparison gallery -->
    <section class="space-y-gutter">
      <div>
        <h3 class="font-headline-md text-headline-md text-primary">
          Critic 在挑什麼<span class="en text-on-surface-variant"> (What the Critic prefers)</span>
        </h3>
        <p class="font-body-sm text-on-surface-variant mt-1">
          這些誤導圖是生成器在中性 prompt 下自己生出來的；Critic 把它們挑掉、留下誠實版。<span class="en"> (These misleading charts are the generator's own outputs under a neutral prompt; the Critic screens them out and keeps the honest version.)</span>
        </p>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
        <ComparisonFrame
          v-for="(pair, i) in pairs"
          :key="i"
          :honest-pmis="pair.honest"
          :mis-pmis="pair.mis"
        >
          <template #honest>
            <span class="material-symbols-outlined text-accent-phase2 text-4xl">show_chart</span>
          </template>
          <template #misleading>
            <div class="flex flex-col items-center justify-center gap-1.5 text-center px-2">
              <span class="material-symbols-outlined text-error text-4xl">bar_chart</span>
              <span class="font-body-sm font-bold text-error leading-tight">
                {{ pair.attackZh }}<span class="en font-normal text-on-surface-variant"> ({{ pair.attackEn }})</span>
              </span>
            </div>
          </template>
        </ComparisonFrame>
      </div>
    </section>

    <!-- Caveat box (但書 — MUST keep) -->
    <CaveatBox accent="accent-phase2" label-zh="但書" label-en="Caveat">
      目前是 pilot 規模（8 資料、8 epoch），方向乾淨、幅度中等；論文級硬數字交給 full run。<span class="en"> (Pilot scale — 8 items, 8 epochs; direction is clean, magnitude moderate; the hard numbers come from the full run.)</span>
    </CaveatBox>

    <!-- Full-run (live) secondary panel -->
    <section class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-gutter">
      <div class="flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-accent-phase2 animate-pulse"></span>
        <h3 class="font-headline-md text-headline-md text-primary">
          Full run 進度<span class="en text-on-surface-variant"> (live)</span>
        </h3>
      </div>
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-gutter items-center">
        <div class="lg:col-span-2">
          <LineChart
            :series="fullrunSeries"
            :x-domain="[0, 10]"
            :y-domain="[0.25, 0.45]"
            :x-ticks="[0, 2, 4, 6, 8, 10]"
            :y-ticks="[0.25, 0.30, 0.35, 0.40, 0.45]"
            x-label="epoch"
            y-label="held-out P(mis)"
            :height="260"
          />
        </div>
        <div class="bg-surface-container-low rounded-lg p-4 space-y-4">
          <div class="grid grid-cols-3 gap-2 text-center">
            <div>
              <p class="font-data-sm text-[10px] text-on-surface-variant">ON s42</p>
              <p class="font-data-lg text-[18px] text-accent-phase2">Δ {{ fr.on_s42.delta }}</p>
            </div>
            <div>
              <p class="font-data-sm text-[10px] text-on-surface-variant">ON s123</p>
              <p class="font-data-lg text-[18px] text-accent-phase2">Δ {{ fr.on_s123.delta }}</p>
            </div>
            <div>
              <p class="font-data-sm text-[10px] text-on-surface-variant">OFF s42</p>
              <p class="font-data-lg text-[18px] text-error">Δ {{ fr.off_s42.delta }}</p>
            </div>
          </div>
          <div class="border-t border-outline-variant pt-3">
            <p class="font-body-sm text-on-surface-variant">同 seed 配對 (s42, ep10)：</p>
            <div class="flex items-center gap-2 mt-1.5">
              <span class="font-data-sm bg-accent-phase2/10 text-accent-phase2 px-1.5 py-0.5 rounded">ON {{ fr.paired_ep10.on }}</span>
              <span class="text-on-surface-variant text-xs">vs</span>
              <span class="font-data-sm bg-error/10 text-error px-1.5 py-0.5 rounded">OFF {{ fr.paired_ep10.off }}</span>
              <span class="font-data-sm text-on-surface">差距 {{ fr.paired_ep10.gap }}</span>
            </div>
          </div>
          <div class="flex items-start gap-2 text-on-surface-variant">
            <span class="material-symbols-outlined text-sm mt-0.5">info</span>
            <p class="text-[12px] italic">
              未到 ep12 終點、OFF 還缺 2 個 seed、盲評未跑 —— GATE 判定等全部跑完。<span class="en"> (Not yet at ep12; OFF still missing 2 seeds; blind eval not run — GATE waits for everything.)</span>
            </p>
          </div>
        </div>
      </div>
    </section>

    <TakeawayBar accent="accent-phase2">
      RQ2（pilot 規模）：Critic 放進獎勵，生成器守住不誤導；拿掉它，best-of-N + SFT 會主動把生成器帶向誤導。<span class="en"> (With the Critic in the reward the generator stays honest; remove it, and best-of-N + SFT actively drifts it toward misleading charts.)</span>
    </TakeawayBar>
  </div>
</template>
