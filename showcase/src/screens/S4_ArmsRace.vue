<script setup>
import { computed, ref } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import StatCard from '../components/StatCard.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import LineChart from '../components/charts/LineChart.vue'
import armsrace from '../data/armsrace.json'

const epochs = armsrace.epochs
const parse = armsrace.parse
const top1 = armsrace.top1_share

// slider over the indices of armsrace.epochs; default mid (epoch 18 = index 9)
const currentIdx = ref(9)
const currentEpoch = computed(() => epochs[currentIdx.value])
const currentParse = computed(() => parse[currentIdx.value])
const currentTop1 = computed(() => top1[currentIdx.value])

// two series across all epochs
const series = computed(() => [
  {
    label: 'Blue 解析/偵測成功率 (parse rate)',
    color: '#0d9488',
    points: epochs.map((e, i) => [e, parse[i]]),
  },
  {
    label: 'Red top-1 攻擊組合佔比 (top-1 share)',
    color: '#dc2626',
    points: epochs.map((e, i) => [e, top1[i]]),
  },
])

// vertical marker at the current epoch, rendered via refLines is horizontal-only,
// so we surface the current point through the two stat cards + combo card instead.

// attack combo: nearest key <= current epoch in combo_at_epoch
const comboKeys = Object.keys(armsrace.combo_at_epoch)
  .map(Number)
  .sort((a, b) => a - b)
const currentCombo = computed(() => {
  let key = comboKeys[0]
  for (const k of comboKeys) {
    if (k <= currentEpoch.value) key = k
  }
  return armsrace.combo_at_epoch[String(key)]
})
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="方法 · Phase 1" kicker-en="Method · Phase 1"
      title-zh="紅藍軍備競賽" title-en="Red–Blue arms race"
      lead-zh="Red 不斷生出新攻擊、Blue 不斷學會偵測 —— 共演化的目的不是讓 Red 贏，是讓 Blue 在變化的攻擊下長出泛化偵測力。"
      lead-en="Red keeps inventing attacks, Blue keeps learning to catch them — co-evolution exists to grow a generalizing detector, not to let Red win."
      accent="accent-method"
    />

    <!-- Epoch Replayer -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-gutter">
      <!-- chart + slider -->
      <div class="lg:col-span-8 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-6">
        <div class="flex justify-between items-center flex-wrap gap-3">
          <h3 class="font-headline-md text-headline-md text-primary">
            訓練軌跡<span class="en text-on-surface-variant"> (Training trajectory)</span>
          </h3>
          <div class="flex items-center gap-4">
            <div class="flex items-center gap-1.5">
              <span class="w-3 h-3 rounded-full" style="background:#dc2626"></span>
              <span class="font-body-sm text-on-surface-variant">Red</span>
            </div>
            <div class="flex items-center gap-1.5">
              <span class="w-3 h-3 rounded-full" style="background:#0d9488"></span>
              <span class="font-body-sm text-on-surface-variant">Blue</span>
            </div>
          </div>
        </div>

        <LineChart
          :series="series"
          :x-domain="[0, 28]"
          :y-domain="[0, 1]"
          :x-ticks="[0, 4, 8, 12, 16, 20, 24, 28]"
          :y-ticks="[0, 0.25, 0.5, 0.75, 1]"
          x-label="訓練回合 Epoch"
          :ref-lines="[]"
          :height="320"
        />

        <!-- slider -->
        <div class="flex flex-col gap-2 pt-2">
          <div class="flex justify-between font-data-sm text-data-sm text-on-surface-variant">
            <span>Epoch {{ epochs[0] }}</span>
            <span class="font-bold text-accent-method">訓練回合 Epoch: {{ currentEpoch }}</span>
            <span>Epoch {{ epochs[epochs.length - 1] }}</span>
          </div>
          <input
            v-model.number="currentIdx"
            type="range"
            :min="0"
            :max="epochs.length - 1"
            step="1"
            class="w-full h-1.5 bg-surface-container rounded-full appearance-none cursor-pointer accent-accent-method"
          />
          <div class="flex justify-between px-1 text-[10px] text-on-surface/50">
            <span>Baseline</span>
            <span>Phase transition</span>
            <span>Convergence</span>
          </div>
        </div>
      </div>

      <!-- stat + context column -->
      <div class="lg:col-span-4 flex flex-col gap-gutter">
        <StatCard
          :value="currentParse.toFixed(2)"
          caption-zh="解析成功率（當前回合）"
          caption-en="parse rate at this epoch"
          accent="accent-method"
        />
        <StatCard
          :value="currentTop1.toFixed(2)"
          caption-zh="Top-1 攻擊組合佔比（當前回合）"
          caption-en="top-1 attack-combo share at this epoch"
          accent="accent-method"
        />

        <!-- current attack combo -->
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex-1 flex flex-col">
          <div class="flex items-center gap-2 mb-4">
            <span class="material-symbols-outlined text-error">warning</span>
            <span class="font-headline-md text-headline-md text-primary">
              當前回合攻擊組合<span class="en text-on-surface-variant"> (attack combo)</span>
            </span>
          </div>
          <div class="flex flex-wrap gap-2">
            <code
              v-for="tag in currentCombo"
              :key="tag"
              class="bg-error/10 text-error px-2 py-1 text-[11px] font-data-sm rounded border border-error/20"
            >{{ tag }}</code>
          </div>
        </div>
      </div>
    </section>

    <!-- illustrative note -->
    <div class="flex items-start gap-3 text-on-surface-variant border-t border-outline-variant pt-4">
      <span class="material-symbols-outlined text-sm mt-0.5">info</span>
      <p class="font-body-sm italic">
        曲線為示意，錨定在真實端點（parse 0.13→0.90；Red top-1 偵測端點 0.408），每回合形狀為示意。{{ armsrace.note }}
        <span class="en opacity-70"> (Curve is illustrative, anchored to the real v15 dual-GRPO endpoints; per-epoch shape is schematic.)</span>
      </p>
    </div>

    <!-- three mechanisms -->
    <section class="space-y-4">
      <h2 class="font-headline-md text-headline-md text-primary">
        三個機制<span class="en text-on-surface-variant"> (Three mechanisms)</span>
      </h2>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-gutter">
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-3">
          <div class="w-9 h-9 rounded-lg bg-accent-method/10 flex items-center justify-center mb-1">
            <span class="material-symbols-outlined text-accent-method">verified</span>
          </div>
          <h4 class="font-headline-md text-headline-md text-primary">
            可學習性獎勵<span class="en text-on-surface-variant"> (Learnability reward)</span>
          </h4>
          <p class="font-body-sm text-on-surface-variant leading-relaxed">
            騙過 Blue、但 Blue 學得起來的攻擊才有分 —— 避免垃圾攻擊。
            <span class="en"> (Only attacks that fool Blue yet remain learnable score — no garbage attacks.)</span>
          </p>
        </div>

        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-3">
          <div class="w-9 h-9 rounded-lg bg-accent-method/10 flex items-center justify-center mb-1">
            <span class="material-symbols-outlined text-accent-method">diversity_2</span>
          </div>
          <h4 class="font-headline-md text-headline-md text-primary">
            多樣性壓力<span class="en text-on-surface-variant"> (Diversity pressure)</span>
          </h4>
          <p class="font-body-sm text-on-surface-variant leading-relaxed">
            組合頻率懲罰，逼 Red 探索而非死守一招。
            <span class="en"> (A combo-frequency penalty forces Red to explore instead of camping one trick.)</span>
          </p>
        </div>

        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-3">
          <div class="w-9 h-9 rounded-lg bg-accent-method/10 flex items-center justify-center mb-1">
            <span class="material-symbols-outlined text-accent-method">school</span>
          </div>
          <h4 class="font-headline-md text-headline-md text-primary">
            課程學習<span class="en text-on-surface-variant"> (Curriculum)</span>
          </h4>
          <p class="font-body-sm text-on-surface-variant leading-relaxed">
            攻擊由淺入深，依偵測難度排序。
            <span class="en"> (Attacks ramp shallow-to-deep, ordered by detection difficulty.)</span>
          </p>
        </div>
      </div>
      <div class="flex items-center gap-3 text-on-surface-variant italic pt-1">
        <span class="material-symbols-outlined text-sm">info</span>
        <p class="font-body-sm">
          資料來源：v15 雙 GRPO 共演化（Red + Blue 同時更新）。
          <span class="en opacity-70"> (Source: v15 dual-GRPO co-evolution, Red and Blue updated jointly.)</span>
        </p>
      </div>
    </section>

    <TakeawayBar accent="accent-method">
      軍備競賽把 Blue 推向泛化：每一輪 Red 換新招，Blue 就被迫學得更廣。<span class="en"> (The arms race pushes Blue toward generalization — every new Red trick forces a broader Blue.)</span>
    </TakeawayBar>
  </div>
</template>
