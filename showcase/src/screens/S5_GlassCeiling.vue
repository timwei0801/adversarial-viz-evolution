<script setup>
import { computed } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import CaveatBox from '../components/CaveatBox.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import BarChart from '../components/charts/BarChart.vue'
import ScatterChart from '../components/charts/ScatterChart.vue'
import ceiling from '../data/ceiling.json'

// Build the two-attractor scatter points from the real eval values.
const WALL = '#dc2626'
const SILENT = '#2563eb'
const ESCAPE = '#059669'

const scatterPoints = computed(() => [
  ...ceiling.scatter.overflag.map((p) => ({ x: p.x, y: p.y, color: WALL })),
  ...ceiling.scatter.silent.map((p) => ({ x: p.x, y: p.y, color: SILENT })),
  { x: ceiling.scatter.escape.x, y: ceiling.scatter.escape.y, color: ESCAPE, r: 8 },
])

const annotations = [
  { x: 0.66, y: 0.72, text: '過度警報吸子', color: WALL },
  { x: 0.13, y: 0.06, text: '沉默吸子', color: SILENT, anchor: 'start' },
  { x: 0.3, y: 0.5, text: 'v24f 首次脫離', color: ESCAPE, anchor: 'start' },
]

const findings = [
  {
    no: '01',
    zh: '機制改善 ≠ 任務增益',
    en: 'Mechanistic gain ≠ task-level gain',
    bodyZh: '內部訓練動態的所有改善，都不保證外部任務有任何提升。',
    bodyEn: 'Every improvement in internal training dynamics guarantees nothing on the external task.',
  },
  {
    no: '02',
    zh: '兩吸子結構',
    en: 'Two-attractor structure',
    bodyZh: '過度警報 vs 沉默，兩個吸子都壓在 J=0 線上 —— 這給了「為什麼要改架構而非繼續調 RL」最硬的證據。',
    bodyEn: 'Over-flagger vs silent — both attractors sit on the J=0 line, the hardest evidence that the fix is architectural, not more RL tuning.',
  },
]
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="撞牆與診斷" kicker-en="The wall · diagnosis"
      title-zh="玻璃天花板：內部全綠，真實世界比丟銅板還差" title-en="The glass ceiling"
      lead-zh="所有對抗訓練的內部指標一路改善，但第一次真實圖外部評測，10 個模型全部落在隨機附近。"
      lead-en="Every internal adversarial metric improved — yet on the first external real-chart eval, all 10 models land near chance."
      accent="accent-wall"
    />

    <!-- two chart panels: stack on mobile, side-by-side on lg -->
    <section class="grid grid-cols-12 gap-gutter">
      <!-- Visual 1: external benchmark bar chart -->
      <div class="col-span-12 lg:col-span-7 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
        <div class="flex justify-between items-start mb-6 gap-4 flex-wrap">
          <h3 class="font-headline-md text-headline-md text-primary">
            外部基準長條圖<span class="en text-on-surface-variant"> (External benchmark bar chart)</span>
          </h3>
          <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-accent-wall/10 text-accent-wall font-data-sm text-[11px] font-bold whitespace-nowrap">
            <span class="w-1.5 h-1.5 rounded-full bg-accent-wall"></span>
            CRITICAL FAILURE
          </span>
        </div>

        <BarChart
          :bars="ceiling.bars"
          :y-domain="[0.4, 0.7]"
          :y-ticks="[0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]"
          :ref-lines="ceiling.barRefLines"
          y-label="外部基準 Balanced Accuracy"
        />

        <div class="mt-4 pt-4 border-t border-outline-variant space-y-2">
          <p class="font-body-sm text-on-surface-variant italic">{{ ceiling.barFootnote }}</p>
          <p class="font-body-sm text-on-surface leading-relaxed">
            <span class="font-bold text-accent-wall">Caption：</span>10 個 adapter 橫跨所有方法全部落在
            <span class="font-data-sm font-bold">0.42–0.49（mean 0.46 ± 0.025）</span>；Youden J 全部 ≤ 0；30-epoch 比 10-epoch 還略差。
            <span class="en block text-on-surface-variant mt-1">(10 adapters across all methods cluster in 0.42–0.49 (mean 0.46 ± 0.025); every Youden J ≤ 0; 30-epoch is slightly worse than 10-epoch.)</span>
          </p>
        </div>
      </div>

      <!-- Visual 2: two-attractor scatter -->
      <div class="col-span-12 lg:col-span-5 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
        <h3 class="font-headline-md text-headline-md text-primary mb-6">
          兩吸子散點圖<span class="en text-on-surface-variant"> (Two-attractor scatter)</span>
        </h3>

        <ScatterChart
          :points="scatterPoints"
          :x-domain="[0, 1]"
          :y-domain="[0, 1]"
          x-label="FPR (誠實圖誤判率)"
          y-label="Recall"
          :diagonal="true"
          diagonal-label="Youden J = 0 (隨機線)"
          :annotations="annotations"
        />

        <!-- legend -->
        <div class="mt-2 flex flex-wrap gap-x-5 gap-y-1.5 font-body-sm text-[12px] text-on-surface-variant">
          <span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full" :style="{ background: WALL }"></span>過度警報 · RL 系</span>
          <span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full" :style="{ background: SILENT }"></span>沉默 · 資料介入系</span>
          <span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full" :style="{ background: ESCAPE }"></span>v24f 首次脫離</span>
        </div>

        <p class="mt-4 pt-4 border-t border-outline-variant font-body-sm text-on-surface leading-relaxed">
          <span class="font-bold text-accent-wall">Caption：</span>12 個 adapter 全貼在 J=0 線上，介入只能換邊、不能離線 → 瓶頸是二元 policy 崩潰。
          <span class="en block text-on-surface-variant mt-1">(12 adapters glued to the J=0 line; interventions only swap sides, never leave it → the bottleneck is binary policy collapse.)</span>
        </p>
      </div>
    </section>

    <!-- two paper-level findings -->
    <section class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
      <div
        v-for="f in findings" :key="f.no"
        class="bg-surface-container-low border-l-4 border-accent-wall p-card-padding rounded-r-lg"
      >
        <div class="flex items-baseline gap-3 mb-2">
          <span class="font-data-lg text-accent-wall">{{ f.no }}</span>
          <p class="font-kicker text-kicker text-accent-wall">論文級發現<span class="en"> (Paper-level finding)</span></p>
        </div>
        <p class="font-headline-md text-headline-md text-primary mb-1">
          {{ f.zh }}<span class="en text-on-surface-variant text-body-sm font-normal"> ({{ f.en }})</span>
        </p>
        <p class="font-body-sm text-on-surface-variant leading-relaxed">
          {{ f.bodyZh }}<span class="en block mt-1 text-on-surface/60"> ({{ f.bodyEn }})</span>
        </p>
      </div>
    </section>

    <!-- honest pull-quote -->
    <section class="border-y border-outline-variant py-12 flex justify-center">
      <blockquote class="max-w-3xl text-center">
        <span class="material-symbols-outlined text-accent-wall text-[48px] mb-2 opacity-20">format_quote</span>
        <p class="font-headline-md italic leading-relaxed text-on-surface">
          我們做了一個在自己平行宇宙裡很會抓壞圖的 Blue，拿到真實世界它就抓不到了 —— 它從沒見過「大部分的圖其實是誠實的」。
          <span class="en block mt-3 text-on-surface-variant not-italic font-body-lg">(We built a Blue that's great at catching bad charts in its own universe — and useless in the real one, because it never saw that most charts are honest.)</span>
        </p>
        <cite class="block mt-6 font-kicker text-kicker text-on-surface-variant not-italic">— RESEARCH LEAD, ADVIZ PROJECT</cite>
      </blockquote>
    </section>

    <TakeawayBar accent="accent-wall">
      內部對抗指標全綠的系統，在真實世界可能比丟銅板還差。<span class="en"> (A system green on every internal metric can still be worse than a coin flip in the real world.)</span>
    </TakeawayBar>
  </div>
</template>
