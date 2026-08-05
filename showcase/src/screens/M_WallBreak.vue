<script setup>
// MERGED page: 撞牆與突破 = glass ceiling (negative result) → community bug
// (diagnosis) → breakthrough chain (the fix). One arc: wall → diagnose → break.
import { computed } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import CaveatBox from '../components/CaveatBox.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import BarChart from '../components/charts/BarChart.vue'
import ScatterChart from '../components/charts/ScatterChart.vue'
import ChartReveal from '../components/ChartReveal.vue'
import ceiling from '../data/ceiling.json'
import breakthroughs from '../data/breakthroughs.json'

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

// community-bug: condensed 5-step chain + before/after table
const bugSteps = [
  'temperature=1.0（= 全域預設）',
  'transformers ≥4.50 判定「使用者沒改」→ 靜默覆蓋',
  '改成 Qwen 內建 temperature=1e-6, top_k=1（= greedy）',
  'GRPO 8 條 rollout 幾乎相同 → 群組內優勢歸零',
  '→ 任何多樣性方法都不可能生效',
]
const bugRows = [
  { version: 'v18', before: '1.000', after: '0.708' },
  { version: 'v19a (+DAPO)', before: '1.000', after: '0.800' },
  { version: 'v19b (+GAPO)', before: '1.000', after: '0.758' },
  { version: 'v19d (全 stack)', before: '1.000', after: '0.667', star: true },
]

const { stairs, target, cards } = breakthroughs
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="撞牆 · 診斷 · 突破" kicker-en="Wall · diagnosis · breakthrough"
      title-zh="撞牆與突破" title-en="The wall, and how we broke it"
      lead-zh="內部指標全綠，第一次真實圖外部評測卻全部撞牆。挖到底找出一個社群級 bug，再逐一治好每個根因 —— 從 0.46 爬到 0.8328。"
      lead-en="Internal metrics all green, but the first external eval hit a wall. We dug out a community bug, then fixed each root cause — 0.46 → 0.8328."
      accent="accent-wall"
    />

    <!-- ACT 1 — the wall -->
    <section v-reveal class="space-y-4">
      <h3 class="font-headline-md text-headline-md text-primary flex items-center gap-2"><span class="text-accent-wall font-data-lg">①</span>撞牆<span class="en text-on-surface-variant font-normal"> (The glass ceiling)</span></h3>
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-gutter">
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover-lift">
          <h4 class="font-body-sm font-bold text-on-surface mb-1">外部 BalAcc：10 個模型全擠在隨機附近</h4>
          <ChartReveal>
            <BarChart :bars="ceiling.bars" :y-domain="[0.4, 0.7]" :y-ticks="[0.4,0.5,0.6,0.7]" :ref-lines="ceiling.barRefLines" y-label="Misviz BalAcc" :value-digits="3" :height="280" />
          </ChartReveal>
          <p class="font-body-sm text-on-surface-variant italic mt-2 text-[12px]">{{ ceiling.barFootnote }}</p>
        </div>
        <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover-lift">
          <h4 class="font-body-sm font-bold text-on-surface mb-1">兩吸子：全壓在 Youden J=0 隨機線上</h4>
          <ChartReveal>
            <ScatterChart :points="scatterPoints" :x-domain="[0,1]" :y-domain="[0,1]" :ticks="[0,0.25,0.5,0.75,1]" x-label="FPR" y-label="Recall" :diagonal="true" diagonal-label="J=0 隨機線" :annotations="annotations" :height="280" />
          </ChartReveal>
        </div>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
        <div class="bg-surface-container-low border-l-4 border-accent-wall p-4 rounded-r"><div class="font-bold text-[12px] text-accent-wall mb-1">機制改善 ≠ 任務增益</div><p class="font-body-sm text-on-surface">內部訓練動態的所有改善，都不保證外部任務有任何提升。</p></div>
        <div class="bg-surface-container-low border-l-4 border-accent-wall p-4 rounded-r"><div class="font-bold text-[12px] text-accent-wall mb-1">兩吸子結構</div><p class="font-body-sm text-on-surface">過度警報 vs 沉默，都壓在 J=0 線 —— 證明問題在架構，不是繼續調 RL。</p></div>
      </div>
    </section>

    <!-- ACT 2 — the bug -->
    <section v-reveal class="space-y-4">
      <h3 class="font-headline-md text-headline-md text-primary flex items-center gap-2"><span class="text-accent-bug font-data-lg">②</span>診斷：一個社群級靜默 Bug<span class="en text-on-surface-variant font-normal"> (The silent bug)</span></h3>
      <p class="font-body-sm text-on-surface-variant">文獻說一定有效的多樣性方法全部沒反應 —— 這個反常本身就是線索。</p>
      <div class="grid grid-cols-1 lg:grid-cols-5 gap-gutter">
        <div class="lg:col-span-3 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
          <ol class="space-y-2">
            <li v-for="(s, i) in bugSteps" :key="i" class="flex items-start gap-3" :class="i === bugSteps.length - 1 ? 'text-accent-bug font-bold' : ''">
              <span class="shrink-0 w-5 h-5 rounded-full bg-accent-bug/10 text-accent-bug text-[11px] font-bold flex items-center justify-center mt-0.5">{{ i + 1 }}</span>
              <span class="font-body-sm">{{ s }}</span>
            </li>
          </ol>
        </div>
        <div class="lg:col-span-2 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
          <h4 class="font-body-sm font-bold mb-3">修復前後 top-1 佔比</h4>
          <table class="w-full text-[12px]">
            <thead><tr class="text-on-surface-variant"><th class="text-left pb-1">版本</th><th class="text-right pb-1">前</th><th class="text-right pb-1">後</th></tr></thead>
            <tbody>
              <tr v-for="r in bugRows" :key="r.version" class="border-t border-outline-variant" :class="r.star ? 'text-accent-bug font-bold' : ''">
                <td class="py-1 font-data-sm">{{ r.version }}</td><td class="py-1 text-right font-data-sm">{{ r.before }}</td><td class="py-1 text-right font-data-sm">{{ r.after }}{{ r.star ? ' ⭐' : '' }}</td>
              </tr>
            </tbody>
          </table>
          <p class="text-[11px] text-on-surface-variant mt-3">回饋社群：huggingface/trl #5783 + transformers #42762，4 行修復。</p>
        </div>
      </div>
    </section>

    <!-- ACT 3 — the breakthrough -->
    <section v-reveal class="space-y-4">
      <h3 class="font-headline-md text-headline-md text-primary flex items-center gap-2"><span class="text-accent-break font-data-lg">③</span>突破：逐一治好每個根因<span class="en text-on-surface-variant font-normal"> (The breakthrough chain)</span></h3>
      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-4">
        <div class="flex justify-between items-start flex-wrap gap-3">
          <p class="font-body-sm text-on-surface-variant">Misviz 外部 BalAcc，從 RL 玻璃天花板到超標。</p>
          <div class="text-right"><div class="font-data-lg text-data-lg text-accent-break">0.8328</div><div class="text-[10px] text-on-surface-variant uppercase tracking-wider">Final · +18pp</div></div>
        </div>
        <ChartReveal>
          <BarChart :bars="stairs" :y-domain="[0.4, 0.9]" :y-ticks="[0.4,0.5,0.6,0.7,0.8,0.9]" :staircase="true" :ref-lines="[{ y: target, label: '論文目標 (target)', color: '#059669' }]" :value-digits="4" y-label="Misviz BalAcc" :height="300" />
        </ChartReveal>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
        <div v-for="c in cards" :key="c.n" class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-3 hover-lift">
          <div class="flex items-start gap-3">
            <span class="font-data-lg text-data-lg text-accent-break leading-none">{{ c.n }}</span>
            <div class="flex-1">
              <h4 class="font-headline-md text-headline-md text-primary leading-snug">{{ c.titleZh }}</h4>
              <span class="inline-block mt-1.5 px-2.5 py-0.5 bg-accent-break/10 text-accent-break font-data-sm text-[12px] rounded-full">{{ c.metric }}</span>
            </div>
          </div>
          <div class="space-y-2">
            <div><span class="text-on-surface-variant font-bold text-[11px]">根因：</span><span class="font-body-sm">{{ c.causeZh }}</span></div>
            <div class="bg-surface-container-low p-2.5 rounded"><span class="text-accent-break font-bold text-[11px]">解法：</span><span class="font-body-sm">{{ c.fixZh }}</span></div>
            <div><span class="text-on-surface-variant font-bold text-[11px]">結果：</span><span class="font-body-sm font-data-sm">{{ c.resultZh }}</span></div>
          </div>
        </div>
      </div>
    </section>

    <CaveatBox accent="accent-wall" label-zh="誠實說明" label-en="Honest note">
      撞牆是真的負結果（25+ 版本、12 次外部評測、3-seed 全程記錄）。突破不是把 RL 調得更好，而是把每一次失敗的根因挖到底逐一治好。
      <span class="en"> (The wall is a real negative result; the breakthrough came from root-causing each failure, not from more RL tuning.)</span>
    </CaveatBox>

    <TakeawayBar accent="accent-break">
      內部全綠 ≠ 真實有用；真正的進展來自把每一次失敗挖到底 —— 0.46 → 0.8328，超標 18pp。<span class="en"> (Green internals ≠ real-world useful; progress came from root-causing every failure.)</span>
    </TakeawayBar>
  </div>
</template>
