<script setup>
import { computed, ref } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import ComparisonFrame from '../components/ComparisonFrame.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import BarChart from '../components/charts/BarChart.vue'
import LineChart from '../components/charts/LineChart.vue'

const HOOK = '#0891b2' // accent-hook (cyan)

// ── Truncated-axis hero ────────────────────────────────────────────────
const QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6']
const VALUES = [101, 102, 103, 105, 106, 107]
const bars = QUARTERS.map((label, i) => ({ label, value: VALUES[i], color: HOOK }))

// slider: Y-axis baseline (0 → 101). As it rises toward 101 the bars exaggerate.
const baseline = ref(0)
const yTop = 110
const yDomain = computed(() => [baseline.value, yTop])
const yTicks = computed(() => {
  const lo = baseline.value
  const span = yTop - lo
  const step = span / 4
  return [0, 1, 2, 3, 4].map((k) => Math.round(lo + step * k))
})

const isAttacked = computed(() => baseline.value >= 90)
const isHonest = computed(() => baseline.value <= 5)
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

    <!-- ── Hero: truncated-axis interactive ──────────────────────────── -->
    <section class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
      <div class="flex flex-col lg:flex-row gap-8">
        <!-- Left: live bar chart -->
        <div class="flex-grow lg:w-[70%]">
          <BarChart
            :bars="bars"
            :y-domain="yDomain"
            :y-ticks="yTicks"
            y-label="季度營收 (Quarterly revenue)"
            :value-digits="0"
            :height="380"
          />
        </div>

        <!-- Right: control panel -->
        <div class="w-full lg:w-[30%] space-y-6">
          <div class="p-4 bg-surface-container-low border border-outline-variant rounded-lg">
            <label class="block font-headline-md text-headline-md mb-4 text-accent-hook">
              控制面板<span class="en"> (Controls)</span>
            </label>
            <div class="space-y-4">
              <div class="flex justify-between items-center">
                <span class="font-body-sm text-body-sm text-on-surface">
                  Y 軸起點<span class="en"> (Y-axis baseline)</span>
                </span>
                <span class="font-data-lg text-data-lg text-accent-hook">{{ baseline }}</span>
              </div>
              <input
                v-model.number="baseline"
                type="range" min="0" max="101" step="1"
                class="w-full h-2 bg-surface-container rounded-full appearance-none cursor-pointer accent-cyan-600"
              />
              <div class="flex justify-between text-[10px] text-on-surface-variant uppercase tracking-wider">
                <span>Zero baseline</span>
                <span>Truncated</span>
              </div>
            </div>
          </div>

          <!-- dynamic caption -->
          <div
            class="p-4 border-l-4 space-y-2 rounded-r"
            :class="isAttacked ? 'bg-error/5 border-error' : 'bg-emerald-500/5 border-emerald-600'"
          >
            <span
              v-if="isAttacked"
              class="font-data-sm text-data-sm text-error bg-error/10 px-2 py-0.5 rounded"
            >truncated_axis</span>
            <p class="font-body-sm text-body-sm text-on-surface-variant">
              <template v-if="isAttacked">
                攻擊版：Y 軸被截斷。數據雖然真實，但 Q1 看似趨近於零、Q6 看似暴漲數十倍，漲幅被刻意視覺化放大。
                <span class="en"> (Attacked: the Y-axis is truncated — Q1 looks near-zero and the growth is exaggerated.)</span>
              </template>
              <template v-else-if="isHonest">
                誠實版：零基準線。六季 101→107，呈現真實的緩步成長，看起來持平微漲。
                <span class="en"> (Honest: zero baseline — 101→107 across six quarters, basically flat.)</span>
              </template>
              <template v-else>
                過渡狀態：拖動滑桿讓 Y 軸起點逼近 101，看同一筆數據如何被視覺放大。
                <span class="en"> (In between — drag toward 101 to watch the same data get exaggerated.)</span>
              </template>
            </p>
          </div>
        </div>
      </div>

      <!-- two-state endpoint captions -->
      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter mt-8 pt-8 border-t border-outline-variant">
        <div class="flex gap-4 items-start" :class="{ 'opacity-40': isAttacked }">
          <div class="mt-1 shrink-0 px-2 py-0.5 bg-emerald-500/10 text-emerald-700 font-kicker text-[10px] rounded border border-emerald-500/20">
            誠實<span class="en"> (Honest)</span>
          </div>
          <p class="font-body-sm text-body-sm">
            <span class="font-semibold block mb-1">誠實版：六季 101→107，看起來持平微漲。</span>
            <span class="en text-on-surface-variant">(Honest: 101→107 over six quarters — basically flat.)</span>
          </p>
        </div>
        <div class="flex gap-4 items-start" :class="{ 'opacity-40': isHonest }">
          <div class="mt-1 shrink-0 px-2 py-0.5 bg-error/10 text-error font-kicker text-[10px] rounded border border-error/20">
            攻擊<span class="en"> (Attacked)</span>
          </div>
          <p class="font-body-sm text-body-sm">
            <span class="font-semibold block mb-1">攻擊版 (truncated_axis)：同一筆數據，Q1 看似幾乎為 0、Q6 看似暴漲數十倍。</span>
            <span class="en text-on-surface-variant">(Attacked: same data — Q1 looks near-zero, Q6 looks like a massive spike.)</span>
          </p>
        </div>
      </div>
    </section>

    <!-- ── context_omission comparison ───────────────────────────────── -->
    <section class="space-y-6">
      <div class="text-center space-y-2">
        <div class="inline-block px-3 py-1 bg-surface-container-highest font-kicker text-kicker uppercase rounded-full">
          策略對比<span class="en"> (Strategy comparison)</span>
        </div>
        <h2 class="font-headline-md text-headline-md text-primary">
          脈絡缺失<span class="en text-on-surface-variant font-normal"> (Context omission)</span>
        </h2>
      </div>

      <ComparisonFrame
        honest-label-zh="誠實" mis-label-zh="誤導"
      >
        <template #honest>
          <div class="w-full p-2">
            <LineChart
              :series="[{ label: '完整序列 (Full series)', color: '#059669', points: [[0, 3], [1, 5], [2, 7], [3, 6], [4, 4], [5, 2]] }]"
              :x-domain="[0, 5]" :y-domain="[0, 8]"
              :x-ticks="[0, 1, 2, 3, 4, 5]" :y-ticks="[0, 2, 4, 6, 8]"
              :height="220"
            />
          </div>
        </template>
        <template #misleading>
          <div class="w-full p-2">
            <LineChart
              :series="[{ label: '只畫前半段 (First half only)', color: '#dc2626', points: [[0, 3], [1, 5], [2, 7]] }]"
              :x-domain="[0, 5]" :y-domain="[0, 8]"
              :x-ticks="[0, 1, 2, 3, 4, 5]" :y-ticks="[0, 2, 4, 6, 8]"
              :height="220"
            />
          </div>
        </template>
      </ComparisonFrame>

      <div class="flex items-center justify-center gap-3 -mt-2">
        <span class="font-data-sm text-data-sm text-error bg-error/10 px-2 py-0.5 rounded">context_omission</span>
      </div>

      <div class="bg-surface-container p-6 rounded-lg border-l-4 border-primary">
        <p class="font-headline-md text-headline-md text-primary">
          只畫前半段，跌勢被裁掉 —— 一字未改，結論卻相反。
        </p>
        <p class="en text-body-sm text-on-surface-variant mt-2 italic">
          (Plot only the first half — the decline vanishes; not one datum changed, the conclusion flips.)
        </p>
      </div>
    </section>

    <!-- ── Why it's hard ─────────────────────────────────────────────── -->
    <section class="space-y-6">
      <h2 class="font-headline-lg text-headline-lg text-primary text-center">
        為什麼自動偵測很難？<span class="en text-on-surface-variant font-normal"> (Why it's hard)</span>
      </h2>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-gutter">
        <div class="p-card-padding bg-white border border-outline-variant rounded-xl hover:shadow-lg transition-all">
          <span class="material-symbols-outlined text-accent-hook text-3xl mb-4 block">visibility</span>
          <h3 class="font-headline-md text-headline-md text-primary mb-2">
            人眼難辨<span class="en text-body-sm opacity-50 block font-normal"> (Humans struggle)</span>
          </h3>
          <p class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">
            人類視覺系統高度依賴相對位置與面積讀圖，截斷軸等手段正是利用這種感知捷思（heuristics）來誤導大腦。
          </p>
        </div>
        <div class="p-card-padding bg-white border border-outline-variant rounded-xl hover:shadow-lg transition-all">
          <span class="material-symbols-outlined text-accent-hook text-3xl mb-4 block">smart_toy</span>
          <h3 class="font-headline-md text-headline-md text-primary mb-2">
            機器也弱<span class="en text-body-sm opacity-50 block font-normal"> (Machines too)</span>
          </h3>
          <p class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">
            目前主流 7B 視覺模型（VLM）只有約 40% 偵測準確率；且從合成數據訓練轉移到真實世界測試時，表現會驟降 56pp。
          </p>
        </div>
        <div class="p-card-padding bg-white border border-outline-variant rounded-xl hover:shadow-lg transition-all">
          <span class="material-symbols-outlined text-accent-hook text-3xl mb-4 block">gavel</span>
          <h3 class="font-headline-md text-headline-md text-primary mb-2">
            生成端無守門<span class="en text-body-sm opacity-50 block font-normal"> (No gatekeeper)</span>
          </h3>
          <p class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">
            大型語言模型（LLM）目前僅對使用者要求負責，系統中缺乏訊號告知它「這樣畫會誤導讀者」。
          </p>
        </div>
      </div>
    </section>

    <TakeawayBar accent="accent-hook">
      誤導是渲染層的選擇，不是資料造假 —— 這就是為什麼偵測器必須看圖。<span class="en"> (Misleadingness lives in the rendering, not the data — which is why the detector must see the chart.)</span>
    </TakeawayBar>
  </div>
</template>
