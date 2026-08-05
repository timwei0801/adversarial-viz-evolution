<script setup>
import SectionHeader from '../components/SectionHeader.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import BarChart from '../components/charts/BarChart.vue'
import breakthroughs from '../data/breakthroughs.json'

const { stairs, target, cards } = breakthroughs
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="突破" kicker-en="Breakthroughs"
      title-zh="突破鏈：每一步治好一個根因" title-en="Each step fixes one root cause"
      lead-zh="不是把 RL 調得更好，而是把每一次失敗的原因挖到底、逐一治好。"
      lead-en="Not by tuning RL harder — by digging each failure to its root and fixing them one by one."
      accent="accent-break"
    />

    <!-- Staircase chart -->
    <section class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-4">
      <div class="flex justify-between items-start flex-wrap gap-3">
        <div>
          <h2 class="font-headline-md text-headline-md text-primary">
            性能演進階梯<span class="en text-on-surface-variant font-normal"> (Staircase performance progression)</span>
          </h2>
          <p class="font-body-sm text-on-surface-variant mt-1">
            Misviz 外部基準 Balanced Accuracy，從 RL 玻璃天花板到超標<span class="en"> (External Misviz BalAcc, from the RL glass ceiling to target exceeded)</span>
          </p>
        </div>
        <div class="text-right">
          <div class="font-data-lg text-data-lg text-accent-break">0.8328</div>
          <div class="font-data-sm text-on-surface-variant uppercase tracking-wider text-[10px]">Final score</div>
        </div>
      </div>

      <BarChart
        :bars="stairs"
        :y-domain="[0.4, 0.9]"
        :y-ticks="[0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"
        :staircase="true"
        :ref-lines="[{ y: target, label: '論文目標 (target)', color: '#059669' }]"
        :value-digits="4"
        y-label="Misviz BalAcc"
      />

      <div class="bg-emerald-500/10 border-l-4 border-emerald-600 p-4 rounded-r flex items-start gap-3">
        <span class="material-symbols-outlined text-emerald-700 mt-0.5">auto_graph</span>
        <p class="font-body-sm text-on-surface">
          <span class="font-bold">Caption：</span>目標 0.65 → 最終 0.8328，超標 18pp。
          <span class="en text-on-surface-variant"> (Target 0.65 → final 0.8328, +18pp over target.)</span>
        </p>
      </div>
    </section>

    <!-- Four breakthrough cards (2×2) -->
    <section class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
      <div
        v-for="c in cards"
        :key="c.n"
        class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover:border-accent-break/50 transition-colors space-y-4"
      >
        <div class="flex items-start gap-3">
          <span class="font-data-lg text-data-lg text-accent-break leading-none">{{ c.n }}</span>
          <div class="flex-1">
            <h3 class="font-headline-md text-headline-md text-primary leading-snug">
              {{ c.titleZh }}<span class="en text-on-surface-variant font-normal"> ({{ c.titleEn }})</span>
            </h3>
            <span class="inline-block mt-2 px-2.5 py-0.5 bg-accent-break/10 text-accent-break font-data-sm text-[12px] rounded-full">
              {{ c.metric }}
            </span>
          </div>
        </div>

        <div class="space-y-3">
          <div>
            <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">根因<span class="en"> (Root cause)</span></div>
            <p class="font-body-sm text-on-surface leading-snug">{{ c.causeZh }}</p>
          </div>
          <div class="bg-surface-container-low p-3 rounded-md">
            <div class="text-accent-break font-bold text-[11px] uppercase tracking-wider mb-1">解法<span class="en"> (Fix)</span></div>
            <p class="font-body-sm text-on-surface leading-snug">{{ c.fixZh }}</p>
          </div>
          <div>
            <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">結果<span class="en"> (Result)</span></div>
            <p class="font-body-sm text-on-surface font-data-sm leading-snug">{{ c.resultZh }}</p>
          </div>
        </div>
      </div>
    </section>

    <TakeawayBar accent="accent-break">
      每一步都對應第四章的一個根因：SFT 治二元崩潰、linter 治泛化、vision-LoRA 治表徵、Stage 1 治類別失衡。<span class="en"> (Each step maps to one Chapter-4 root cause.)</span>
    </TakeawayBar>
  </div>
</template>
