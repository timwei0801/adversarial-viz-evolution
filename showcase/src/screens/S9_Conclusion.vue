<script setup>
import SectionHeader from '../components/SectionHeader.vue'
import StatCard from '../components/StatCard.vue'
import CaveatBox from '../components/CaveatBox.vue'
import TakeawayBar from '../components/TakeawayBar.vue'

const ACCENT = 'accent-conclusion'

// 貢獻總結 — 5 rows (numbers in font-data-sm)
const contributions = [
  {
    n: 1,
    zh: '第一個「對抗練 Critic → 回灌生成器」閉環系統，ablation 因果驗證',
    evidence: 'ON 0.349 vs OFF 0.506 方向相反；full run held-out ON −0.143 vs OFF −0.032 (live)',
  },
  {
    n: 2,
    zh: '混合偵測器：11 規則 linter × vision-LoRA critic 融合',
    evidence: 'Misviz BalAcc 0.8328 / J +0.666；複雜圖 AUC 0.971；真實圖 FPR 0.053',
  },
  {
    n: 3,
    zh: '社群級 bug 發現：transformers 靜默 generation-config 覆蓋 → GRPO 近-greedy',
    evidence: 'TRL #5783（+ transformers #42762）；4 行修復',
  },
  {
    n: 4,
    zh: '系統性負結果：7B RL stack 失效邊界、兩吸子結構、機制≠任務增益、渲染器偽影',
    evidence: '25+ 版本、12 次外部評測、3-seed 全程記錄',
  },
  {
    n: 5,
    zh: '可重現研究工法：28 型攻擊 action space、預登記 GATE、盲評協議',
    evidence: 'repo 內 60+ 分析文件',
  },
]

// 限制 (Limitations) — list honestly, do not trim
const limitations = [
  'Phase 2 目前是 pilot 規模證據（full run 在跑）',
  '7B 單一模型家族',
  '語意框架類誤導（圖文不一致）仍最弱',
  '合成↔真實 gap 收窄但未消除',
  '尚無人類受試者評估',
]

// 未來 (Future)
const future = [
  { tagZh: '近期', tagEn: 'Short-term', zh: 'full run GATE 判定寫入論文主結果' },
  { tagZh: '中期', tagEn: 'Mid-term', zh: '人類評估、多渲染器訓練' },
  { tagZh: '長期', tagEn: 'Long-term', zh: '把「誠實守門員」做成生成式 BI 工具標配元件' },
]

// Closing three stat cards
const closingCards = [
  { value: '0.8328', zh: '最終 Critic Misviz BalAcc', en: 'final Critic Misviz balanced accuracy' },
  { value: '0.349 vs 0.506', zh: 'Phase 2 critic 開 / 關 終點 P(mis)', en: 'endpoint P(mis) with the Phase 2 Critic ON / OFF' },
  { value: '−0.143', zh: 'full run ON 臂 held-out 變化 (live)', en: 'full-run ON-arm held-out change, live' },
]
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="結論" kicker-en="Conclusion"
      title-zh="對抗訓練煉出的 Critic，真的能教會 AI 不畫誤導圖" title-en="It really teaches the AI"
      lead-zh="RQ1 達成（0.8328 ≥ 0.65）；RQ2 在 pilot 規模成立，full run 驗證中、初步方向一致。"
      lead-en="RQ1 met; RQ2 holds at pilot scale, full run in progress and consistent."
      :accent="ACCENT"
    />

    <!-- 貢獻總結 (Contributions) table -->
    <section class="bg-white border border-outline-variant rounded-xl overflow-hidden shadow-sm">
      <div class="p-card-padding border-b border-outline-variant bg-surface-container-low flex items-center gap-2">
        <span class="material-symbols-outlined text-accent-conclusion">verified</span>
        <h2 class="font-headline-md text-headline-md text-accent-conclusion">
          貢獻總結<span class="en text-on-surface-variant font-normal text-body-sm"> (Contributions)</span>
        </h2>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-left border-collapse">
          <thead>
            <tr class="bg-surface-container-low text-on-surface-variant font-kicker text-kicker uppercase tracking-widest border-b border-outline-variant">
              <th class="px-6 py-4 w-16">#</th>
              <th class="px-6 py-4">貢獻<span class="en font-normal"> (Contribution)</span></th>
              <th class="px-6 py-4">證據<span class="en font-normal"> (Evidence)</span></th>
            </tr>
          </thead>
          <tbody class="divide-y divide-outline-variant">
            <tr v-for="row in contributions" :key="row.n" class="hover:bg-surface-bright transition-colors align-top">
              <td class="px-6 py-6 font-data-lg text-accent-conclusion">{{ row.n }}</td>
              <td class="px-6 py-6 font-body-sm font-semibold text-on-surface">{{ row.zh }}</td>
              <td class="px-6 py-6 font-data-sm text-on-surface-variant">{{ row.evidence }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- 限制 & 未來 (Limitations & Future) — two columns -->
    <section class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
      <!-- Left: Limitations as CaveatBox -->
      <CaveatBox :accent="ACCENT" label-zh="限制" label-en="Limitations">
        <ul class="mt-2 space-y-2">
          <li v-for="(lim, i) in limitations" :key="i" class="flex items-start gap-2">
            <span class="material-symbols-outlined text-accent-conclusion text-[16px] mt-0.5">circle</span>
            <span>{{ lim }}</span>
          </li>
        </ul>
      </CaveatBox>

      <!-- Right: Future as normal card -->
      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
        <h3 class="font-headline-md text-headline-md text-on-surface mb-6 flex items-center gap-2">
          <span class="material-symbols-outlined text-accent-conclusion">forward</span>
          未來<span class="en text-on-surface-variant font-normal text-body-sm"> (Future)</span>
        </h3>
        <div class="space-y-6">
          <div v-for="(f, i) in future" :key="i">
            <span class="font-bold text-accent-conclusion block mb-1 font-body-sm">
              {{ f.tagZh }}<span class="en font-normal"> ({{ f.tagEn }})</span>
            </span>
            <p class="font-body-sm text-on-surface-variant">{{ f.zh }}</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Closing pull-quote -->
    <section class="relative overflow-hidden py-12 flex flex-col items-center text-center">
      <div class="absolute inset-0 hatch-pattern opacity-20 -z-10"></div>
      <span class="material-symbols-outlined text-accent-conclusion text-6xl opacity-20 mb-2" style="font-variation-settings: 'FILL' 1;">format_quote</span>
      <blockquote class="max-w-4xl px-container-padding">
        <p class="font-display text-[clamp(22px,3.4vw,32px)] font-bold italic text-on-surface leading-snug mb-6">
          「這個研究最初的賭注是：對抗訓練能不能煉出一個看得懂誤導的 AI？六個月的答案是：能 —— 但不是靠把 RL 調得更好，而是靠把每一次失敗的原因挖到底。」
        </p>
        <cite class="en font-body-lg text-body-lg text-on-surface-variant not-italic">
          (The bet was whether adversarial training could forge an AI that understands misleadingness. After six months: yes — not by tuning RL harder, but by digging every failure to its root.)
        </cite>
      </blockquote>
    </section>

    <!-- Three closing stat cards -->
    <section class="grid grid-cols-1 md:grid-cols-3 gap-gutter">
      <StatCard
        v-for="c in closingCards"
        :key="c.value"
        :value="c.value"
        :caption-zh="c.zh"
        :caption-en="c.en"
        :accent="ACCENT"
      />
    </section>

    <!-- Q&A 備詢 (Appendix) -->
    <div class="flex flex-wrap items-center gap-2 border-t border-outline-variant pt-6">
      <span class="font-bold text-accent-conclusion font-body-sm">備詢<span class="en font-normal"> (Appendix)</span>：</span>
      <span class="font-body-sm text-on-surface-variant">
        28 型攻擊分類細目、bug 時間線、v22 全介入明細、full run 即時狀態、60+ 分析文件。<span class="en italic ml-1"> (On request: attack taxonomy, bug timeline, full v22 ablation, live full-run status, 60+ analysis docs.)</span>
      </span>
    </div>

    <TakeawayBar :accent="ACCENT">
      能 —— 但贏不是靠把 RL 調更好，而是把每一次失敗挖到底；對抗式自進化的偵測→生成閉環，因果驗證成立。<span class="en"> (Yes — won not by tuning RL harder but by digging every failure to its root; the adversarial detect→generate loop is causally validated.)</span>
    </TakeawayBar>
  </div>
</template>
