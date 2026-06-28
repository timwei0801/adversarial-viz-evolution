<script setup>
import StatCard from '../components/StatCard.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import { screens, go } from '../router.js'

const cards = [
  { value: '0.8328', zh: '最終 Critic 在 Misviz 外部基準 Balanced Accuracy（目標 0.65，超標 18pp）', en: 'final Critic BalAcc on the external Misviz benchmark (+18pp over target)' },
  { value: '0.971', zh: '複雜版面「誠實 vs 誤導」AUC', en: 'honest-vs-misleading AUC on complex layouts' },
  { value: '5.3%', zh: '真實誠實圖誤報率（原本 58.7%）', en: 'false-positive rate on real honest charts (was 58.7%)' },
  { value: '0.349 / 0.506', zh: 'Critic 開 / 關 兩臂的終點誤導機率（因果驗證）', en: 'endpoint misleadingness with the Critic ON / OFF' },
]
const explore = ['charts-that-lie', 'critic-bench', 'red-blue', 'wall-break', 'payoff']
const exploreScreens = explore.map((h) => screens.find((s) => s.hash === h)).filter(Boolean)
</script>

<template>
  <div class="space-y-section-gap">
    <!-- hero -->
    <section class="space-y-5 max-w-4xl pt-4">
      <span class="inline-block px-3 py-1 bg-accent-motiv text-white font-kicker text-kicker rounded-full">
        碩士論文 · 互動式成果展示<span class="en"> (Master's thesis · interactive results showcase)</span>
      </span>
      <h1 class="font-display text-[clamp(34px,6vw,56px)] font-bold leading-[1.1] text-primary tracking-tight">
        對抗式自進化視覺化系統
      </h1>
      <p class="font-headline-md text-headline-md text-on-surface-variant">
        紅藍對抗訓練 · 讓 AI 產生高品質、不誤導的視覺化<br />
        <span class="en text-on-surface/50">Red–Blue adversarial training for honest, high-quality charts</span>
      </p>
      <p class="font-body-lg text-body-lg text-on-surface leading-relaxed max-w-3xl">
        對抗訓練煉出來的 Critic（誤導鑑識官），能<span class="font-bold text-accent-motiv">因果性地</span>教會 AI 生成器不畫誤導圖。
        <span class="en block text-on-surface-variant mt-1">An adversarially-trained Critic causally teaches a generator to stop drawing misleading charts.</span>
      </p>
    </section>

    <!-- 4 stat cards -->
    <section class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-gutter">
      <StatCard
        v-for="c in cards"
        :key="c.value"
        :value="c.value"
        :caption-zh="c.zh"
        :caption-en="c.en"
        accent="accent-motiv"
      />
    </section>

    <!-- explore row -->
    <section class="space-y-4">
      <h2 class="font-headline-md text-headline-md text-primary">開始探索<span class="en text-on-surface-variant"> (Start exploring)</span></h2>
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-gutter">
        <button
          v-for="s in exploreScreens"
          :key="s.hash"
          @click="go(s.hash)"
          class="text-left bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover:border-accent-motiv hover:-translate-y-0.5 transition-all group"
        >
          <div class="w-9 h-9 rounded-lg flex items-center justify-center mb-3" :class="`bg-${s.accent}/10`">
            <span class="material-symbols-outlined" :class="`text-${s.accent}`">arrow_forward</span>
          </div>
          <div class="font-body-sm font-bold text-on-surface">{{ s.zh }}</div>
          <div class="en font-body-sm text-on-surface-variant text-[12px]">{{ s.en }}</div>
        </button>
      </div>
    </section>

    <TakeawayBar accent="accent-motiv">
      偵測 → 生成的閉環，本研究第一個做出來並用對照實驗因果驗證。<span class="en"> (The detect→generate closed loop, first built and causally validated here.)</span>
    </TakeawayBar>
  </div>
</template>
