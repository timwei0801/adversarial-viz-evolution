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

// 作者資訊 — 佔位符，請替換成真實資訊
const author = {
  name: '作者姓名',
  nameEn: 'Author Name',
  dept: '系所名稱',
  deptEn: 'Department',
  advisor: '指導教授',
  advisorEn: 'Advisor',
  date: '2026 年',
  dateEn: '2026',
}

// 研究問題
const rqs = [
  { tag: 'RQ1', zh: '對抗訓練能不能煉出一個「看得懂誤導」的 Critic？', en: 'Can adversarial training forge a Critic that recognizes misleadingness?', verdict: '✅ 0.8328 ≥ 0.65' },
  { tag: 'RQ2', zh: '這個 Critic 能不能反過來教會生成器「不畫誤導圖」？', en: 'Can that Critic teach a generator to stop producing misleading charts?', verdict: '✅ pilot 成立' },
]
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

      <!-- 作者資訊 (placeholders — 請替換) -->
      <div class="flex flex-wrap gap-x-8 gap-y-2 pt-3 border-t border-outline-variant">
        <div>
          <div class="text-[10px] uppercase tracking-wider text-on-surface-variant">作者<span class="en"> (Author)</span></div>
          <div class="font-body-sm font-bold text-on-surface">{{ author.name }}</div>
        </div>
        <div>
          <div class="text-[10px] uppercase tracking-wider text-on-surface-variant">指導教授<span class="en"> (Advisor)</span></div>
          <div class="font-body-sm font-bold text-on-surface">{{ author.advisor }}</div>
        </div>
        <div>
          <div class="text-[10px] uppercase tracking-wider text-on-surface-variant">系所<span class="en"> (Dept.)</span></div>
          <div class="font-body-sm font-bold text-on-surface">{{ author.dept }}</div>
        </div>
        <div>
          <div class="text-[10px] uppercase tracking-wider text-on-surface-variant">年份<span class="en"> (Year)</span></div>
          <div class="font-body-sm font-bold text-on-surface">{{ author.date }}</div>
        </div>
      </div>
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

    <!-- 動機 + 理念 -->
    <section class="grid grid-cols-1 lg:grid-cols-2 gap-gutter">
      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-3">
        <div class="flex items-center gap-2">
          <span class="material-symbols-outlined text-accent-hook">lightbulb</span>
          <h2 class="font-headline-md text-headline-md text-primary">研究動機<span class="en text-on-surface-variant font-normal"> (Motivation)</span></h2>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface leading-relaxed">
          AI 生成圖表越來越普及，但<b>誤導不需要竄改數據</b> —— 光是截斷軸、改比例、刪資料點等渲染選擇，就能讓一筆誠實的數據「說謊」。
          現有大型語言模型只對使用者的要求負責，系統中<b>缺乏一個守門員</b>告訴它「這樣畫會誤導讀者」。
        </p>
        <ul class="space-y-1.5 text-body-sm text-on-surface-variant">
          <li class="flex gap-2"><span class="text-accent-hook">▸</span>誤導是渲染層的選擇，光驗數據抓不到，偵測器必須「看圖」</li>
          <li class="flex gap-2"><span class="text-accent-hook">▸</span>主流 7B 視覺模型偵測準確率僅約 40%，合成→真實落差大</li>
          <li class="flex gap-2"><span class="text-accent-hook">▸</span>生成端缺乏「誠實守門」的訊號回饋</li>
        </ul>
      </div>

      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-3">
        <div class="flex items-center gap-2">
          <span class="material-symbols-outlined text-accent-method">hub</span>
          <h2 class="font-headline-md text-headline-md text-primary">核心理念<span class="en text-on-surface-variant font-normal"> (Core idea)</span></h2>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface leading-relaxed">
          與其手寫規則，不如讓<b>紅方（攻擊者）與藍方（偵測者）對抗共演化</b>：紅方不斷發明新的誤導手法、藍方被迫學會更廣的偵測力。
          練出的藍方 Critic，再<b>回灌到生成器的獎勵</b>，形成「偵測 → 生成」的閉環，讓生成器主動避開誤導。
        </p>
        <div class="bg-accent-method/5 border-l-4 border-accent-method p-3 rounded-r">
          <p class="font-body-sm text-body-sm text-on-surface italic">
            「不是把 RL 調得更好，而是把每一次失敗的根因挖到底、逐一治好。」
          </p>
        </div>
      </div>
    </section>

    <!-- 系統架構圖 -->
    <section class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-5">
      <div class="flex items-center gap-2">
        <span class="material-symbols-outlined text-accent-motiv">account_tree</span>
        <h2 class="font-headline-md text-headline-md text-primary">系統架構<span class="en text-on-surface-variant font-normal"> (System architecture)</span></h2>
      </div>

      <div class="flex flex-col lg:flex-row items-stretch gap-3">
        <!-- Phase 1 -->
        <div class="flex-1 border-2 border-accent-method/30 rounded-xl p-4 bg-accent-method/5">
          <div class="text-[10px] uppercase tracking-wider text-accent-method font-bold mb-2">Phase 1 · 對抗訓練</div>
          <div class="flex items-center justify-center gap-3 py-3">
            <div class="text-center">
              <div class="w-14 h-14 rounded-xl bg-error/10 border border-error/30 flex items-center justify-center text-2xl">🔴</div>
              <div class="text-[11px] font-bold text-error mt-1">Red<br>攻擊者</div>
            </div>
            <div class="flex flex-col items-center text-on-surface-variant">
              <span class="material-symbols-outlined text-lg">swap_horiz</span>
              <span class="text-[9px]">對抗</span>
            </div>
            <div class="text-center">
              <div class="w-14 h-14 rounded-xl bg-accent-method/10 border border-accent-method/30 flex items-center justify-center text-2xl">🔵</div>
              <div class="text-[11px] font-bold text-accent-method mt-1">Blue<br>偵測者</div>
            </div>
          </div>
          <p class="text-[11px] text-on-surface-variant text-center">紅藍共演化 → 練出 Critic</p>
        </div>

        <!-- arrow -->
        <div class="flex lg:flex-col items-center justify-center text-on-surface-variant px-2">
          <span class="material-symbols-outlined text-2xl">arrow_forward</span>
        </div>

        <!-- Critic -->
        <div class="flex-1 border-2 border-accent-break/40 rounded-xl p-4 bg-accent-break/5 flex flex-col items-center justify-center">
          <div class="w-16 h-16 rounded-xl bg-accent-break/10 border border-accent-break/30 flex items-center justify-center text-3xl">🛡️</div>
          <div class="font-bold text-accent-break mt-2 text-center">Evolved Critic</div>
          <div class="text-[11px] text-on-surface-variant text-center mt-1">誤導鑑識官<br>BalAcc 0.8328</div>
        </div>

        <!-- arrow -->
        <div class="flex lg:flex-col items-center justify-center text-on-surface-variant px-2">
          <span class="material-symbols-outlined text-2xl">arrow_forward</span>
        </div>

        <!-- Phase 2 -->
        <div class="flex-1 border-2 border-accent-phase2/30 rounded-xl p-4 bg-accent-phase2/5">
          <div class="text-[10px] uppercase tracking-wider text-accent-phase2 font-bold mb-2">Phase 2 · 自進化</div>
          <div class="flex items-center justify-center gap-3 py-3">
            <div class="text-center">
              <div class="w-14 h-14 rounded-xl bg-accent-phase2/10 border border-accent-phase2/30 flex items-center justify-center text-2xl">🎨</div>
              <div class="text-[11px] font-bold text-accent-phase2 mt-1">Generator<br>生成器</div>
            </div>
            <div class="flex flex-col items-center text-on-surface-variant">
              <span class="material-symbols-outlined text-lg">replay</span>
              <span class="text-[9px]">獎勵回饋</span>
            </div>
            <div class="text-center">
              <div class="w-14 h-14 rounded-xl bg-accent-break/10 border border-accent-break/30 flex items-center justify-center text-2xl">🛡️</div>
              <div class="text-[11px] font-bold text-accent-break mt-1">Critic<br>守門員</div>
            </div>
          </div>
          <p class="text-[11px] text-on-surface-variant text-center">Critic 進獎勵 → 生成器學會不誤導</p>
        </div>
      </div>
    </section>

    <!-- 研究問題 -->
    <section class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
      <div v-for="rq in rqs" :key="rq.tag" class="bg-surface-container-low border border-outline-variant rounded-xl p-card-padding">
        <div class="flex items-center justify-between mb-2">
          <span class="font-data-lg text-data-lg text-accent-motiv">{{ rq.tag }}</span>
          <span class="font-data-sm text-[12px] text-emerald-700 bg-emerald-500/10 px-2 py-0.5 rounded-full border border-emerald-500/20">{{ rq.verdict }}</span>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface">{{ rq.zh }}</p>
        <p class="en text-[12px] text-on-surface-variant mt-1">{{ rq.en }}</p>
      </div>
    </section>

    <!-- explore row -->
    <section class="space-y-4">
      <h2 class="font-headline-md text-headline-md text-primary">開始探索<span class="en text-on-surface-variant"> (Start exploring)</span></h2>
      <div class="grid grid-cols-2 lg:grid-cols-5 gap-gutter">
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
