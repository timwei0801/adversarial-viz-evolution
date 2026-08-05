<script setup>
import StatCard from '../components/StatCard.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import { screens, go } from '../router.js'
import archFigure from '../assets/figures/system-architecture.png'

const cards = [
  { value: '0.8328', zh: '最終 Critic 在 Misviz 外部基準 Balanced Accuracy（目標 0.65，超標 18pp）', en: 'final Critic BalAcc on the external Misviz benchmark (+18pp over target)' },
  { value: '0.971', zh: '複雜版面「誠實 vs 誤導」AUC', en: 'honest-vs-misleading AUC on complex layouts' },
  { value: '5.3%', zh: '真實誠實圖誤報率（原本 58.7%）', en: 'false-positive rate on real honest charts (was 58.7%)' },
  { value: '0.349 / 0.506', zh: 'Critic 開 / 關 兩臂的終點誤導機率（因果驗證）', en: 'endpoint misleadingness with the Critic ON / OFF' },
]
const explore = ['charts-that-lie', 'critic-bench', 'red-blue', 'wall-break', 'payoff']
const exploreScreens = explore.map((h) => screens.find((s) => s.hash === h)).filter(Boolean)

// 作者資訊
const author = {
  name: '魏祺紘',
  nameEn: 'Chi-Hung Wei',
  dept: '淡江大學 統計與資料科學學系 數據科學所',
  deptEn: 'Data Science, Dept. of Statistics & Data Science, Tamkang University',
  advisor: '高君豪',
  advisorEn: 'Chun-Hao Kao',
  date: '2026 年',
  dateEn: '2026',
}

// 作者照片 — 目前用佔位頭像（姓名首字）。要換成真照片：
//   1. 把照片放到 showcase/src/assets/author.jpg
//   2. 解除下一行 import 的註解，並把 authorPhoto 改成該 import
// import authorPhotoFile from '../assets/author.jpg'
const authorPhoto = null // ← 換成 authorPhotoFile 即可顯示真照片
const authorInitial = '魏' // 佔位頭像顯示的字（換成真照片後此字不再顯示）

// 心路歷程（作者本人內容）。要再調整語氣/長度，直接改 lead / paras 即可。
const journey = {
  lead: '這份研究最初的假設，幾乎每一條都被實驗推翻了一次；而真正的進展，每一次都是從一場失敗裡長出來的。',
  leadEn: 'Almost every assumption I started with was overturned by an experiment at least once — and every real step forward grew out of a failure.',
  paras: [
    {
      zh: '會做這個題目，是因為我一直覺得「圖表說謊」這件事被嚴重低估了。資料明明沒有造假，光是把座標軸截一段、改個比例、刪掉幾個不利的資料點，就能讓一張誠實的數據「說出」完全相反的結論。而現在的 AI 只對使用者的要求負責，沒有人在系統裡扮演那個會說「這樣畫會誤導讀者」的守門員。我想做的，就是讓 AI 自己長出這雙眼睛。',
      en: 'I took on this topic because I felt the problem of "charts that lie" is badly underrated. The data needn\'t be fabricated — just truncate an axis, rescale, or drop a few inconvenient points, and an honest dataset can be made to "say" the opposite. Today\'s AI only answers to the user\'s request; no one in the loop plays the gatekeeper that says "drawing it this way misleads the reader." I wanted the AI to grow that pair of eyes itself.',
    },
    {
      zh: '一開始我以為「把對抗式 RL 調好」就會成功，於是花了二十幾個版本去調獎勵、調課程、調多樣性——內部指標一路變好，第一次拿真實世界的圖去外部評測，卻全部撞牆，準確率卡在比丟硬幣還差的天花板上。那段時間最難的不是技術，而是接受一件殘酷的事：「機制有改善，不代表任務真的有用。」內部曲線再漂亮，對真實世界沒幫助就是沒幫助。',
      en: 'At first I assumed that getting the adversarial RL right would be enough, so I spent twenty-odd versions tuning rewards, curriculum and diversity. The internal metrics kept improving — yet the first external eval on real-world charts hit a wall, stuck on a ceiling worse than a coin flip. The hardest part was not the engineering but accepting something brutal: "a better mechanism does not mean a more useful task." However pretty the internal curves looked, useless in the real world is still useless.',
    },
    {
      zh: '轉折點不是某個聰明的點子，而是一個反常：文獻說一定有效的多樣性方法，在我這裡全部沒有反應。我盯著這個異常很久，最後決定不繞過它、而是順著它往下挖——才發現是一個藏在訓練框架底層的靜默 bug：它在源頭就讓所有多樣性方法失效，難怪我怎麼調都沒用。那一刻我才明白，前面撞的不是我的牆，是別人沒發現的坑。',
      en: 'The turning point was not a clever idea but an anomaly: diversity methods the literature swore were effective did nothing in my setup. I stared at that anomaly for a long time, then decided not to route around it but to dig straight in — and found a silent bug buried deep in the training framework. It nullified every diversity method at the source; no wonder nothing I tuned ever mattered. That was when I realised the wall I had been hitting was not mine — it was a pit no one else had noticed.',
    },
    {
      zh: '把那幾行修好之後，路才真正打開。我回去把每一個失敗的根因逐一治好——過度警報、合成到真實的落差、規則與學習的分工——最後讓 Critic 在外部基準從 0.46 一路爬到 0.8328，超標 18 個百分點；真實誠實圖的誤報率也從近六成壓到 5% 出頭。更重要的是，這個 Critic 能反過來放進生成器的獎勵，用對照實驗證明它「因果性地」教會了 AI 不畫誤導圖。',
      en: 'Once those few lines were fixed, the path finally opened. I went back and root-caused every failure one by one — over-flagging, the synthetic-to-real gap, the division of labour between rules and learning — until the Critic climbed from 0.46 to 0.8328 on the external benchmark, 18 points over target, and the false-positive rate on real honest charts dropped from nearly 60% to just over 5%. More importantly, that Critic could be folded back into the generator\'s reward, and a controlled experiment showed it causally taught the AI to stop drawing misleading charts.',
    },
    {
      zh: '如果這份研究教會我一件事，那就是：真正的進展，往往來自把每一次失敗的根因挖到底，而不是把模型調得更花俏。負結果不是終點，它常常是還沒被讀懂的線索。謝謝這一路上願意陪我把每個坑挖到底的人。',
      en: 'If this work taught me one thing: real progress usually comes from root-causing every failure to the end, not from tuning the model to look fancier. A negative result is not a dead end — it is often a clue not yet understood. Thank you to everyone who was willing to dig every pit to the bottom with me along the way.',
    },
  ],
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
    <section v-reveal class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-gutter">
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
    <section v-reveal class="grid grid-cols-1 lg:grid-cols-2 gap-gutter">
      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-3 hover-lift">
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

      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-3 hover-lift">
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

    <!-- 系統架構圖 (論文圖 3-1) -->
    <section v-reveal class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm space-y-4">
      <div class="flex items-center gap-2">
        <span class="material-symbols-outlined text-accent-motiv">account_tree</span>
        <h2 class="font-headline-md text-headline-md text-primary">系統架構<span class="en text-on-surface-variant font-normal"> (System architecture)</span></h2>
      </div>
      <figure class="space-y-2">
        <div class="rounded-lg border border-outline-variant overflow-hidden bg-white">
          <img :src="archFigure" alt="對抗式自進化視覺化系統整體架構" class="w-full h-auto" />
        </div>
        <figcaption class="text-[12px] text-on-surface-variant text-center">
          圖 3-1 · 對抗式自進化視覺化系統整體架構：Phase 1 紅藍對抗訓練 → Evolved Blue Agent（Critic）→ Phase 2 自進化生成。
          <span class="en"> (Fig 3-1 · system architecture: Phase-1 adversarial training → evolved Critic → Phase-2 self-evolving generation.)</span>
        </figcaption>
      </figure>
    </section>

    <!-- 研究問題 -->
    <section v-reveal class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
      <div v-for="rq in rqs" :key="rq.tag" class="bg-surface-container-low border border-outline-variant rounded-xl p-card-padding hover-lift">
        <div class="flex items-center justify-between mb-2">
          <span class="font-data-lg text-data-lg text-accent-motiv">{{ rq.tag }}</span>
          <span class="font-data-sm text-[12px] text-emerald-700 bg-emerald-500/10 px-2 py-0.5 rounded-full border border-emerald-500/20">{{ rq.verdict }}</span>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface">{{ rq.zh }}</p>
        <p class="en text-[12px] text-on-surface-variant mt-1">{{ rq.en }}</p>
      </div>
    </section>

    <!-- 作者 + 心路歷程 -->
    <section v-reveal class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm">
      <div class="grid grid-cols-1 md:grid-cols-[auto_1fr] gap-8 items-start">
        <!-- 作者卡（照片 + 基本資訊） -->
        <div class="flex flex-col items-center text-center md:w-52 mx-auto">
          <div class="w-32 h-32 rounded-full overflow-hidden border-4 border-primary-fixed-dim/40 shadow-sm bg-surface-container flex items-center justify-center">
            <img v-if="authorPhoto" :src="authorPhoto" :alt="author.name" class="w-full h-full object-cover" />
            <span v-else class="font-display text-[44px] font-bold text-primary/70 select-none">{{ authorInitial }}</span>
          </div>
          <div class="mt-4 font-headline-md text-headline-md text-primary">{{ author.name }}</div>
          <div class="en text-[12px] text-on-surface-variant">{{ author.nameEn }}</div>
          <div class="mt-3 space-y-1 text-[12.5px] text-on-surface-variant">
            <div>{{ author.dept }}</div>
            <div>指導教授 · {{ author.advisor }}</div>
            <div class="font-data-sm">{{ author.date }}</div>
          </div>
        </div>

        <!-- 心路歷程 -->
        <div class="space-y-3">
          <div class="flex items-center gap-2">
            <span class="material-symbols-outlined text-accent-motiv">edit_note</span>
            <h2 class="font-headline-md text-headline-md text-primary">研究心路歷程<span class="en text-on-surface-variant font-normal"> (Behind the research)</span></h2>
          </div>
          <p class="font-body-lg text-body-lg text-on-surface italic leading-relaxed border-l-4 border-accent-motiv pl-4">
            「{{ journey.lead }}」
            <span class="en block not-italic text-body-sm text-on-surface-variant mt-1">“{{ journey.leadEn }}”</span>
          </p>
          <p v-for="(para, i) in journey.paras" :key="i" class="font-body-sm text-body-sm text-on-surface-variant leading-relaxed">
            {{ para.zh }}
            <span class="en block text-on-surface/50 mt-1">{{ para.en }}</span>
          </p>
        </div>
      </div>
    </section>

    <!-- explore row -->
    <section v-reveal class="space-y-4">
      <h2 class="font-headline-md text-headline-md text-primary">開始探索<span class="en text-on-surface-variant"> (Start exploring)</span></h2>
      <div class="grid grid-cols-2 lg:grid-cols-5 gap-gutter">
        <button
          v-for="s in exploreScreens"
          :key="s.hash"
          @click="go(s.hash)"
          class="text-left bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover:border-accent-motiv hover-press group"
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
