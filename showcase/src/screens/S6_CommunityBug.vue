<script setup>
import SectionHeader from '../components/SectionHeader.vue'
import TakeawayBar from '../components/TakeawayBar.vue'

// All data inline (from stitch-prompts/05-community-bug.md) — no charts on this screen.
const steps = [
  {
    n: 1,
    zh: '我們設定 temperature = 1.0',
    sub: '= 全域預設值',
    en: 'We set temperature = 1.0, which equals the global default',
  },
  {
    n: 2,
    zh: 'transformers ≥ 4.50 判定『使用者沒改』→ 靜默覆蓋',
    en: "judges 'user didn't change it' → silently overrides",
  },
  {
    n: 3,
    zh: '改成 Qwen-VL 內建值',
    mono: 'temperature = 1e-6, top_k = 1 (= greedy)',
    en: "replaced with Qwen's bundled near-greedy config",
  },
  {
    n: 4,
    zh: 'GRPO 群組 8 條 rollout 幾乎相同',
    en: 'the 8 group rollouts come out nearly identical',
  },
  {
    n: 5,
    zh: '群組內優勢歸零 → 任何多樣性方法都不可能生效',
    en: 'within-group advantage → 0, so no diversity method can work',
    error: true,
  },
]

const rows = [
  { version: 'v18', before: '1.000', after: '0.708' },
  { version: 'v19a (+DAPO)', before: '1.000', after: '0.800' },
  { version: 'v19b (+GAPO)', before: '1.000', after: '0.758' },
  { version: 'v19d (全 stack / full stack)', before: '1.000', after: '0.667 ⭐', star: true },
]
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="撞牆與診斷" kicker-en="The wall · diagnosis"
      title-zh="一個讓六週訓練全在『近-greedy』取樣的靜默 Bug" title-en="The silent bug"
      lead-zh="文獻說一定有效的多樣性方法全部沒反應 —— 這個反常本身就是線索。"
      lead-en="Every diversity method the literature swears by did nothing — that anomaly was the clue."
      accent="accent-bug"
    />

    <!-- Mechanism flow: vertical stack of 5 connected step-cards -->
    <section class="space-y-4">
      <h3 class="font-headline-md text-headline-md text-primary">
        機制流程圖<span class="en text-on-surface-variant"> (Mechanism flow)</span>
      </h3>
      <div class="flex flex-col items-center">
        <template v-for="(s, i) in steps" :key="s.n">
          <div
            class="w-full max-w-2xl rounded-xl p-card-padding shadow-sm transition-all"
            :class="s.error
              ? 'bg-error/5 border-2 border-error'
              : 'bg-white border border-outline-variant hover:-translate-y-0.5'"
          >
            <div class="flex items-start gap-4">
              <div
                class="w-8 h-8 shrink-0 rounded-full flex items-center justify-center font-bold text-white"
                :class="s.error ? 'bg-error' : 'bg-accent-bug'"
              >
                {{ s.n }}
              </div>
              <div>
                <div
                  class="font-headline-md text-headline-md"
                  :class="s.error ? 'text-error' : 'text-primary'"
                >
                  {{ s.zh }}
                </div>
                <div
                  v-if="s.mono"
                  class="font-data-sm text-data-sm text-accent-bug mt-1"
                >
                  {{ s.mono }}
                </div>
                <div
                  class="font-body-sm text-body-sm mt-1"
                  :class="s.error ? 'text-error/80' : 'text-on-surface-variant'"
                >
                  <template v-if="s.sub">{{ s.sub }} </template><span class="en">({{ s.en }})</span>
                </div>
              </div>
            </div>
          </div>
          <span
            v-if="i < steps.length - 1"
            class="material-symbols-outlined text-accent-bug my-2"
          >arrow_downward</span>
        </template>
      </div>
    </section>

    <!-- Before → after table -->
    <section class="space-y-4">
      <h3 class="font-headline-md text-headline-md text-primary">
        修復前後<span class="en text-on-surface-variant"> (Before → after)</span>
        <span class="en font-body-sm text-on-surface-variant font-normal"> · 數字越低越多樣 (lower = more diverse)</span>
      </h3>
      <div class="overflow-x-auto border border-outline-variant rounded-xl">
        <table class="w-full text-left border-collapse">
          <thead>
            <tr class="bg-surface-container-low border-b border-outline-variant">
              <th class="p-4 font-kicker text-kicker uppercase text-on-surface-variant">
                版本<span class="en"> (version)</span>
              </th>
              <th class="p-4 font-kicker text-kicker uppercase text-on-surface-variant">
                修復前 top-1 佔比<span class="en"> (before)</span>
              </th>
              <th class="p-4 font-kicker text-kicker uppercase text-on-surface-variant">
                修復後<span class="en"> (after)</span>
              </th>
            </tr>
          </thead>
          <tbody class="divide-y divide-outline-variant bg-white">
            <tr v-for="r in rows" :key="r.version" :class="r.star ? 'bg-accent-bug/5' : ''">
              <td class="p-4 font-data-sm text-data-sm" :class="r.star ? 'font-bold text-primary' : 'text-on-surface'">
                {{ r.version }}
              </td>
              <td class="p-4 font-data-sm text-data-sm text-on-surface-variant">{{ r.before }}</td>
              <td
                class="p-4 font-data-sm text-data-sm"
                :class="r.star ? 'font-bold text-accent-bug' : 'text-on-surface'"
              >
                {{ r.after }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="p-4 bg-surface-container-low border-l-4 border-accent-bug rounded-r font-body-sm text-on-surface-variant italic">
        修復 = 4 行 patch（預設值各 bump 一個 ulp，使取樣不再 bit-equivalent）。修復後，2025 文獻 stack 方向上確實有效。
        <span class="en not-italic"> (The fix is a 4-line patch; afterwards the 2025 literature stack does help directionally.)</span>
      </div>
    </section>

    <!-- Three insight cards -->
    <section class="grid grid-cols-1 md:grid-cols-3 gap-gutter">
      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover:-translate-y-0.5 transition-all">
        <div class="flex items-center gap-2 mb-4">
          <span class="material-symbols-outlined text-accent-bug">search</span>
          <h4 class="font-headline-md text-headline-md text-primary">觸發線索<span class="en text-on-surface-variant"> (The tell)</span></h4>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface-variant">
          v19 文獻 stack 全數失效、Red top-1 攻擊組合佔比全程 = 1.00 不動 —— 太反常。
          <span class="en block mt-1 text-on-surface/60">(The whole v19 stack went dead and Red's top-1 combo share stayed pinned at 1.00 — far too anomalous.)</span>
        </p>
      </div>

      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover:-translate-y-0.5 transition-all">
        <div class="flex items-center gap-2 mb-4">
          <span class="material-symbols-outlined text-accent-bug">public</span>
          <h4 class="font-headline-md text-headline-md text-primary">回饋社群<span class="en text-on-surface-variant"> (Gave back)</span></h4>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface-variant">
          完整 bug report → <span class="font-data-sm text-data-sm bg-surface-container px-1 py-0.5 rounded">huggingface/trl issue #5783</span>；事後查證為 <span class="font-data-sm text-data-sm bg-surface-container px-1 py-0.5 rounded">transformers #42762</span> 的獨立再發現（上游已修，但穩定版 TRL 0.24.x 用戶仍中招）。
          <span class="en block mt-1 text-on-surface/60">(Filed a full bug report; later confirmed an independent rediscovery of an upstream-fixed issue that still bites stable TRL 0.24.x users.)</span>
        </p>
      </div>

      <div class="bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm hover:-translate-y-0.5 transition-all">
        <div class="flex items-center gap-2 mb-4">
          <span class="material-symbols-outlined text-accent-bug">school</span>
          <h4 class="font-headline-md text-headline-md text-primary">教訓<span class="en text-on-surface-variant"> (Lesson)</span></h4>
        </div>
        <p class="font-body-sm text-body-sm text-on-surface-variant">
          「文獻方法全部沒反應」本身就是訊號 —— 先懷疑底層管線，而不是自己的假設。
          <span class="en block mt-1 text-on-surface/60">("Every literature method does nothing" is itself a signal — suspect the underlying pipeline before your own hypothesis.)</span>
        </p>
      </div>
    </section>

    <TakeawayBar accent="accent-bug">
      當文獻保證有效的方法全部沒反應，先去查管線 —— 那次反常，挖出一個社群級的靜默 bug。<span class="en"> (When methods that should work all go silent, audit the pipeline — that anomaly uncovered a community-level bug.)</span>
    </TakeawayBar>
  </div>
</template>
