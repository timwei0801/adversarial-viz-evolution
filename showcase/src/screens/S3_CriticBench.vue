<script setup>
import { computed, onMounted, ref } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import GaugeBar from '../components/GaugeBar.vue'
import VerdictPill from '../components/VerdictPill.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import gallery from '../data/gallery.json'

// inline every staged gallery image (data URIs in the single-file build)
const modules = import.meta.glob('../assets/gallery/*.png', { eager: true, import: 'default' })
const imgUrl = {}
for (const [p, u] of Object.entries(modules)) imgUrl[p.split('/').pop()] = u

const THR = gallery.threshold_B
const tabs = [
  { key: 'complex', zh: '複雜版面對照', en: 'Complex-layout pairs', descZh: '同一筆資料的『誠實版 vs 誤導版』。新 Critic 在複雜多序列版面 AUC 0.971。', descEn: 'Honest vs misleading versions of the same data; AUC 0.971 on complex layouts.' },
  { key: 'htp_overflag', zh: '早期誤判紀錄', en: 'Early-critic false alarms', descZh: '真實、誠實的網路圖表，卻被早期 over-flagger Critic 打到 P(mis)≈0.99 —— 第四章的負結果。', descEn: 'Real honest web charts the early over-flagger scored ~0.99.' },
  { key: 'axis_demo', zh: '攻擊手法演示', en: 'Attack demonstrations', descZh: '資料一字未改，只動渲染參數，視覺就完全變樣。', descEn: 'Not one datum changed — only render params.' },
]
const activeTab = ref('complex')
const selected = ref(null)

const items = computed(() => (gallery[activeTab.value] || []).map((it) => ({ ...it, url: imgUrl[it.img] })))

function pickTab(k) {
  activeTab.value = k
  const first = (gallery[k] || []).find((x) => x.p_mis != null) || gallery[k][0]
  selected.value = first ? { ...first, url: imgUrl[first.img] } : null
}
function select(it) { selected.value = it }

const pmisColor = computed(() => {
  if (!selected.value || selected.value.p_mis == null) return 'text-primary'
  return selected.value.flagged ? 'text-error' : 'text-emerald-600'
})

onMounted(() => { pickTab('complex') })
</script>

<template>
  <div class="space-y-section-gap">
    <SectionHeader
      kicker-zh="工具核心" kicker-en="The core tool"
      title-zh="Critic 評分台" title-en="Critic bench"
      lead-zh="點任一張圖，看誤導鑑識 Critic 給的真實判定。所有分數都是專案評測的真值，非示意。"
      lead-en="Click any chart to see the real verdict from the misleadingness Critic — every score is a real eval output."
      accent="accent-method"
    />

    <!-- tabs -->
    <section class="space-y-gutter">
      <div class="flex border-b border-outline-variant overflow-x-auto">
        <button
          v-for="t in tabs" :key="t.key"
          @click="pickTab(t.key)"
          class="px-6 py-3 font-body-sm whitespace-nowrap transition-colors"
          :class="activeTab === t.key ? 'font-bold text-accent-method border-b-2 border-accent-method' : 'text-on-surface-variant hover:text-accent-method'"
        >
          {{ t.zh }}<span class="en"> ({{ t.en }})</span>
        </button>
      </div>
      <div class="bg-accent-method/5 border-l-4 border-accent-method p-4 flex items-start gap-4">
        <span class="material-symbols-outlined text-accent-method mt-0.5">info</span>
        <p class="font-body-sm text-on-surface">
          {{ tabs.find((t) => t.key === activeTab).descZh }}<span class="en opacity-70"> ({{ tabs.find((t) => t.key === activeTab).descEn }})</span>
        </p>
      </div>
    </section>

    <!-- grid + inspector -->
    <section v-reveal class="grid grid-cols-12 gap-gutter">
      <div class="col-span-12 lg:col-span-7 grid grid-cols-3 md:grid-cols-4 gap-4">
        <button
          v-for="(it, i) in items" :key="i"
          @click="select(it)"
          class="relative aspect-square bg-white rounded-lg overflow-hidden group shadow-sm hover-press"
          :class="selected && selected.img === it.img ? 'border-2 border-accent-method' : 'border border-outline-variant hover:border-accent-method/50'"
        >
          <img :src="it.url" :alt="it.chart_type || 'chart'" class="w-full h-full object-contain" loading="lazy" />
          <div v-if="it.flagged != null"
               class="absolute top-2 left-2 px-1.5 py-0.5 text-[10px] font-bold rounded border"
               :class="it.flagged ? 'bg-error/10 text-error border-error/20' : 'bg-emerald-500/10 text-emerald-700 border-emerald-500/20'">
            {{ it.flagged ? '判為誤導' : '判為誠實' }}
          </div>
          <div class="absolute bottom-2 right-2 px-1.5 py-0.5 bg-black/60 text-white text-[10px] rounded backdrop-blur-sm">
            {{ it.ground_truth === 'misleading' ? '誤導' : '誠實' }}
          </div>
        </button>
      </div>

      <!-- inspector — 放大圖在上、鑑識資訊濃縮在下 -->
      <div class="col-span-12 lg:col-span-5 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-4 lg:sticky lg:top-20 h-fit">
        <div class="flex items-baseline justify-between gap-3">
          <h3 class="font-headline-md text-headline-md text-primary">鑑識詳情<span class="en text-on-surface-variant font-normal"> (Inspector)</span></h3>
          <p class="font-body-sm text-on-surface-variant text-[12px]">對選定圖表的 Critic 分析</p>
        </div>

        <template v-if="selected">
          <!-- 放大圖 -->
          <div class="relative rounded-lg border border-outline-variant bg-surface-container-low overflow-hidden">
            <img :src="selected.url" :alt="selected.chart_type || 'chart'" class="w-full h-auto max-h-[420px] object-contain" />
            <span class="absolute top-2.5 right-2.5 px-2 py-0.5 text-[11px] font-bold rounded-full backdrop-blur-sm"
                  :class="selected.ground_truth === 'misleading' ? 'bg-error/85 text-white' : 'bg-emerald-600/85 text-white'">
              GT · {{ selected.ground_truth === 'misleading' ? '誤導' : '誠實' }}
            </span>
          </div>

          <!-- 濃縮資訊：分數 + gauge + 判定 一行 -->
          <div v-if="selected.p_mis != null" class="space-y-3 pt-1">
            <div class="flex items-end justify-between gap-3">
              <div class="flex items-end gap-2">
                <div class="font-data-lg text-[40px] leading-none tracking-tight" :class="pmisColor">{{ selected.p_mis.toFixed(3) }}</div>
                <div class="font-body-sm text-on-surface-variant mb-1 text-[12px]">P(mis)</div>
              </div>
              <VerdictPill :flagged="selected.flagged" :correct="selected.correct ?? null" />
            </div>
            <GaugeBar :value="selected.p_mis" :threshold="THR" />
          </div>
          <div v-else class="bg-surface-container-low border-l-4 border-accent-hook p-3 font-body-sm text-on-surface-variant rounded-r text-[13px]">
            示範對照用途，無單張評分。<span class="en"> (Illustrative pair — no single-image score.)</span>
          </div>

          <!-- 濃縮中繼資料：緊湊鍵值列 -->
          <dl class="grid grid-cols-2 gap-x-gutter gap-y-2.5 pt-3 border-t border-outline-variant/60 text-[13px]">
            <div class="flex justify-between gap-2">
              <dt class="text-on-surface-variant">Ground truth</dt>
              <dd class="font-medium text-right" :class="selected.ground_truth === 'honest' ? 'text-emerald-700' : 'text-error'">
                {{ selected.ground_truth === 'misleading' ? '誤導' : '誠實' }}
              </dd>
            </div>
            <div v-if="selected.chart_type" class="flex justify-between gap-2">
              <dt class="text-on-surface-variant">Chart type</dt>
              <dd class="font-medium text-on-surface text-right">{{ selected.chart_type }}</dd>
            </div>
            <div v-if="selected.n_series" class="flex justify-between gap-2">
              <dt class="text-on-surface-variant">Series</dt>
              <dd class="font-medium text-on-surface text-right">{{ selected.n_series }}</dd>
            </div>
            <div v-if="selected.p_mis != null" class="flex justify-between gap-2">
              <dt class="text-on-surface-variant">Threshold</dt>
              <dd class="font-medium text-on-surface font-data-sm text-right">{{ THR.toFixed(3) }}</dd>
            </div>
            <div v-if="selected.attack" class="flex justify-between gap-2 col-span-2">
              <dt class="text-on-surface-variant shrink-0">Attack</dt>
              <dd class="font-medium text-error font-data-sm text-right">{{ selected.attack }}</dd>
            </div>
            <div v-if="selected.critic" class="flex justify-between gap-2 col-span-2">
              <dt class="text-on-surface-variant shrink-0">Critic</dt>
              <dd class="font-medium text-on-surface text-right">{{ selected.critic }}</dd>
            </div>
          </dl>
        </template>
        <div v-else class="text-on-surface-variant text-center py-16 font-body-sm">
          ← 點左側任一張圖查看 Critic 判定
        </div>
      </div>
    </section>

    <TakeawayBar accent="accent-method">
      可程式化驗證的誤導交給規則、語意層的交給學習式 Critic —— 融合後在外部基準達 Balanced Accuracy 0.8328。<span class="en"> (Rule-checkable tricks → linter, semantic ones → learned Critic; fused they reach 0.8328.)</span>
    </TakeawayBar>
  </div>
</template>
