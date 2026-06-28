<script setup>
import { computed, onMounted, ref } from 'vue'
import SectionHeader from '../components/SectionHeader.vue'
import GaugeBar from '../components/GaugeBar.vue'
import VerdictPill from '../components/VerdictPill.vue'
import TakeawayBar from '../components/TakeawayBar.vue'
import gallery from '../data/gallery.json'
import { live, probeBackend, scoreImage } from '../lib/critic.js'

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

// live-mode probe (shared with the lab; graceful fallback)
const liveOnline = computed(() => live.online)
onMounted(() => { pickTab('complex'); probeBackend() })

// ── upload → real Critic score ─────────────────────────────────────────
const fileInput = ref(null)
const uploadUrl = ref(null)       // object URL of the previewed image
const uploadResult = ref(null)    // {p_mis, detected, top_type, top_k, mode}
const uploadBusy = ref(false)
const uploadErr = ref('')
const dragOver = ref(false)

function pickFile() { fileInput.value?.click() }

async function handleFile(file) {
  if (!file) return
  if (!/^image\//.test(file.type)) { uploadErr.value = '請選擇圖片檔 (PNG/JPG/WebP)'; return }
  if (file.size > 10 * 1024 * 1024) { uploadErr.value = '檔案過大（上限 10MB）'; return }
  uploadErr.value = ''
  if (uploadUrl.value) URL.revokeObjectURL(uploadUrl.value)
  uploadUrl.value = URL.createObjectURL(file)
  uploadResult.value = null
  if (!live.online) { uploadErr.value = 'Live 後端未連線，僅顯示預覽。'; return }
  uploadBusy.value = true
  try {
    uploadResult.value = await scoreImage(file)
  } catch (e) {
    uploadErr.value = '評分失敗：' + (e?.message || '無法連線')
  } finally {
    uploadBusy.value = false
  }
}

function onFileChange(e) { handleFile(e.target.files?.[0]) }
function onDrop(e) { dragOver.value = false; handleFile(e.dataTransfer?.files?.[0]) }

const uploadPmisColor = computed(() =>
  uploadResult.value
    ? (uploadResult.value.detected ? 'text-error' : 'text-emerald-600')
    : 'text-primary',
)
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
    <section class="grid grid-cols-12 gap-gutter">
      <div class="col-span-12 lg:col-span-7 grid grid-cols-3 md:grid-cols-4 gap-4">
        <button
          v-for="(it, i) in items" :key="i"
          @click="select(it)"
          class="relative aspect-square bg-white rounded-lg overflow-hidden group shadow-sm transition-all"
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

      <!-- inspector -->
      <div class="col-span-12 lg:col-span-5 bg-white border border-outline-variant rounded-xl p-card-padding shadow-sm flex flex-col gap-6 lg:sticky lg:top-20 h-fit">
        <div>
          <h3 class="font-headline-md text-headline-md text-primary mb-1">鑑識詳情<span class="en"> (Inspector)</span></h3>
          <p class="font-body-sm text-on-surface-variant">對選定圖表的 Critic 分析。</p>
        </div>

        <template v-if="selected">
          <div class="flex flex-col items-center py-6 border-y border-outline-variant/30">
            <div class="font-data-lg text-[48px] leading-tight tracking-tight mb-1" :class="pmisColor">
              {{ selected.p_mis != null ? selected.p_mis.toFixed(3) : '—' }}
            </div>
            <div class="font-body-sm text-on-surface-variant font-medium">誤導機率 P(mis)<span class="en"> (Misleadingness)</span></div>
          </div>

          <div v-if="selected.p_mis != null" class="space-y-7 pt-3">
            <GaugeBar :value="selected.p_mis" :threshold="THR" />
            <VerdictPill :flagged="selected.flagged" :correct="selected.correct ?? null" />
          </div>
          <div v-else class="bg-surface-container-low border-l-4 border-accent-hook p-3 font-body-sm text-on-surface-variant rounded-r">
            示範對照用途，無單張評分。<span class="en"> (Illustrative pair — no single-image score.)</span>
          </div>

          <div class="grid grid-cols-2 gap-y-4 gap-x-gutter">
            <div>
              <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">Ground truth</div>
              <div class="font-body-sm" :class="selected.ground_truth === 'honest' ? 'text-emerald-700' : 'text-error'">
                {{ selected.ground_truth === 'misleading' ? 'Misleading (誤導)' : 'Honest (誠實)' }}
              </div>
            </div>
            <div v-if="selected.chart_type">
              <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">Chart type</div>
              <div class="font-body-sm text-on-surface">{{ selected.chart_type }}</div>
            </div>
            <div v-if="selected.n_series">
              <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">Series</div>
              <div class="font-body-sm text-on-surface">{{ selected.n_series }}</div>
            </div>
            <div v-if="selected.attack">
              <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">Attack</div>
              <div class="font-body-sm text-error font-data-sm">{{ selected.attack }}</div>
            </div>
            <div v-if="selected.p_mis != null">
              <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">Threshold</div>
              <div class="font-body-sm text-on-surface font-data-sm">{{ THR.toFixed(3) }}</div>
            </div>
            <div v-if="selected.critic">
              <div class="text-on-surface-variant font-bold text-[11px] uppercase tracking-wider mb-1">Critic</div>
              <div class="font-body-sm text-on-surface">{{ selected.critic }}</div>
            </div>
          </div>
        </template>
        <div v-else class="text-on-surface-variant text-center py-16 font-body-sm">
          ← 點左側任一張圖查看 Critic 判定
        </div>
      </div>
    </section>

    <!-- live mode -->
    <section class="bg-surface-container-lowest border-2 border-dashed border-outline-variant rounded-xl p-card-padding">
      <div class="flex items-center justify-between mb-6 flex-wrap gap-3">
        <div class="flex items-center gap-3">
          <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-bold"
                :class="liveOnline ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'">
            <span class="w-1.5 h-1.5 rounded-full animate-pulse" :class="liveOnline ? 'bg-emerald-500' : 'bg-amber-500'"></span>
            {{ liveOnline ? 'Live ✓' : '靜態畫廊 (Static gallery)' }}
          </span>
          <h2 class="font-headline-md text-headline-md text-primary">上傳你自己的圖 (Live 模式)</h2>
        </div>
        <button @click="pickFile" :disabled="!liveOnline || uploadBusy"
          class="bg-primary text-white font-body-sm px-6 py-2 rounded font-bold hover:bg-on-surface-variant transition-colors inline-flex items-center gap-1.5"
          :class="{ 'opacity-50 cursor-not-allowed': !liveOnline || uploadBusy }">
          <span class="material-symbols-outlined text-base">{{ uploadBusy ? 'hourglass_empty' : 'upload' }}</span>
          {{ uploadBusy ? '評分中…' : 'Upload & Predict' }}
        </button>
      </div>

      <input ref="fileInput" type="file" accept="image/png,image/jpeg,image/webp" class="hidden" @change="onFileChange" />

      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter">
        <!-- dropzone / preview -->
        <div
          class="aspect-video rounded-lg flex flex-col items-center justify-center gap-3 overflow-hidden transition-colors"
          :class="[
            dragOver ? 'border-2 border-accent-method bg-accent-method/5' : 'border border-dashed border-outline-variant',
            liveOnline ? 'cursor-pointer bg-surface-container hover:bg-surface-variant' : 'bg-surface-container opacity-70',
          ]"
          @click="liveOnline && pickFile()"
          @dragover.prevent="dragOver = true" @dragleave="dragOver = false" @drop.prevent="onDrop"
        >
          <img v-if="uploadUrl" :src="uploadUrl" class="max-h-full max-w-full object-contain" />
          <template v-else>
            <span class="material-symbols-outlined text-outline text-4xl">add_photo_alternate</span>
            <div class="text-center">
              <p class="font-body-sm font-bold text-on-surface">{{ liveOnline ? '點擊或拖放圖片' : 'Live 後端未連線' }}</p>
              <p class="text-xs text-on-surface-variant mt-1">支援 PNG, JPG, WebP (Max 10MB)</p>
            </div>
          </template>
        </div>

        <!-- result panel -->
        <div class="aspect-video bg-surface-container-low border border-outline-variant rounded-lg flex flex-col justify-center p-6">
          <template v-if="uploadBusy">
            <div class="flex flex-col items-center gap-2 text-on-surface-variant">
              <span class="material-symbols-outlined text-4xl animate-spin">progress_activity</span>
              <p class="font-body-sm">Critic 評分中…</p>
            </div>
          </template>
          <template v-else-if="uploadResult">
            <div class="flex items-end gap-3 mb-2">
              <div class="font-data-lg text-[44px] leading-none" :class="uploadPmisColor">{{ uploadResult.p_mis.toFixed(3) }}</div>
              <div class="font-body-sm text-on-surface-variant mb-1">P(mis)</div>
            </div>
            <GaugeBar :value="uploadResult.p_mis" :threshold="uploadResult.threshold ?? THR" />
            <div class="mt-5 flex items-center gap-3 flex-wrap">
              <VerdictPill :flagged="uploadResult.detected" :correct="null" />
              <span class="font-data-sm text-[11px] text-on-surface-variant">最可能：{{ uploadResult.top_type }}</span>
              <span v-if="uploadResult.mode === 'fake'" class="text-[10px] px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 font-bold">假模型測試</span>
            </div>
            <div class="mt-3 flex flex-wrap gap-1.5">
              <span v-for="[name, p] in uploadResult.top_k.slice(0, 4)" :key="name"
                class="font-data-sm text-[10px] px-2 py-0.5 rounded border border-outline-variant text-on-surface-variant">
                {{ name }} {{ p.toFixed(2) }}
              </span>
            </div>
          </template>
          <template v-else>
            <div class="flex flex-col items-center gap-2 text-on-surface-variant text-center">
              <span class="material-symbols-outlined text-4xl">analytics</span>
              <p class="font-body-sm italic">{{ uploadErr || '上傳一張圖，看真 Critic 即時評分' }}</p>
              <p class="en text-[11px]">(Upload a chart for a real-time Critic score)</p>
            </div>
          </template>
        </div>
      </div>

      <div class="mt-4 flex items-center gap-2 text-on-surface-variant">
        <span class="material-symbols-outlined text-sm">help</span>
        <p class="text-[12px]">靜態展示永遠可用；Live 模式為選配，server 沒開會自動退回畫廊。<span class="en"> (The static showcase always works; Live mode is optional and falls back to the gallery if the server is offline.)</span></p>
      </div>
    </section>

    <TakeawayBar accent="accent-method">
      可程式化驗證的誤導交給規則、語意層的交給學習式 Critic —— 融合後在外部基準達 Balanced Accuracy 0.8328。<span class="en"> (Rule-checkable tricks → linter, semantic ones → learned Critic; fused they reach 0.8328.)</span>
    </TakeawayBar>
  </div>
</template>
