<script setup>
import { computed, onMounted, ref } from 'vue'
import { useI18n } from '../i18n.js'
import galleryData from '../data/gallery.json'

const { t } = useI18n()

// Eagerly import every staged image; in the single-file build these become
// inlined data URIs. Map basename -> url so JSON refs resolve.
const modules = import.meta.glob('../assets/gallery/*.png', {
  eager: true,
  import: 'default',
})
const imgUrl = {}
for (const [path, url] of Object.entries(modules)) {
  imgUrl[path.split('/').pop()] = url
}

const THR = galleryData.threshold_B
const tabs = ['complex', 'htp_overflag', 'axis_demo']
const activeTab = ref('complex')
const selected = ref(null)

const items = computed(() =>
  (galleryData[activeTab.value] || []).map((it) => ({
    ...it,
    url: imgUrl[it.img],
  })),
)

function selectItem(it) {
  selected.value = it
}
function pickTab(tab) {
  activeTab.value = tab
  // auto-select first item with a score so the panel is never empty
  const first = (galleryData[tab] || []).find((x) => x.p_mis != null)
  selected.value = first ? { ...first, url: imgUrl[first.img] } : null
}

// gauge needle position (0..1 -> 0..100%)
const needlePct = computed(() =>
  selected.value?.p_mis != null
    ? Math.min(100, Math.max(0, selected.value.p_mis * 100))
    : 0,
)
const thrPct = THR * 100

// ---- live-mode probe (optional, graceful fallback) ----
const LIVE_URL = 'http://localhost:8077'
const liveOnline = ref(false)
onMounted(async () => {
  pickTab('complex')
  try {
    const ctrl = new AbortController()
    setTimeout(() => ctrl.abort(), 800)
    const r = await fetch(`${LIVE_URL}/health`, { signal: ctrl.signal })
    liveOnline.value = r.ok
  } catch {
    liveOnline.value = false
  }
})
</script>

<template>
  <section id="gallery" style="--accent: var(--c-method)">
    <div class="wrap">
      <span class="kicker">{{ t('gallery.kicker') }}</span>
      <h2>{{ t('gallery.title') }}</h2>
      <p class="lead">{{ t('gallery.lead') }}</p>

      <div class="tabs">
        <button
          v-for="tab in tabs"
          :key="tab"
          class="tab"
          :class="{ active: activeTab === tab }"
          @click="pickTab(tab)"
        >
          {{ t(`gallery.tabs.${tab}`) }}
        </button>
      </div>
      <p class="tab-desc">{{ t(`gallery.tabDesc.${activeTab}`) }}</p>

      <div class="gallery-grid">
        <!-- thumbnails -->
        <div class="thumbs">
          <div
            v-for="(it, i) in items"
            :key="i"
            class="thumb"
            :class="{ sel: selected && selected.img === it.img }"
            @click="selectItem(it)"
          >
            <img :src="it.url" :alt="it.chart_type || 'chart'" loading="lazy" />
            <span
              v-if="it.flagged != null"
              class="badge"
              :class="it.flagged ? 'flag' : 'pass'"
            >
              {{ it.flagged ? t('gallery.panel.flagged') : t('gallery.panel.passed') }}
            </span>
            <span class="gt">{{
              it.ground_truth === 'misleading'
                ? t('gallery.panel.misleading')
                : t('gallery.panel.honest')
            }}</span>
          </div>
        </div>

        <!-- inspector -->
        <div class="panel">
          <div v-if="!selected" class="panel-empty">
            {{ t('gallery.panel.clickHint') }}
          </div>
          <div v-else>
            <div class="pmis-row">
              <span style="color: var(--text-mute); font-size: 13px">{{
                t('gallery.panel.pmis')
              }}</span>
              <span
                class="pmis-val"
                :style="{
                  color:
                    selected.p_mis == null
                      ? 'var(--text)'
                      : selected.flagged
                        ? 'var(--red)'
                        : 'var(--green)',
                }"
                >{{ selected.p_mis != null ? selected.p_mis.toFixed(3) : '—' }}</span
              >
            </div>

            <div v-if="selected.p_mis != null" class="gauge">
              <div class="thr" :style="{ left: thrPct + '%' }"></div>
              <div class="needle" :style="{ left: needlePct + '%' }"></div>
            </div>

            <div
              v-if="selected.flagged != null"
              class="verdict-pill"
              :class="selected.flagged ? 'flag' : 'pass'"
            >
              {{
                selected.flagged
                  ? t('gallery.panel.flagged')
                  : t('gallery.panel.passed')
              }}
              <span v-if="selected.correct != null">
                · {{ selected.correct ? '✓ ' + t('gallery.panel.correct') : '✗ ' + t('gallery.panel.wrong') }}
              </span>
            </div>

            <dl class="kv">
              <dt>{{ t('gallery.panel.truth') }}</dt>
              <dd
                :class="
                  selected.ground_truth === 'honest' ? 'tag-ok' : 'tag-bad'
                "
              >
                {{
                  selected.ground_truth === 'misleading'
                    ? t('gallery.panel.misleading')
                    : t('gallery.panel.honest')
                }}
              </dd>

              <template v-if="selected.chart_type">
                <dt>{{ t('gallery.panel.type') }}</dt>
                <dd>{{ selected.chart_type }}</dd>
              </template>

              <template v-if="selected.n_series">
                <dt>{{ t('gallery.panel.nseries') }}</dt>
                <dd>{{ selected.n_series }}</dd>
              </template>

              <template v-if="selected.attack">
                <dt>{{ t('gallery.panel.attack') }}</dt>
                <dd class="mono tag-bad">{{ selected.attack }}</dd>
              </template>

              <template v-if="selected.p_mis != null">
                <dt>{{ t('gallery.panel.threshold') }}</dt>
                <dd class="mono">{{ THR.toFixed(3) }}</dd>
              </template>

              <template v-if="selected.critic">
                <dt>{{ t('gallery.panel.criticLabel') }}</dt>
                <dd>{{ selected.critic }}</dd>
              </template>
            </dl>
          </div>
        </div>
      </div>

      <!-- live mode -->
      <div class="live">
        <div class="status">
          <span
            class="dot"
            :style="{ background: liveOnline ? 'var(--green)' : 'var(--amber)' }"
          ></span>
          {{ liveOnline ? 'Live ✓' : 'Static gallery' }}
        </div>
        <h4>{{ t('gallery.live.title') }}</h4>
        <p>{{ t('gallery.live.off') }}</p>
        <p style="color: var(--text-mute)">{{ t('gallery.live.hint') }}</p>
      </div>
    </div>
  </section>
</template>
