import { reactive } from 'vue'

// The Stitch screens carry bilingual content inline: Traditional Chinese as the
// primary text + English secondary inside <span class="en">…</span>. The toggle
// switches between "中" (English secondary hidden) and "EN" (both shown).
const saved =
  (typeof localStorage !== 'undefined' && localStorage.getItem('adviz-lang')) || 'zh'

export const state = reactive({ lang: saved === 'en' ? 'en' : 'zh' })

export function applyLangClass() {
  if (typeof document === 'undefined') return
  const b = document.body
  b.classList.toggle('lang-zh', state.lang === 'zh')
  b.classList.toggle('lang-en', state.lang === 'en')
}

export function toggleLang() {
  state.lang = state.lang === 'zh' ? 'en' : 'zh'
  if (typeof localStorage !== 'undefined') localStorage.setItem('adviz-lang', state.lang)
  applyLangClass()
}
