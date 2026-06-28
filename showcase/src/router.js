import { reactive } from 'vue'

import S1_Overview from './screens/S1_Overview.vue'
import S2_ChartsThatLie from './screens/S2_ChartsThatLie.vue'
import S3_CriticBench from './screens/S3_CriticBench.vue'
import S4_ArmsRace from './screens/S4_ArmsRace.vue'
import S5_GlassCeiling from './screens/S5_GlassCeiling.vue'
import S6_CommunityBug from './screens/S6_CommunityBug.vue'
import S7_Breakthroughs from './screens/S7_Breakthroughs.vue'
import S8_Phase2 from './screens/S8_Phase2.vue'
import S9_Conclusion from './screens/S9_Conclusion.vue'
import S10_Battle from './screens/S10_Battle.vue'

// Registry — order = top-nav order (matches the Stitch design).
export const screens = [
  { hash: 'overview', zh: '總覽', en: 'Overview', accent: 'accent-motiv', component: S1_Overview },
  { hash: 'charts-that-lie', zh: '圖會說謊', en: 'Charts that lie', accent: 'accent-hook', component: S2_ChartsThatLie },
  { hash: 'critic-bench', zh: 'Critic 評分台', en: 'Critic bench', accent: 'accent-method', component: S3_CriticBench },
  { hash: 'arms-race', zh: '紅藍軍備競賽', en: 'Arms race', accent: 'accent-method', component: S4_ArmsRace },
  { hash: 'battle', zh: 'AI 對戰擂台', en: 'Red vs Blue arena', accent: 'accent-wall', component: S10_Battle },
  { hash: 'glass-ceiling', zh: '玻璃天花板', en: 'Glass ceiling', accent: 'accent-wall', component: S5_GlassCeiling },
  { hash: 'community-bug', zh: '社群 Bug', en: 'Community bug', accent: 'accent-bug', component: S6_CommunityBug },
  { hash: 'breakthroughs', zh: '突破鏈', en: 'Breakthroughs', accent: 'accent-break', component: S7_Breakthroughs },
  { hash: 'phase2', zh: 'Critic 教生成器', en: 'Critic teaches gen', accent: 'accent-phase2', component: S8_Phase2 },
  { hash: 'conclusion', zh: '結語', en: 'Conclusion', accent: 'accent-conclusion', component: S9_Conclusion },
]

function currentHashFromUrl() {
  const h = (typeof location !== 'undefined' ? location.hash : '').replace(/^#\/?/, '')
  return screens.some((s) => s.hash === h) ? h : screens[0].hash
}

export const route = reactive({ hash: currentHashFromUrl() })

export function activeScreen() {
  return screens.find((s) => s.hash === route.hash) || screens[0]
}

export function go(hash) {
  if (typeof location !== 'undefined') location.hash = `/${hash}`
  route.hash = hash
  if (typeof window !== 'undefined') window.scrollTo({ top: 0, behavior: 'smooth' })
}

if (typeof window !== 'undefined') {
  window.addEventListener('hashchange', () => {
    route.hash = currentHashFromUrl()
  })
}
