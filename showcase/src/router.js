import { reactive } from 'vue'

import S1_Overview from './screens/S1_Overview.vue'
import S2_ChartsThatLie from './screens/S2_ChartsThatLie.vue'
import S3_CriticBench from './screens/S3_CriticBench.vue'
import M_RedBlue from './screens/M_RedBlue.vue'
import M_WallBreak from './screens/M_WallBreak.vue'
import M_Payoff from './screens/M_Payoff.vue'

// Registry — order = top-nav order. Condensed from 10 → 6 screens, ordered as a
// narrative arc: hook → tool → adversarial training → wall&breakthrough → payoff.
export const screens = [
  { hash: 'overview', zh: '總覽', en: 'Overview', accent: 'accent-motiv', component: S1_Overview },
  { hash: 'charts-that-lie', zh: '圖會說謊', en: 'Charts that lie', accent: 'accent-hook', component: S2_ChartsThatLie },
  { hash: 'critic-bench', zh: 'Critic 評分台', en: 'Critic bench', accent: 'accent-method', component: S3_CriticBench },
  { hash: 'red-blue', zh: '紅藍對抗', en: 'Red vs Blue', accent: 'accent-method', component: M_RedBlue },
  { hash: 'wall-break', zh: '撞牆與突破', en: 'Wall & breakthrough', accent: 'accent-wall', component: M_WallBreak },
  { hash: 'payoff', zh: 'Critic 教生成器', en: 'Critic teaches gen', accent: 'accent-phase2', component: M_Payoff },
]

function currentHashFromUrl() {
  const h = (typeof location !== 'undefined' ? location.hash : '').replace(/^#\/?/, '').split('?')[0]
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
