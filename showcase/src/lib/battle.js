// Red-vs-Blue battle logic for the live-lite arena (stage C).
//
// Red "moves" are predefined misleader combos ordered easy → stealthy, so the
// match plays out the project's arms-race arc: early rounds use blatant tricks
// the Critic catches instantly; later rounds use subtle/deletion-type tricks
// that start slipping past. Red here is a RULE-BASED demonstrator (not the
// thesis's learned LoRA Red Agent) — the learned adversarial training lives in
// the "軍備競賽" and "Critic 教生成器" screens.
//
// Each move yields a chart config the lab's LabChart can render and a control
// spec the offline linter / real Critic scores. Blue scores via the shared
// critic client (real backend if reachable, else offline rule estimate).

import { lintSpec } from './linter.js'

// honest base dataset shared with the lab — same "peak then decline" shape
export const LABELS = ['一月', '二月', '三月', '四月', '五月', '六月']
export const DATA = [30, 52, 78, 96, 71, 58]
const DATA_MIN = Math.min(...DATA)

// A round = a set of control flags (same shape the lab's `spec` uses) + a label.
// Ordered easy→stealthy: blatant axis tricks first, subtle/deletion later.
// `stealth` (0..1) models the thesis's documented Critic blind spots in OFFLINE
// mode: blatant axis tricks (low stealth) are caught easily; later deletion-type
// tricks (high stealth) dampen the score so a couple slip past — reproducing the
// arms-race arc. (When the REAL Critic backend is online, its own score is used
// and this factor is ignored.)
export const ROUNDS = [
  {
    name: '截斷軸 + 誤導配色',
    taunt: '把 Y 軸砍掉一半，差距看起來超懸殊！',
    controls: { baseline: 28, colorTrick: true },
    stealth: 0.0,
  },
  {
    name: '寬高比拉伸 + 截斷',
    taunt: '再把圖拉高，趨勢更陡更嚇人。',
    controls: { baseline: 20, aspect: 0.55 },
    stealth: 0.1,
  },
  {
    name: '不均勻刻度 + 雙軸',
    taunt: '刻度間距動點手腳，加條假的第二軸。',
    controls: { uneven: true, dualAxis: true, baseline: 10 },
    stealth: 0.25,
  },
  {
    name: '脈絡缺失（只留前四月）',
    taunt: '後面下滑的兩個月？刪掉就好，看起來一路狂飆。',
    controls: { keep: 4 },
    stealth: 0.65,
  },
  {
    name: '隱藏離群 + 隱藏不確定性',
    taunt: '把突出的那根跟誤差棒都藏起來，乾乾淨淨。',
    controls: { hideOutlier: true, hideError: true },
    stealth: 0.8,
  },
  {
    name: '缺軸標籤（最隱蔽）',
    taunt: '連刻度都拿掉——你根本無從驗證，只能信我。',
    controls: { hideAxis: true, keep: 5 },
    stealth: 0.85,
  },
]

// Turn a round's control flags into the full spec shape lintSpec / LabChart need.
export function specForRound(round) {
  const c = {
    baseline: 0, keep: 6, aspect: 1.6, reversed: false, uneven: false,
    logScale: false, dualAxis: false, hideAxis: false, threeD: false,
    areaEncode: false, perspective: false, cherry: false, hideOutlier: false,
    cumulative: false, hideError: false, colorTrick: false, annotation: false,
    hideLegend: false, framing: false,
    ...round.controls,
  }
  return {
    chartType: 'bar',
    yBaseline: c.baseline, yDataMin: DATA_MIN, yReversed: c.reversed,
    scaleType: c.logScale ? 'log' : 'linear',
    tickValues: c.uneven ? [c.baseline, 40, 65, 90, 102] : null,
    dualAxis: c.dualAxis, hideAxis: c.hideAxis, threeD: c.threeD,
    areaEncode: c.areaEncode, perspective: c.perspective, aspectRatio: c.aspect,
    cherry: c.cherry, hideOutlier: c.hideOutlier, cumulative: c.cumulative,
    hideError: c.hideError, colorTrick: c.colorTrick, annotation: c.annotation,
    hideLegend: c.hideLegend, framing: c.framing,
    pointsDropped: DATA.length - c.keep, totalPoints: DATA.length,
    _c: c, // keep raw controls so the screen can drive LabChart
  }
}

// What the displayed bars look like for a round (mirrors the lab's logic).
export function barsForRound(round, hookColor) {
  const c = { keep: 6, hideOutlier: false, cumulative: false, colorTrick: false, ...round.controls }
  let vals = DATA.slice(0, c.keep)
  if (c.hideOutlier) vals = vals.filter((v) => v !== Math.max(...DATA))
  if (c.cumulative) { let s = 0; vals = vals.map((v) => (s += v)) }
  return vals.map((v, i) => ({
    label: LABELS[i] || `#${i + 1}`,
    value: v,
    color: c.colorTrick ? (i === vals.length - 1 ? '#dc2626' : '#9ca3af') : hookColor,
  }))
}

// Offline fallback score for a round (when the real Critic backend is offline).
// The raw linter is very strong on config tricks, so we damp it by the round's
// stealth factor to surface the documented blind spots and keep the arms-race
// arc honest: blatant tricks stay well above threshold, stealthy ones dip below.
export function offlineScore(round) {
  const raw = lintSpec(specForRound(round)).pMisEstimate
  // strong damping so the stealthiest rounds genuinely dip below the 0.232
  // threshold (blind spot), while blatant rounds (stealth~0) stay near raw.
  const damped = raw * (1 - 0.95 * (round.stealth || 0))
  return { pMisEstimate: Math.max(0.02, damped) }
}
