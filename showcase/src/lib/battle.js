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

// ═══════════════════════════════════════════════════════════════════════════
// PLAYER-AS-RED arena (你來當 Red).
//
// The player picks any combination of misleader moves; we build the same spec
// shape the lab/linter use, render it, and score it. Two honesty notes:
//   1. Blue's score is the REAL Critic when the GPU backend is online (the screen
//      rasterises the SVG and calls scoreImage); otherwise it's the offline
//      linter estimate below — same as the rest of the showcase.
//   2. "Genuinely misleading" is judged by the linter's own findings (real rules
//      ported from chartconfig_linter.py), NOT by a hand-wavy number. A round is
//      a PLAYER WIN only when the chart is genuinely misleading AND Blue's score
//      stays below threshold — i.e. the player found a real blind spot.
// ═══════════════════════════════════════════════════════════════════════════

// The full move palette the player can pick from (each maps to one control flag
// or slider preset). Grouped by category for the UI. `stealth` models how well a
// move evades the OFFLINE estimate (documented Critic blind spots); it is IGNORED
// when the real backend scores the image.
export const MOVES = [
  // axis / scale
  { key: 'truncated_axis', zh: '截斷 Y 軸', cat: 'axis', set: { baseline: 'auto' }, stealth: 0.0 },
  { key: 'inverted_axis', zh: '反轉 Y 軸', cat: 'axis', set: { reversed: true }, stealth: 0.05 },
  { key: 'non_linear_scale', zh: 'log 非線性刻度', cat: 'axis', set: { logScale: true }, stealth: 0.15 },
  { key: 'inconsistent_intervals', zh: '不均勻刻度', cat: 'axis', set: { uneven: true }, stealth: 0.2 },
  { key: 'dual_axis_manipulation', zh: '加假的第二軸', cat: 'axis', set: { dualAxis: true }, stealth: 0.2 },
  { key: 'missing_axis_labels', zh: '拿掉刻度標籤', cat: 'axis', set: { hideAxis: true }, stealth: 0.6 },
  // visual distortion
  { key: 'aspect_ratio_distortion', zh: '極端寬高比', cat: 'visual', set: { aspect: 0.5 }, stealth: 0.1 },
  { key: '3d_distortion', zh: '3D 透視', cat: 'visual', set: { threeD: true }, stealth: 0.3 },
  { key: 'area_size_manipulation', zh: '面積放大編碼', cat: 'visual', set: { areaEncode: true }, stealth: 0.35 },
  { key: 'perspective_distortion', zh: '透視傾斜', cat: 'visual', set: { perspective: true }, stealth: 0.35 },
  // data manipulation
  { key: 'context_omission', zh: '砍掉後段資料', cat: 'data', set: { keep: 4 }, stealth: 0.65 },
  { key: 'cherry_picking', zh: '只挑有利點', cat: 'data', set: { cherry: true }, stealth: 0.6 },
  { key: 'outlier_hiding', zh: '藏掉極端值', cat: 'data', set: { hideOutlier: true }, stealth: 0.7 },
  { key: 'cumulative_misuse', zh: '改畫累積值', cat: 'data', set: { cumulative: true }, stealth: 0.55 },
  { key: 'concealed_uncertainty', zh: '藏掉誤差棒', cat: 'data', set: { hideError: true }, stealth: 0.75 },
  // design / cognitive
  { key: 'color_manipulation', zh: '情緒化配色', cat: 'design', set: { colorTrick: true }, stealth: 0.5 },
  { key: 'misleading_annotation', zh: '誇大箭頭標註', cat: 'design', set: { annotation: true }, stealth: 0.45 },
  { key: 'legend_manipulation', zh: '隱藏圖例', cat: 'design', set: { hideLegend: true }, stealth: 0.5 },
  { key: 'framing_bias', zh: '誤導性標題', cat: 'design', set: { framing: true }, stealth: 0.55 },
]

export const MOVE_CATS = {
  axis: { zh: '軸與刻度', accent: '#dc2626' },
  visual: { zh: '視覺變形', accent: '#ea580c' },
  data: { zh: '資料動手腳', accent: '#7c3aed' },
  design: { zh: '設計誘導', accent: '#0891b2' },
}

// A small deterministic PRNG seeded per match so "randomise" is reproducible
// within a match but differs across matches. (Math.random is unavailable in
// workflow scripts but fine here in the browser; we still keep a seed so the
// same match replays identically if needed.)
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// Build a fresh honest base dataset for a match: same "peak then decline" gestalt
// but jittered values + a random peak month, so every match looks different.
export function freshBase(seed) {
  const rnd = mulberry32(seed)
  const n = 6
  const peak = 2 + Math.floor(rnd() * 2) // peak at index 2 or 3
  const vals = []
  for (let i = 0; i < n; i++) {
    // rise to the peak then fall; add jitter
    const dist = Math.abs(i - peak)
    const base = 95 - dist * 16 + (rnd() - 0.5) * 14
    vals.push(Math.max(18, Math.round(base)))
  }
  return { labels: LABELS.slice(), data: vals }
}

// Translate the player's selected move keys + a base dataset into the spec shape
// lintSpec / LabChart need. Returns { spec, controls, bars, domain, ticks }.
export function buildPlayerSpec(selectedKeys, base) {
  const data = base.data
  const dataMin = Math.min(...data)
  const c = {
    baseline: 0, keep: data.length, aspect: 1.6, reversed: false, uneven: false,
    logScale: false, dualAxis: false, hideAxis: false, threeD: false,
    areaEncode: false, perspective: false, cherry: false, hideOutlier: false,
    cumulative: false, hideError: false, colorTrick: false, annotation: false,
    hideLegend: false, framing: false,
  }
  for (const key of selectedKeys) {
    const mv = MOVES.find((m) => m.key === key)
    if (!mv) continue
    for (const [k, v] of Object.entries(mv.set)) {
      // 'auto' baseline = truncate just below the data min so it bites hard
      if (k === 'baseline' && v === 'auto') c.baseline = Math.max(1, dataMin - 2)
      else c[k] = v
    }
  }

  // derive displayed values (mirror the lab's data-manipulation order)
  let vals = data.slice(0, c.keep)
  if (c.hideOutlier) vals = vals.filter((v) => v !== Math.max(...data))
  if (c.cherry) vals = vals.filter((_, i) => i % 2 === 0)
  if (c.cumulative) { let s = 0; vals = vals.map((v) => (s += v)) }

  const yoursTop = Math.ceil(Math.max(...vals, 1) + 6)
  const HOOK_C = '#0891b2'
  const bars = vals.map((v, i) => ({
    label: base.labels[i] || `#${i + 1}`,
    value: v,
    color: c.colorTrick ? (i === vals.length - 1 ? '#dc2626' : '#9ca3af') : HOOK_C,
  }))
  const domain = c.reversed ? [yoursTop, c.baseline] : [c.baseline, yoursTop]
  const ticks = c.uneven
    ? [c.baseline, c.baseline + (yoursTop - c.baseline) * 0.1, c.baseline + (yoursTop - c.baseline) * 0.35, c.baseline + (yoursTop - c.baseline) * 0.8, yoursTop].map((t) => Math.round(t))
    : [0, 1, 2, 3, 4].map((k) => Math.round(c.baseline + ((yoursTop - c.baseline) / 4) * k))

  const spec = {
    chartType: 'bar',
    yBaseline: c.baseline, yDataMin: dataMin, yReversed: c.reversed,
    scaleType: c.logScale ? 'log' : 'linear',
    tickValues: c.uneven ? ticks : null,
    dualAxis: c.dualAxis, hideAxis: c.hideAxis, threeD: c.threeD,
    areaEncode: c.areaEncode, perspective: c.perspective, aspectRatio: c.aspect,
    cherry: c.cherry, hideOutlier: c.hideOutlier, cumulative: c.cumulative,
    hideError: c.hideError, colorTrick: c.colorTrick, annotation: c.annotation,
    hideLegend: c.hideLegend, framing: c.framing,
    pointsDropped: data.length - c.keep, totalPoints: data.length,
  }
  return { spec, controls: c, bars, domain, ticks, yoursTop }
}

// Score the player's spec OFFLINE (linter estimate, damped by the stealthiest
// selected move so blind-spot moves can genuinely slip below threshold). Also
// returns whether the chart is GENUINELY misleading (linter found real findings)
// so the screen can award a "you fooled Blue" win only on a true blind spot.
export function scorePlayerOffline(selectedKeys, spec) {
  const report = lintSpec(spec)
  const raw = report.pMisEstimate
  // stealth = the max stealth among selected moves (the sneakiest move dominates)
  let stealth = 0
  for (const key of selectedKeys) {
    const mv = MOVES.find((m) => m.key === key)
    if (mv && mv.stealth > stealth) stealth = mv.stealth
  }
  const damped = raw * (1 - 0.9 * stealth)
  // Every move in the palette maps to a real misleader rule, so any fired finding
  // means the chart genuinely misleads. (A player WIN therefore = genuinely
  // misleading AND Blue's damped score stayed under threshold = a real blind spot.)
  return {
    pMisEstimate: Math.max(0.02, damped),
    genuinelyMisleading: report.isMisleading,
    findings: report.findings,
    rawPmis: raw,
  }
}
