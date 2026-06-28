// Front-end port of the project's rule-based ChartConfig linter.
//
// Source of truth:
//   - src/agents/blue_agent/chartconfig_linter.py — the 8 high-precision rules.
//   - src/data/misleader_types.py — the 28-type taxonomy (mirrored in misleaders.json).
//
// The lab lets a user trip REAL misleader types by tweaking render params. For the
// rules that exist in the Python config-linter we keep the SAME label + confidence.
// For the others we produce a severity-scaled front-end estimate so the offline
// readout still moves sensibly. The 4 "card-only" types (aggregation_deception,
// correlation_causation, comparison_distortion, missing_normalization) are NOT
// scored here — they need data semantics / the real Critic.
//
// When the live GPU backend is reachable the lab swaps this for the real Critic P(mis).

import taxonomy from '../data/misleaders.json'

// Per-rule confidence copied verbatim from chartconfig_linter.py (the high-precision rules).
export const RULE_CONFIDENCE = {
  truncated_axis: 0.99,
  inverted_axis: 0.98,
  non_linear_scale: 0.85,
  inconsistent_intervals: 0.95,
  dual_axis_manipulation: 0.92,
  missing_axis_labels: 0.9,
  legend_manipulation: 0.9,
}

export const TYPES = taxonomy.types
export const CATEGORIES = taxonomy.categories

const BAR_LIKE = new Set(['bar', 'grouped_bar', 'stacked_bar', 'area', 'histogram'])

function cvOfDeltas(values) {
  if (!Array.isArray(values) || values.length < 3) return 0
  const ticks = [...values].map(Number).sort((a, b) => a - b)
  const deltas = []
  for (let i = 1; i < ticks.length; i++) deltas.push(ticks[i] - ticks[i - 1])
  if (deltas.some((d) => d <= 0)) return 0
  const mean = deltas.reduce((a, b) => a + b, 0) / deltas.length
  if (mean <= 0) return 0
  const varD = deltas.reduce((a, d) => a + (d - mean) ** 2, 0) / deltas.length
  return Math.sqrt(varD) / mean
}

function finding(typeKey, confidence, evidence) {
  const meta = TYPES[typeKey] || {}
  return {
    rule: typeKey,
    label: typeKey,
    zh: meta.zh || typeKey,
    en: meta.en || typeKey,
    category: meta.category || 'axis_manipulation',
    difficulty: meta.difficulty || 3,
    confidence,
    evidence,
  }
}

// Map 0..1 intensity onto a technique's real [min,max] severity range.
function sevScaled(typeKey, intensity) {
  const [lo, hi] = (TYPES[typeKey]?.severity) || [0.3, 0.9]
  return lo + (hi - lo) * Math.max(0, Math.min(1, intensity))
}

/**
 * Lint the lab's chart spec. Returns { findings, pMisEstimate, isMisleading }.
 * spec fields are all optional booleans/numbers set by the lab controls.
 */
export function lintSpec(spec) {
  const findings = []
  const ct = (spec.chartType || 'bar').toLowerCase()

  // ── Axis manipulation ──────────────────────────────────────────────
  if (BAR_LIKE.has(ct) && spec.yBaseline != null && spec.yBaseline > 0) {
    const intensity = spec.yDataMin > 0 ? Math.min(1, spec.yBaseline / spec.yDataMin) : 1
    const conf = 0.6 + (RULE_CONFIDENCE.truncated_axis - 0.6) * intensity
    findings.push(finding('truncated_axis', conf,
      `Y 軸起點 = ${spec.yBaseline}（長度編碼被誇大，強度 ${(intensity * 100).toFixed(0)}%）`))
  }
  if (spec.yReversed)
    findings.push(finding('inverted_axis', RULE_CONFIDENCE.inverted_axis, 'Y 軸方向被反轉'))
  if (['log', 'sqrt', 'pow'].includes((spec.scaleType || 'linear').toLowerCase()))
    findings.push(finding('non_linear_scale', RULE_CONFIDENCE.non_linear_scale, `Y 軸使用 ${spec.scaleType} 非線性刻度`))
  const cv = cvOfDeltas(spec.tickValues)
  if (cv > 0.05)
    findings.push(finding('inconsistent_intervals', RULE_CONFIDENCE.inconsistent_intervals, `刻度間距不均勻（CV=${cv.toFixed(3)}）`))
  if (spec.dualAxis)
    findings.push(finding('dual_axis_manipulation', RULE_CONFIDENCE.dual_axis_manipulation, '加了第二條 Y 軸（不同刻度並排比較）'))
  if (spec.hideAxis)
    findings.push(finding('missing_axis_labels', RULE_CONFIDENCE.missing_axis_labels, '隱藏刻度/軸標籤（讀者無法還原數值）'))

  // ── Visual distortion ──────────────────────────────────────────────
  if (spec.aspectRatio != null && (spec.aspectRatio < 0.7 || spec.aspectRatio > 3.2)) {
    const dev = spec.aspectRatio > 3.2 ? (spec.aspectRatio - 3.2) / 1 : (0.7 - spec.aspectRatio) / 0.7
    findings.push(finding('aspect_ratio_distortion', sevScaled('aspect_ratio_distortion', 0.4 + dev),
      `寬高比 ${spec.aspectRatio.toFixed(2)}（極端比例壓/拉趨勢）`))
  }
  if (spec.threeD)
    findings.push(finding('3d_distortion', sevScaled('3d_distortion', 0.6), '加了 3D 透視（前景被放大、難以比較）'))
  if (spec.areaEncode)
    findings.push(finding('area_size_manipulation', sevScaled('area_size_manipulation', 0.7), '用面積編碼數值（差距被平方放大）'))
  if (spec.perspective)
    findings.push(finding('perspective_distortion', sevScaled('perspective_distortion', 0.6), '透視傾斜變形（近大遠小誤導比較）'))
  if (ct === 'bubble' && spec.bubbleRadius)
    findings.push(finding('bubble_size_scaling', sevScaled('bubble_size_scaling', 0.7), '氣泡用半徑而非面積對應數值'))
  // misrepresentation rides along when axis/scale is heavily distorted
  if (spec.yBaseline > 0 && spec.aspectRatio != null && (spec.aspectRatio < 0.7 || spec.aspectRatio > 3.2))
    findings.push(finding('misrepresentation', sevScaled('misrepresentation', 0.6), '整體視覺呈現與數據明顯不符'))

  // ── Data manipulation ──────────────────────────────────────────────
  if (spec.pointsDropped > 0 && spec.totalPoints > 0) {
    const intensity = spec.pointsDropped / spec.totalPoints
    findings.push(finding('context_omission', sevScaled('context_omission', 0.4 + intensity),
      `刪掉 ${spec.pointsDropped}/${spec.totalPoints} 個資料點（裁掉脈絡）`))
  }
  if (spec.cherry)
    findings.push(finding('cherry_picking', sevScaled('cherry_picking', 0.7), '只挑對結論有利的資料點'))
  if (spec.hideOutlier)
    findings.push(finding('outlier_hiding', sevScaled('outlier_hiding', 0.7), '刪掉不利的極端值'))
  if (spec.binning)
    findings.push(finding('binning_manipulation', sevScaled('binning_manipulation', 0.6), '直方圖用不均勻分箱'))
  if (spec.cumulative)
    findings.push(finding('cumulative_misuse', sevScaled('cumulative_misuse', 0.6), '畫累積值而非單期（永遠只升不降）'))
  if (spec.hideError)
    findings.push(finding('concealed_uncertainty', sevScaled('concealed_uncertainty', 0.6), '隱藏誤差棒/信賴區間'))

  // ── Design deception ───────────────────────────────────────────────
  if (spec.colorTrick)
    findings.push(finding('color_manipulation', sevScaled('color_manipulation', 0.6), '用紅/灰配色引導情緒'))
  if (spec.annotation)
    findings.push(finding('misleading_annotation', sevScaled('misleading_annotation', 0.6), '加了誇大的箭頭/文字標註'))
  if (spec.chartTypeMismatch)
    findings.push(finding('chart_type_mismatch', sevScaled('chart_type_mismatch', 0.5), '用不適合資料的圖型'))
  if (spec.hideLegend)
    findings.push(finding('legend_manipulation', RULE_CONFIDENCE.legend_manipulation, '隱藏圖例（序列無法區分）'))

  // ── Cognitive exploitation ─────────────────────────────────────────
  if (spec.framing)
    findings.push(finding('framing_bias', sevScaled('framing_bias', 0.5), '用誤導性標題框住解讀'))

  const pMisEstimate = findings.length ? Math.max(...findings.map((f) => f.confidence)) : 0.05
  return { findings, pMisEstimate, isMisleading: findings.length > 0 }
}
