// Shared live-Critic client + backend probe.
//
// One page, auto-detects the GPU backend (per the agreed delivery strategy):
//  - reachable  → real Critic P(mis) via POST /predict-image
//  - unreachable → callers fall back to the offline rule-based estimate
//
// Backend = scripts/critic_api.py running on the GPU server. The Mac browser and
// the server are on the same network, so we point the page straight at the
// server's IP. The URL is resolved (highest priority first) from:
//   1. ?api=http://<server-ip>:8077   in the page URL  (also remembered)
//   2. localStorage 'adviz-critic-api'                 (set by a previous ?api=)
//   3. default http://localhost:8077                   (local dev / same machine)
// So at oral-defense time you open the page with ?api=<server-ip>:8077 once;
// sharing the plain link (no ?api=) finds no backend and falls back offline.

import { reactive } from 'vue'

function resolveApiUrl() {
  if (typeof window === 'undefined') return 'http://localhost:8077'
  try {
    // ?api= may sit before or after the #/route hash — check both.
    const fromSearch = new URLSearchParams(window.location.search).get('api')
    const hashQ = (window.location.hash.split('?')[1]) || ''
    const fromHash = new URLSearchParams(hashQ).get('api')
    const q = fromSearch || fromHash
    if (q) {
      const url = /^https?:\/\//.test(q) ? q : `http://${q}`
      localStorage.setItem('adviz-critic-api', url)
      return url.replace(/\/$/, '')
    }
    const saved = localStorage.getItem('adviz-critic-api')
    if (saved) return saved.replace(/\/$/, '')
  } catch {
    /* ignore */
  }
  return 'http://localhost:8077'
}

export const LIVE_URL = resolveApiUrl()

// Single shared reactive state so every screen agrees on online/offline.
export const live = reactive({
  online: false,
  probed: false,
})

let probePromise = null

export function probeBackend(timeoutMs = 700) {
  // memoise: probe once per page load, reuse across screens
  if (probePromise) return probePromise
  probePromise = (async () => {
    try {
      const ctrl = new AbortController()
      const t = setTimeout(() => ctrl.abort(), timeoutMs)
      const r = await fetch(`${LIVE_URL}/health`, { signal: ctrl.signal })
      clearTimeout(t)
      live.online = r.ok
    } catch {
      live.online = false
    } finally {
      live.probed = true
    }
    return live.online
  })()
  return probePromise
}

/**
 * Send a PNG blob/File to the real Critic, get back the structured verdict.
 * Throws on network/HTTP error so callers can fall back to the offline estimate.
 * @param {Blob|File} pngBlob
 * @returns {Promise<{p_mis:number, detected:boolean, top_type:string, per_type:object, top_k:Array}>}
 */
export async function scoreImage(pngBlob) {
  const form = new FormData()
  form.append('file', pngBlob, 'chart.png')
  const r = await fetch(`${LIVE_URL}/predict-image`, { method: 'POST', body: form })
  if (!r.ok) throw new Error(`Critic returned ${r.status}`)
  return r.json()
}

/**
 * Rasterise an inline SVG element to a PNG Blob so the lab's live SVG charts
 * can be sent to the Critic. Returns null if the browser can't do it.
 * @param {SVGElement} svgEl
 * @param {number} scale
 */
export function svgToPngBlob(svgEl, scale = 2) {
  return new Promise((resolve) => {
    try {
      const xml = new XMLSerializer().serializeToString(svgEl)
      const svg64 = 'data:image/svg+xml;base64,' + btoa(unescape(encodeURIComponent(xml)))
      const img = new Image()
      img.onload = () => {
        const vb = svgEl.viewBox?.baseVal
        const w = (vb?.width || svgEl.clientWidth || 640) * scale
        const h = (vb?.height || svgEl.clientHeight || 360) * scale
        const canvas = document.createElement('canvas')
        canvas.width = w
        canvas.height = h
        const ctx = canvas.getContext('2d')
        ctx.fillStyle = '#ffffff'
        ctx.fillRect(0, 0, w, h)
        ctx.drawImage(img, 0, 0, w, h)
        canvas.toBlob((b) => resolve(b), 'image/png')
      }
      img.onerror = () => resolve(null)
      img.src = svg64
    } catch {
      resolve(null)
    }
  })
}
