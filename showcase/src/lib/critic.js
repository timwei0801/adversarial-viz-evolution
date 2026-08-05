// Shared live-Critic client + backend probe.
//
// One page, auto-detects the GPU backend (per the agreed delivery strategy):
//  - reachable  → real Critic P(mis) via POST /predict-image
//  - unreachable → callers fall back to the offline rule-based estimate
//
// Backend = scripts/critic_api.py running on the GPU server, exposed over HTTPS
// via a Cloudflare tunnel (see docs/handoff/2026-08-05-critic-api-public-deploy-prompt.md).
// Candidate URLs are probed IN ORDER at page load; the first one whose /health
// responds wins. If none respond, callers fall back to the offline estimate:
//   1. ?api=http://...   in the page URL  (also remembered in localStorage)
//   2. localStorage 'adviz-critic-api'    (set by a previous ?api=)
//   3. built-in public backend            (tunnel URL — may rotate; see handoff doc)
//   4. http://localhost:8077              (local dev / same machine)

import { reactive } from 'vue'

// Quick-tunnel URL — rotates when cloudflared restarts on the server. Update
// here (and redeploy Pages) whenever the server reports a new one.
const DEFAULT_PUBLIC_API = 'https://historical-yeah-hawaii-featured.trycloudflare.com'

function candidateUrls() {
  const out = []
  if (typeof window !== 'undefined') {
    try {
      // ?api= may sit before or after the #/route hash — check both.
      const fromSearch = new URLSearchParams(window.location.search).get('api')
      const hashQ = (window.location.hash.split('?')[1]) || ''
      const fromHash = new URLSearchParams(hashQ).get('api')
      const q = fromSearch || fromHash
      if (q) {
        const url = (/^https?:\/\//.test(q) ? q : `http://${q}`).replace(/\/$/, '')
        localStorage.setItem('adviz-critic-api', url)
        out.push(url)
      }
      const saved = localStorage.getItem('adviz-critic-api')
      if (saved) out.push(saved.replace(/\/$/, ''))
    } catch {
      /* ignore */
    }
  }
  out.push(DEFAULT_PUBLIC_API, 'http://localhost:8077')
  return [...new Set(out)]
}

// Resolved by probeBackend(); until then, point at the first candidate.
let apiUrl = candidateUrls()[0]

export function getApiUrl() {
  return apiUrl
}

// Single shared reactive state so every screen agrees on online/offline.
export const live = reactive({
  online: false,
  probed: false,
})

let probePromise = null

async function healthOk(url, timeoutMs) {
  try {
    const ctrl = new AbortController()
    const t = setTimeout(() => ctrl.abort(), timeoutMs)
    const r = await fetch(`${url}/health`, { signal: ctrl.signal })
    clearTimeout(t)
    return r.ok
  } catch {
    return false
  }
}

export function probeBackend(timeoutMs = 1500) {
  // memoise: probe once per page load, reuse across screens.
  // Candidates are tried in priority order; first reachable one wins.
  if (probePromise) return probePromise
  probePromise = (async () => {
    for (const url of candidateUrls()) {
      if (await healthOk(url, timeoutMs)) {
        apiUrl = url
        live.online = true
        break
      }
    }
    live.probed = true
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
  const r = await fetch(`${apiUrl}/predict-image`, { method: 'POST', body: form })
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
