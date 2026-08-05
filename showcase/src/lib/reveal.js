// A lightweight scroll-into-view reveal: elements fade in + rise slightly the
// first time they enter the viewport. Implemented as a global Vue directive so
// any element can opt in with `v-reveal` without per-component JS.
//
// Honors prefers-reduced-motion: when the user prefers reduced motion we never
// hide anything — elements are shown immediately with no transform/opacity work.

const prefersReducedMotion =
  typeof window !== 'undefined' &&
  window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

// One shared observer for the whole page — cheaper than one-per-element.
let observer = null
const pending = new WeakMap() // el -> { delay }

function ensureObserver() {
  if (observer || typeof IntersectionObserver === 'undefined') return
  observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        const el = entry.target
        const meta = pending.get(el)
        const delay = meta ? meta.delay : 0
        if (delay) el.style.transitionDelay = `${delay}ms`
        el.classList.add('reveal-in')
        observer.unobserve(el)
        pending.delete(el)
      }
    },
    { threshold: 0.12, rootMargin: '0px 0px -8% 0px' },
  )
}

export const reveal = {
  mounted(el, binding) {
    if (prefersReducedMotion || typeof IntersectionObserver === 'undefined') {
      // Reduced motion / no IO support: just show it, no animation classes.
      return
    }
    el.classList.add('reveal')
    // optional stagger: v-reveal="120" or v-reveal="{ delay: 120 }"
    let delay = 0
    if (typeof binding.value === 'number') delay = binding.value
    else if (binding.value && typeof binding.value.delay === 'number') delay = binding.value.delay
    pending.set(el, { delay })
    ensureObserver()
    if (observer) observer.observe(el)
    else el.classList.add('reveal-in') // fallback: show
  },
  unmounted(el) {
    if (observer) observer.unobserve(el)
    pending.delete(el)
  },
}
