# Screen Porting Contract (read this fully before writing your screen)

You are porting ONE Stitch static-HTML mockup into ONE Vue 3 `<script setup>` screen
component for the ADVIZ thesis showcase, wiring in real data + real interactions.

## Hard rules
- **Write EXACTLY ONE file**: the screen component you were assigned (e.g. `src/screens/S5_GlassCeiling.vue`).
  It already exists as a stub — **Read it first, then overwrite it with Write.**
- **Do NOT edit any other file.** Not the router, not config, not shared components, not other screens.
- **Do NOT run `npm`, `vite`, build, or dev commands.** Someone else integrates + builds.
- Reproduce the assigned Stitch screen's **layout, sections, copy, and wording faithfully**
  (it's your source of truth for content + structure), but use the shared components below
  and wire in the real data instead of placeholders.
- Match the two reference screens for style/conventions:
  `src/screens/S1_Overview.vue` and `src/screens/S3_CriticBench.vue` — **read both before starting.**

## Design system (Tailwind, already configured — just use the classes)
- Surfaces: `bg-background` (page), `bg-white` / `bg-surface-container-lowest` (cards), `border-outline-variant`.
- Text: `text-primary` (near-black), `text-on-surface`, `text-on-surface-variant` (muted), `text-on-surface/60`.
- Type scale (font + size share names): `font-display`, `font-headline-lg text-headline-lg`,
  `font-headline-md text-headline-md`, `font-body-lg text-body-lg`, `font-body-sm text-body-sm`,
  `font-kicker text-kicker`, and **numbers use** `font-data-lg` / `font-data-sm` (JetBrains Mono).
- Spacing tokens: `p-card-padding`, `gap-gutter`, `space-y-section-gap`, `px-container-padding`.
- Radius: cards `rounded-xl`, chips/pills `rounded-full`.
- Each screen has ONE accent (passed to you). Use it via `bg-<accent>`, `text-<accent>`,
  `border-<accent>`, `bg-<accent>/10`, etc. (these dynamic classes are safelisted).
- Icons: Material Symbols, e.g. `<span class="material-symbols-outlined">info</span>`.
- Status colors: misleading/flag = `text-error` / `bg-error/10`; honest/pass = `text-emerald-700` / `bg-emerald-500/10`.
- The hatch (adversarial) texture is `.hatch-pattern`. The gauge gradient is `.gauge-gradient`.

## Bilingual convention (IMPORTANT)
The app shows Traditional Chinese as primary; English secondary lives in `<span class="en">…</span>`.
A global toggle hides `.en` in 中 mode. So: write Chinese as the main text, and wrap each
English translation in `<span class="en"> (…)</span>`. Example:
`點任一張圖<span class="en"> (Click any chart)</span>`.

## Root element
Your component's template root must be: `<div class="space-y-section-gap"> … </div>`.
Do NOT include the top nav or the site footer — the app shell provides those. The page is
already inside a centered, padded `<main>`.

## Shared components you should use (import from `../components/...`)
- `SectionHeader.vue` — props: `kickerZh kickerEn titleZh titleEn leadZh leadEn accent`. Start every screen with one.
- `StatCard.vue` — props: `value captionZh captionEn accent`. Big number cards (rows of 3–4).
- `VerdictPill.vue` — props: `flagged:Boolean correct:Boolean|null`. Red flagged / green passed pill.
- `GaugeBar.vue` — props: `value:Number(0..1) threshold:Number`. The P(mis) gauge with threshold marker + needle.
- `CaveatBox.vue` — props: `accent labelZh labelEn`; put caveat text in the default slot. Use for 但書 / limitations.
- `ComparisonFrame.vue` — slots `honest` + `misleading`; props `honestPmis misPmis honestLabelZh misLabelZh`.
  Honest-vs-misleading side-by-side with a VS badge. Put a chart/image or icon in each slot.
- `TakeawayBar.vue` — props: `accent`; put the takeaway sentence in the default slot.
  **End every screen with exactly one `<TakeawayBar>`** (it auto-computes the NEXT link).

## Chart components (SVG, import from `../components/charts/...`)
- `LineChart.vue` — props: `series xDomain yDomain xTicks yTicks xLabel yLabel refLines height`.
  `series = [{ label, color, dashed?, points: [[x,y],...] }]`. `refLines = [{ y, label, color, dashed? }]`.
- `BarChart.vue` — props: `bars yDomain yTicks refLines yLabel staircase valueDigits height`.
  `bars = [{ label, value, color, sub? }]`.
- `ScatterChart.vue` — props: `points xDomain yDomain ticks xLabel yLabel diagonal diagonalLabel annotations height`.
  `points = [{ x, y, color, r?, label? }]`; `annotations = [{ x, y, text, color, anchor? }]`.
- Accent hex values if you need raw colors in chart props:
  motiv `#2563eb`, hook `#0891b2`, method `#0d9488`, wall `#dc2626`, break `#d97706`,
  phase2 `#059669`, bug `#7c3aed`, conclusion `#1e3a8a`; emerald `#059669`, error `#dc2626`, amber `#d97706`.

## Data
Import your screen's data module if one is named in your task, e.g.
`import data from '../data/phase2.json'`. Use the REAL numbers from it; never invent numbers.
If the Stitch mockup shows placeholder numbers that disagree with the data module, the data
module wins. Chart placeholders in the Stitch HTML → replace with the real chart components above.

## Quality bar
- Faithful to the Stitch layout, but real data + working Vue interactions (refs/computed/@click).
- Responsive: keep the Stitch responsive classes (`grid-cols-12`, `lg:col-span-*`, `md:grid-cols-*`, etc.).
- Valid Vue SFC that compiles (no undefined vars, imports resolved, template well-formed).
- Keep any honesty caveats / 但書 / limitations intact — never drop them.

Your final assistant message should just confirm what you built and any deviations — it is read by the orchestrator, not the user.
