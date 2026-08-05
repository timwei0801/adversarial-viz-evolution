export const meta = {
  name: 'exp28-verdict-review',
  description: 'Adversarial 4-lens review of the exp28 online-vision-LoRA verdict (BREAKTHROUGH vs PARTIAL vs CEILING)',
  phases: [
    { title: 'Review', detail: '4 independent adversarial lenses on the verdict' },
    { title: 'Synthesize', detail: 'adjudicate final honest verdict from the 4 reviews' },
  ],
}

// args.data = full markdown data summary (trajectory + full-test numbers + comparison points)
const DATA = (args && args.data) || 'NO DATA PROVIDED'

const REVIEW_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['lens', 'verdict_lean', 'primary_argument', 'strongest_counterargument', 'confidence', 'caveats'],
  properties: {
    lens: { type: 'string' },
    verdict_lean: { type: 'string', enum: ['BREAKTHROUGH', 'PARTIAL', 'CEILING', 'FAIL'] },
    primary_argument: { type: 'string' },
    strongest_counterargument: { type: 'string' },
    confidence: { type: 'number' },
    caveats: { type: 'array', items: { type: 'string' } },
  },
}

const LENSES = [
  {
    key: 'statistical',
    prompt: `You are a hard-nosed STATISTICAL-RIGOR reviewer. Single seed (42), per-epoch eval on a 256-image subset, full-test n=2343. The headline is ep0 full-test AUC 0.7814 vs an apples-to-apples frozen-LIVE control 0.7742 (same live path) and frozen-CACHED 0.7764. Is a +0.005..+0.007 AUC delta meaningful at n=2343 with one seed? Is the ep0 peak a blip (the subset trajectory peaks ep0-2 then declines monotonically to AUC 0.6799 by ep9)? Consider AUC standard error at this n and base rate (pos=1493/neg=850). Decide whether the 0.78 crossing is signal or noise.`,
  },
  {
    key: 'mechanistic',
    prompt: `You are a MECHANISTIC reviewer. Threshold-independent best-Youden BalAcc is FLAT: frozen-live 0.7051 -> ep0 0.7058 (+0.0007), while AUC nudges 0.7742->0.7814. mid_frac stays healthy (0.265-0.316) all 10 epochs (no bimodal collapse). FPR drifts up 0.678->0.833 (operating-point recalibration) but recall stays ~0.92-0.95. lora_gn>0 every epoch (eyes genuinely trained, not the grad-ckpt-detach silent-degrade). Does "AUC up a hair + best-Youden flat + FPR drift + no collapse" mean the EYES added real discrimination, or just re-ranked in regions that do not move the optimal operating point? Is the representational ceiling broken or intact?`,
  },
  {
    key: 'comparison_validity',
    prompt: `You are a COMPARISON-VALIDITY reviewer. exp28 is a clean control vs Step E (exp27): same base head (head_best.pt), fresh zero-init LoRA (lora_B=0 -> epoch-0 == frozen). Step E (head-only online) ep9 AUC 0.7626 (DROPPED from frozen 0.7764 — recalibration). exp28 (eyes online) ep0 AUC 0.7814 (ROSE). Offline Step-3 eyes (full train_small, 12 ep) reached AUC 0.801. exp28 saw only 8 Red + 8 Misviz images/epoch (160 total). Is the right comparison vs frozen-cached, frozen-live, or Step E? Is "+0.019 over Step E" a fair claim? Does the tiny online image budget (160) make the result a budget artifact rather than a ceiling? Is the fresh-LoRA control truly equivalent to Step E?`,
  },
  {
    key: 'alternative_hypothesis',
    prompt: `You are an ALTERNATIVE-HYPOTHESIS reviewer. The task pre-registered: BREAKTHROUGH = AUC>=0.78 + mid_frac>=0.15 + FPR not runaway + Red not collapsed. By the LETTER, ep0 (0.7814) and possibly ep2 meet AUC>=0.78, mid_frac healthy, Red not collapsed (combo_top1 max 0.625), 100% parse. But the AUC then DECLINES below frozen by ep9 (over-training on 16 img/epoch?), and best-Youden is flat. Argue the strongest case that this is actually a different verdict than it looks: could it be (a) a genuine but transient breakthrough that over-trains away, (b) PARTIAL because the gain is unsustained + best-Youden flat, or (c) CEILING because the apples-to-apples increment is within noise? Which pre-registered band is most HONEST given the task said "撞天花板就說撞天花板,不調參硬救"?`,
  },
]

phase('Review')
const reviews = await parallel(
  LENSES.map((l) => () =>
    agent(
      `${l.prompt}\n\n=== FULL exp28 DATA ===\n${DATA}\n\nReturn your structured verdict for the "${l.key}" lens. Be adversarial and specific; cite the numbers.`,
      { label: `review:${l.key}`, phase: 'Review', schema: REVIEW_SCHEMA }
    )
  )
)

const valid = reviews.filter(Boolean)
log(`${valid.length}/4 lens reviews returned`)

phase('Synthesize')
const SYNTH_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['final_verdict', 'one_line', 'justification', 'honest_caveats', 'dissent'],
  properties: {
    final_verdict: { type: 'string', enum: ['BREAKTHROUGH', 'PARTIAL', 'CEILING', 'FAIL', 'BREAKTHROUGH-by-letter/PARTIAL-in-substance'] },
    one_line: { type: 'string' },
    justification: { type: 'string' },
    honest_caveats: { type: 'array', items: { type: 'string' } },
    dissent: { type: 'string' },
  },
}

const synth = await agent(
  `You are the SYNTHESIS adjudicator for a master's-thesis result. You must produce the single most HONEST verdict, not the most flattering. Pre-registered bands: BREAKTHROUGH (AUC>=0.78 sustained + healthy + Red ok), PARTIAL (AUC up vs Step E but <0.78, or better calibration + small discrimination rise), CEILING (AUC flat/down + mid_frac healthy => capacity ceiling), FAIL (collapse/runaway).\n\nThe 4 lens reviews:\n${JSON.stringify(valid, null, 2)}\n\n=== FULL exp28 DATA ===\n${DATA}\n\nAdjudicate. The thesis values an honest ceiling result as much as a breakthrough. Weigh: ep0 AUC 0.7814 crosses 0.78 (letter of BREAKTHROUGH) BUT the apples-to-apples frozen-live increment is only +0.007, best-Youden is flat (ceiling intact), the gain does not sustain (AUC declines to 0.6799 by ep9), and it is far below the offline eyes ceiling 0.801. Capture any dissent.`,
  { label: 'synthesize', phase: 'Synthesize', schema: SYNTH_SCHEMA }
)

return { reviews: valid, synthesis: synth }
