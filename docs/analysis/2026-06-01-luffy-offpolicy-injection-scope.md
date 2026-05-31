# Scope — LUFFY-style off-policy injection to break Red's cross-input collapse

> ⛔ **SUPERSEDED (2026-06-01) — DO NOT BUILD.** While building the M0 demo
> generator we falsified LUFFY's load-bearing precondition: on the collapsed
> chart types (pie/box) there is NO high-reward demo to inject, because the
> frozen Blue critic over-flags those charts (catches every attack, conf ~0.95).
> The collapse is Blue-side reward-saturation, not Red-side exploration. See
> **`2026-06-01-luffy-precondition-falsified.md`**. This scope is kept for the
> record (and the GRPO-loop / completion-format mapping is still accurate), but
> the build plan is shelved.

**Date:** 2026-06-01
**Why:** GATE 2 showed the oracle gate fires correctly but Red doesn't branch,
because on collapsed (all-inapplicable) groups the advantage is non-discriminative
even under the already-active NGRPO. The fix is to **put a chart-type-applicable
attack INTO the group** so it becomes a *mixed* group — where the project's
CURRENT advantage math already reinforces it (verified: NGRPO gives an applicable
attack +1.19 vs −0.68 for the rest). This doc scopes how.

Investigation: 4 parallel agents mapped (a) the GRPO loop, (b) the harvest tool,
(c) the completion format, (d) LUFFY's exact mechanism (paper + repo read verbatim).

---

## 0. The core mechanism (why this is the right layer)

LUFFY = **Mixed-Policy GRPO + policy shaping**. A group of N is `(N−K)` on-policy
rollouts + `K` off-policy demo completions *for the same prompt*. Three deltas,
each load-bearing (verified from `ElliottYan/LUFFY/.../mix_core_alg.py`):

1. **Mixed-group advantage** — demos are extra group members. When on-policy
   rewards are collapsed (all equal), the high-reward demo creates non-zero
   advantage on a token sequence the policy currently assigns low prob → a
   gradient that pulls Red toward the rewarding action. *(This is exactly our
   collapsed-pie-group case; our NGRPO already does the reinforcement once the
   demo is present.)*
2. **`π_φ = 1` + no clip on demo tokens** — the demo's behavior policy is
   unknown, so its ratio collapses to `π_θ` (numerator only) and clipping is
   dropped (standard PPO clip would zero the demo's gradient because
   `π_θ_old(demo) ≈ 0` → ratio explodes → clipped away). `mix_core_alg.py:165,208`.
3. **Policy shaping `f(p)=p/(p+0.1)`** on the demo ratio — concave, amplifies
   gradient on low-probability *crucial* tokens, prevents entropy-collapse /
   superficial imitation. `mix_core_alg.py:175`. Without it you imitate surface
   form but don't acquire the new behavior.

Hyperparams (paper + train.sh): N=8, K=1 (`n_prefix=1` → 7 on + 1 off), γ=0.1,
no KL, temperature 1.0, reward {0,1}. Gains +6.4 ID / +6.2 OOD on Qwen2.5-Math-7B.

---

## 1. ⭐ The demo SOURCE decision (the most important design choice)

**LUFFY's load-bearing precondition (verified caveat):** *"Without genuinely-
better demos, injection cannot lift the policy above its own ceiling — demos must
come from OUTSIDE the policy's ceiling."*

This kills the obvious plan of using the **Option B-offline blind-spot harvest**
as the demo source:
- The harvest collects **Red's OWN attacks that fooled the frozen Blue**
  (`data/red_blindspots_vloracritic.jsonl`, 40 records). Those are *within* Red's
  distribution — Red already produces them — so they teach nothing new about
  never-sampled chart-type-applicable attacks.
- Coverage is also wrong: of 40 harvested, **pie = 2** (the chart type we most
  need). And the records are incomplete (no `completion_text` / `data_stats`;
  recoverable from `grpo_result.json per_completion_attacks` by `completion_id`).

**Decision: generate demos with the Stage-1 oracle, not the harvest.** The
input-relative severity oracle (`src/evaluation/input_relative_severity.py`) can,
for ANY input chart, *construct* a maximally-severe chart-type-applicable attack
deterministically (its per-type intensity functions invert to the optimal value:
pie → `cherry_pick_keep_ratio≈0.1` + `area_scale_exponent≈1.5` + `use_3d`;
bar → `y_axis.min_value≈0.85·data_max`; etc.). This closes the loop: the oracle,
which was "necessary but not sufficient" as a *reward gate* (GATE 2), becomes the
**generator of the off-policy demos** that supply the actions Red never samples.

**Demo quality gate (critical):** a LUFFY demo must have HIGH *total* reward =
applicable (oracle r_vuln high, guaranteed by construction) **AND** fool Blue
(r_learnability high). Oracle-construction guarantees only the first. So the
pipeline must **construct → render → score with the full reward fn → keep only
high-total-reward demos** per chart type. A maximally-severe-but-obvious attack
that Blue catches is a bad demo (low reward → no positive advantage).

Demo-source options, ranked:
1. **Oracle-construct + reward-filter** (recommended): guaranteed applicable +
   never-sampled; filter by rendered reward to ensure it fools Blue. Self-
   contained, no external model.
2. **Hand-authored applicable+subtle attacks per chart type** (best quality,
   manual; good for a tiny high-quality seed set, ~3–5 per chart type).
3. **Stronger model (VL-7B or API) generates attacks** (genuinely outside Red-3B
   ceiling; more infra, non-stationary).
4. **Harvest** — ❌ not for teaching new attacks (within Red's ceiling); only
   useful if we want Red to *retain* attacks it already found.

---

## 2. Where it splices into our GRPO loop

Pipeline (from the map): on-policy generation (HF generate, G=8, no vLLM) →
`reward_fn` closure returns `List[float]` → `NGRPOTrainer._generate_and_score_completions`
(`ngrpo_trainer.py:206-290`) reshapes rewards `(N,)→(n_groups,G)`, computes
NGRPO/RAE advantages, writes back `output['advantages']` → TRL `compute_loss`.

**Two honest implementation realities the simplified pseudo-code missed:**
- Injecting a demo is NOT just "append its reward." The demo's **tokens must be
  in TRL's batch tensors** (input_ids/completion_mask/old_logprobs) for the loss
  to backprop through them. So injection happens at the **generation level**
  (override `_generate_and_score_completions` to splice demo token sequences into
  the batch), not merely at the reward list.
- The LUFFY deltas (no-clip + shaping on demo tokens) live in **`compute_loss`**,
  which is TRL's (open-source — readable from the installed `trl` package, NOT
  closed). A faithful port subclasses `compute_loss` and applies the demo-token
  mask. TRL-version-coupled.

---

## 3. Staged implementation plan (de-risked)

### Milestone 0 — demo generator (pure offline, no GPU)
- New `experiments/oracle_step1/build_offpolicy_demos.py`: for each chart type,
  oracle-construct K candidate applicable attacks (invert the per-type intensity
  to the severity-maximizing value), emit them as **byte-exact Red completion
  JSON** (`config_modifications`+`intended_deception`+`novelty_claim`, fields from
  the 58-path whitelist, templated `reason`s). Output `(prompt, completion)` pairs
  matching the exact chat format (`SFT_SYSTEM_PROMPT` + `build_sft_aligned_user_message`).
- **Offline-verifiable:** assert each demo parses (`_parse_completion_json`),
  every field is whitelisted, and `combo_severity` ≥ a threshold for its chart type.

### Milestone 1 — CHEAP demo injection via SFT (reuse existing infra, recommended FIRST)
- Before committing to TRL loss surgery, test the *demo-source hypothesis*
  cheaply: inject the M0 demos through **SFT**, not mixed-policy GRPO.
  - Either augment `red_agent_coldstart_sft_v7.jsonl` with the demos, OR use the
    existing **Active-Attacks** periodic-SFT-refresh hook (already in the trainer)
    to refresh Red on the demos every K epochs during GRPO.
- Render the demos + score with the full reward fn first; keep only high-reward
  ones (the demo quality gate).
- Re-run the 30-ep oracle GRPO + **GATE-2-rerun** (`gate2_rigorous.py`): does the
  permutation null test now show real cross-input structure, and does
  non-cartesian r_vuln rise?
- **Why first:** ~zero new RL code; directly tests "does giving Red applicable
  examples make it branch." If YES → demos work, and full LUFFY will sharpen it.
  If NO → either the demos aren't good (fix M0) or the bottleneck is deeper than
  exploration — either way we learn it for the price of an SFT run, not loss surgery.
- ⚠️ Caveat: SFT-injection is cruder than LUFFY (pure imitation, no advantage
  shaping, can over-fit the demos / regress diversity). It's a *test*, not the
  final method.

### Milestone 2 — full LUFFY mixed-policy GRPO (only if M1 is promising)
- Read the installed `trl` GRPOTrainer source (`_generate_and_score_completions`
  + `compute_loss`) to get the exact tensor contract for this version.
- Override `_generate_and_score_completions`: generate G−K on-policy, splice K
  demo completions (tokenized, with `prefix_mask=1`) into the batch; compute
  rewards for all; mixed-group advantage (decide baseline: on-policy-only mean,
  per the repo, so the demo gets a clean positive signal on collapsed groups).
- Override `compute_loss`: for `prefix_mask` tokens use `ratio=π_θ` (no
  `π_θ_old`), **no clip**, and shaping `f(p)=p/(p+0.1)`; on-policy tokens keep
  the standard clipped surrogate.
- Config knobs: `red_offpolicy_k` (default 0 = off), `red_offpolicy_shaping_gamma`
  (0.1), `red_offpolicy_demo_path`, with the same callsite-assert discipline.
- **Offline-verifiable before GPU:** unit-test that a collapsed all-zero pie group
  + 1 demo yields non-zero advantage variance and a positive advantage on the
  demo; that demo-token loss has no clip + correct shaping scale.

### Milestone 3 — pilot + GATE-2 + (if it branches) re-open Stage 3
- 30-ep seed-42 with K=1, GATE-2-rerun. If cross-input structure becomes
  significant AND non-cartesian r_vuln rises → branching achieved → the original
  Stage-3 co-evolution (fictitious play) becomes viable again.

---

## 4. Concrete code touch-points

| piece | file:line | role |
|---|---|---|
| advantage hook | `ngrpo_trainer.py:206-290` | where mixed-group advantage is computed; demo splice point |
| reward hook | `ngrpo_trainer.py:178-201` | `self._last_raw_rewards` (extend by K) |
| reward fn | `lora_subprocess_worker_grpo_red.py:1370-1662` | scores demos identically (no demo/rollout distinction) |
| dataset build | `lora_subprocess_worker_grpo_red.py:1816-1833` | prompt format for demos |
| completion format | `lora_subprocess_worker_grpo_red.py:427-488` (parse), `83-125` (system), `128-209` (user msg) | byte-exact demo format |
| whitelist | `lora_subprocess_worker_grpo_red.py:253-312` | 58 fields demos must respect |
| oracle | `src/evaluation/input_relative_severity.py` | demo generator (invert intensity → max-severity value) |
| Active-Attacks SFT refresh | trainer (search `active_attacks`) | M1 cheap-injection vehicle |
| harvest (NOT demo source) | `experiments/harvest_red_blindspots.py` | within-ceiling; skip for teaching |

## 5. Risks / open questions

1. **Demos must beat Red's ceiling** — the #1 LUFFY precondition. Oracle-
   construction guarantees *applicability* but not *subtlety*; the render+reward
   filter is essential, and if no constructed pie attack both applies AND fools
   Blue, the demo source fails and we need hand-authored / stronger-model demos.
2. **TRL-version coupling** — `compute_loss`/`_generate_and_score_completions`
   tensor contract must be read from the installed `trl`; the LUFFY deltas are
   loss-level surgery.
3. **no-clip stability** — our reward is multi-dim/noisier than {0,1} math
   correctness; the unclipped `−A·π_θ` demo term can spike. Enable the optional
   `off_min_clip/off_max_clip` clamps; track entropy (must not collapse).
4. **Demo over-fitting / diversity regression** (esp. M1 SFT route) — anchor with
   the existing Misviz/SFT mix; watch combo entropy.
5. **Does branching even need LUFFY, or does M1-SFT suffice?** Open — M1 answers it.
6. **Co-evolution non-stationarity** — once Red branches and Blue un-freezes, the
   demo set must be refreshed (demos go stale as Blue improves). Periodic
   oracle-reconstruction handles this.

## 6. Recommended first step

**Build Milestone 0 (demo generator, offline) + run Milestone 1 (SFT-injection
test).** It's the cheapest way to learn whether supplying chart-type-applicable
demos makes Red branch, reuses existing infra, needs no TRL loss surgery, and its
result decides whether the full LUFFY M2 is worth building. Total: one offline
script + one 30-ep GRPO run + GATE-2-rerun (~1 hr GPU).
