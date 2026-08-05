# A (Blue too strong) vs B (Red attacks weak / structurally detectable) — raw-data adjudication

**Date**: 2026-06-02
**Branch**: `feature/v25-oracle-input-relative-severity`
**Nature**: pure offline — statistics on the already-logged post-fix PERSIST run
(`outputs/exp25grpo_oracle_rerun_postfix/rvuln_all.jsonl`, 240 rollouts). No
training, no GPU. Script `experiments/oracle_audit/a_vs_b_analysis.py` →
`a_vs_b_analysis.json`.
**Scope**: synth-only (Misviz). The pre-fix baseline is used only as a reference
for the r_vuln distribution.

## Why

The PERSIST re-run (commit ddadf2e) drew a "Blue too strong (saturation)"
conclusion but did **not** separate two causes that produce the same surface
observation. **A** = Blue catches even objectively-severe (high-r_vuln) attacks.
**B** = Red never produces severe attacks / config-diff-reachable attacks are
structurally detectable, so being caught is trivial. Contradiction in the headline
numbers (mean r_vuln ↑ favours A; empty-combo ↑ favours B; and r_vuln ↑ might just
be the oracle being more generous) demanded the raw cross-analysis below.

---

## The 5 statistics (post-fix run, n=240)

**[1] r_vuln distribution — high severity is ABUNDANT, not rare.**
mean 0.589; **%≥0.4 = 0.754**, **%≥0.6 = 0.517**; dead-zone 0.154.
Histogram (top bins): [0.4,0.6)=57, [0.6,0.8)=38, **[0.8,1.0]=86**. Pre-fix ref:
mean 0.464, %≥0.4 = 0.525. → Red **does** emit severe attacks, frequently. (Some
of the rise vs pre-fix is oracle generosity, but ~3/4 of attacks being severe
rules out B's premise either way.)

**[2] r_vuln × blue_conf crosstab (n_high_rvuln≥0.4 = 181).**
| | blue_conf>0.6 (caught) | blue_conf<0.4 (fools Blue) |
|---|---|---|
| **r_vuln≥0.4 (severe)** | **115** | 58 |
| r_vuln<0.4 (weak) | 39 | 19 |
- 63.5% of severe attacks are CAUGHT (A); 32.0% FOOL Blue.
- {severe AND fools Blue} = **58 ≠ 0** → "no strong attack fools Blue" is FALSE; Red can evade with severe attacks ~1/3 of the time.

**[3] DECISIVE — caught attacks are SEVERE, not weak.**
caught (blue_conf>0.6): n=154, **mean r_vuln 0.611, median 0.677, 75% ≥0.4**.
B predicts the caught attacks would cluster at LOW r_vuln (Blue only catches junk);
the data shows the OPPOSITE. **This refutes B.** (22 of the 154 caught sit at
r_vuln<0.01 — Blue over-flagging clean/empty charts, itself an A-flavour
over-trigger.) Fooled (blue_conf<0.4): n=77, mean r_vuln 0.532 (also severe).

**[4] Per-attack-type — no structural severity ceiling.**
EVERY misleader type reaches max r_vuln ≈ 0.9–1.0 (cherry_picking, non_linear_scale,
color_manipulation, context_omission, framing_bias, baseline_manipulation,
area_size, 3d, aspect_ratio … all max ≥0.90, most =1.000). No type is structurally
incapable of severity → the "third / per-type structural upper bound" is REJECTED.
Types differ in **detectability**, not severity capacity: mean blue_conf ranges
from ~0.55 (cherry_picking, legend, inverted) to ~0.74–0.84 (aspect_ratio,
missing_axis_labels). I.e. some severe attacks evade Blue more than others.

**[5] empty-combo = degenerate retreat (explored then gave up), not never-explored.**
empty-rate ep0-9 = 0.163 → ep20-29 = 0.263 (RISES → retreat). Of 185 non-empty
attacks: mean r_learn_eff 0.114, **max 0.735** (successful attacks DID exist),
%≥0.3 = 0.157, but **65% earned r_learn_eff ≤ 0.05** (≈0). Red tried real attacks,
most got caught → ≈0 reward → retreat to the empty combo.

---

## Verdict: **A (Blue too strong / over-flagging)** — with a learnability-reproducibility refinement. **B and the structural-ceiling third are REJECTED.**

Three independent refutations of B:
1. severe attacks are abundant (75% ≥0.4), not rare;
2. **caught attacks are severe (mean r_vuln 0.611, 75% ≥0.4)** — Blue catches strong attacks, not weak ones;
3. every attack type can reach max r_vuln ≈1.0 — no per-type structural ceiling.

A is the dominant cause: Blue (the frozen Step-3 critic, 0.83) catches ~64% of
objectively-severe attacks and over-flags clean charts. **But not pure-A** — 58
severe attacks (32%) DO fool Blue, and a max r_learn_eff of 0.735 proves evading
attacks exist. The residual question is why Red does not converge on the evaders:
[5] shows it explored and retreated because ~65% of attempts earn ≈0 (caught) and
the evading 32% are scattered across types/inputs (not a single reproducible
signature the GRPO advantage can lock onto). So the full mechanism is:

> **Blue is strong enough to catch most severe attacks AND over-flag clean ones
> (A); the minority of severe attacks that evade Blue are non-reproducible, so the
> per-group advantage can't lock onto them → Red degenerately retreats to empty.**

This is fully consistent with the PERSIST verdict and the prior GATE-2 forensic
(Blue saturation + advantage degeneracy). **The lever is Blue**, confirmed from the
raw data: de-saturate / per-chart-type-calibrate the critic so severe-but-evading
attacks become a learnable, reproducible gradient — NOT strengthen Red (Red already
makes severe attacks) and NOT extend oracle coverage (already done; r_vuln is not
the bottleneck).

### Honest caveats
- Single seed (42), single 30-ep run; n=240. Directionally strong, but one run.
- r_vuln is the (now-richer) oracle's assigned severity, not ground truth — its
  generosity is a known confound (flagged in [1]); the per-type and caught-vs-fooled
  *patterns*, not the absolute level, carry the verdict.
- blue_conf is the frozen Step-3 critic's; "Blue strong" is about THIS critic.
- Attribution in [4] spreads combo-level r_vuln across its member types (noisy-OR),
  so per-type means are approximate; the max-r_vuln-per-type signal is exact.

### Not executed (for user decision)
Do NOT touch Blue or Red here. Candidate next levers (all Blue-side): per-chart-type
calibration / a non-saturating or co-evolving critic / advantage reshaping on
collapsed groups, so the 32% evading severe attacks convert into a diversifying
signal. The 3 oracle-coverage fixes are permanent correct infra to keep.
