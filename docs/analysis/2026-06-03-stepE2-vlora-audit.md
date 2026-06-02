# Audit — "online vision-LoRA 動眼睛" (exp28 / Step E2): real breakthrough, artefact, or over-claim?

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Role:** adversarial audit (default-distrust; refuting a "success" is OK and valued)
**Scope:** matplotlib synthetic (Misviz-synth). Pure verification, offline, no GPU, no training.
**Audit artefacts (committed, re-runnable):**
- `experiments/audit/audit_A_existence.py` (+ `results/audit_A_existence.json`)
- `experiments/audit/audit_B_stepE_recompute.py` (+ `results/audit_B_stepE_recompute.json`)
- `experiments/audit/audit_C_concurrent_session.py` (+ `results/audit_C_concurrent_session.json`)
- 2 adversarial skeptic sub-agents (workflow `wf_fb66868a-aed`)

---

## TL;DR — there is NOTHING to audit yet: the result does not exist. Verdict = **PREMATURE / NOT-YET-RUN** (a special case of NO-OP)

The task asked me to verify a **completed** "online vision-LoRA co-evolution" result — combo Red (GRPO) ↔ online Blue (head **+ vision-LoRA encoder** jointly BCE-trained), claiming a discrimination breakthrough (AUC from Step E's 0.7626 toward 0.78+), with a config `exp28_redcombo_vlora_online.yaml` and a result memo `2026-06-03-...stepE2...md`.

**That result has not been produced.** Three independent lines of evidence:

1. **At this audit's start, exp28 did not exist at all** — zero filesystem hits, zero content-grep hits across the whole repo and `/mnt/nfs/maokao_3` (Audit A, snapshot ~01:13–01:16 local).
2. **A SEPARATE, concurrently-running Claude Code session is mid-build.** During the audit, exp28 scaffold files appeared in the working tree **in real time** — config `01:17:30` → fresh zero-init vision-LoRA adapter `01:18–01:19` → `assert_exp28_wiring.py` `01:19:56` → **1-epoch smoke launched `01:21:21`** (`logs/exp28_smoke/smoke.log`), authored by session `76a9fdab…` (this audit is `1fbd1aaf…`). The live processes (PIDs 1846657 / 1847261 / 1847482) were captured running `exp7_vl7b_adversarial.py --config …exp28… --max-epochs 1` at the **Red cold-start** stage.
3. **No deliverable exists.** As of the snapshot (`01:27`): **no** `experiments/results/exp28_*.json`, **no** `docs/analysis/2026-06-03-…stepE2….md` memo, **no** completed epoch / Blue critique / head+vision-LoRA BCE step / AUC / eval in `smoke.log` (it stops 43 lines in, right after launching the Red coldstart subprocess), **empty** run/checkpoint dirs, and **nothing committed to git** (all exp28 paths untracked).

So **any "AUC 0.78+ breakthrough" claim is unsupported because the run has not happened.** This is exactly the project's recurring failure mode (a "success" that dissolves on inspection) — here in its strongest form: the success refers to an experiment that is still in its first ~6 minutes of a smoke test.

> ⚠️ **Operational hazard surfaced by this audit:** two Claude sessions are operating on the **same working tree** at once, one of them running a **live GPU experiment**. I initially (wrongly) suspected the exp28 files were contamination from my own skeptic sub-agents and considered deleting them — timestamp forensics proved they belong to the live concurrent session, so **deleting them would have destroyed a running experiment.** Recommend serialising: let the build session finish and emit a real result JSON + memo, **then** re-run this audit harness.

---

## What the four-way comparison actually looks like

| run | what moved | AUC (max-score) | BalAcc@0.5 | best-Youden BalAcc | status |
|---|---|---|---|---|---|
| frozen head (exp25cls) | nothing | **0.7764** | 0.6249 | 0.7037 | baseline ✓ recomputed |
| Step E (exp27, ep9) | **head only** (eyes frozen) | 0.7626 | 0.6838 | 0.6949 | ✓ recomputed, honest |
| offline Step-3 vLoRA (ep8) | **eyes (offline)** | **0.8007** | — | — | ✓ recomputed |
| **exp28 (online eyes)** | **eyes (online), claimed** | **— (does not exist)** | — | — | **smoke in progress** |

The exp28 cell is **empty**. Note the trap the task itself flagged: Step E's 0.7626 is **below** frozen 0.7764, so "beats Step E" ≠ "breakthrough". The bar a real discrimination win must clear is **frozen 0.7764** (and ideally offline 0.8007), not 0.7626.

---

## Verifications that DO stand (the audit groundwork is solid)

### A — Eyes truly did NOT move in Step E (the existing baseline); its memo is honest
- **Checkpoint forensics (Audit B):** all 10 Step-E heads `head_ep0..9.pt` contain exactly **4 tensors (fc1/fc2 w+b), 3,699,740 params, zero encoder/vision/LoRA tensors**; no vision-LoRA adapter sibling in the Step-E dir. `dual_grpo_state_epoch_009.json` reports `blue_lora_delta = 0.0` (only `red_lora_delta` non-zero).
- **Code trace (Skeptic 2):** `blue_head_train_vision_lora_online: false` → `_train_head_step_online` (head-only) → `head_server.train_step` builds `AdamW(head.parameters())` **only**; encoder never `requires_grad`; `blue_head_encoder_adapter_path` defaults `None` and is unset in exp27, so no vision-LoRA is even attached. The eyes-move path (`train_step_joint_live`) is not called. Every saved adapter under exp27 is the **Red 3B language LoRA**; zero Blue vision adapter.
- This corrects nothing in the **Step E memo** (`2026-06-02-red-combo-stepE-online-blue-result.md`) — its claims ("head-only / frozen encoder", "recalibration not discrimination", "frozen-encoder ceiling holds", online vision-LoRA listed as the *next* attempt) are **accurate and reproduced**.

### B — Step E is RECALIBRATION-ONLY, not improved discrimination (independently recomputed, deltas ≈ 0)
My recompute reproduces the memo's numbers to ~0 (`audit_B_stepE_recompute.json`): frozen AUC **0.7764**, Step-E AUC curve **0.7724→…→0.7626** (monotone-ish **down**, never beats frozen), BalAcc@0.5 **0.6411→0.6838** (up), best-Youden BalAcc flat (~0.69–0.70), best-Youden threshold sliding **0.823→0.566**. AUC is threshold-independent and went *down* → the @0.5 gain is the head moving its boundary toward 0.5 (recalibration), **not** new visual evidence. Offline Step-3 (eyes moved offline) reproduces **0.8007** and needs its **re-extracted** vLoRA features (−0.049 on the frozen cache) — i.e. raising AUC genuinely requires moving the eyes, and no re-extracted features exist for any combo-Red run.

### C — Adversarial cross-check: both skeptics' refutations FAILED (high confidence)
- **Skeptic "find-the-experiment":** could not find any completed exp28 run/result/memo/commit anywhere; its best rebuttal ("‘never run’ is too strong — a smoke was started") is a semantic quibble that does not rescue a *result*.
- **Skeptic "eyes-and-AUC":** strongest rebuttal was that under a **mean**-over-28 aggregator, Step-E AUC *rises* (frozen 0.7535 → ep9 0.7752). **Tested and falsified:** the deployed `/critique`, both server eval methods, and `v25cls_eval.py` all use `max(s)` — the mean score is never consumed, so the mean-AUC rise is on a quantity the system does not operate on. Independent `sklearn.roc_auc_score` reconfirms max-AUC ep9 0.7626 < frozen 0.7764.

---

## Answers to the audit's five required questions

1. **眼睛真的動了嗎?** For the audited claim (exp28): **cannot be assessed — no training step has completed** (smoke still in Red coldstart; no `lora_gn` logged yet). For Step E (the existing baseline): **NO — eyes frozen**, proven at checkpoint + code + `blue_lora_delta=0` level. The concurrent session *did* build a fresh vision-LoRA adapter and the exp28 config *does* set `vision_lora_online: true` on its active line, but **a wired plan is not a run**.
2. **AUC 真突破還是校準?** **No exp28 AUC exists.** The only measurable nearby result, Step E, is **RECALIBRATION-ONLY** (AUC down, never beats frozen 0.7764). No breakthrough has been produced.
3. **沒崩 / 沒學歪?** **N/A** — no completed run to evaluate (mid_frac / FPR / recall / Red-collapse cannot be read from a smoke that hasn't reached an epoch).
4. **結論是否站得住?** The premise — that a completed online-vision-LoRA breakthrough exists to verify — is **false/premature**. Honest verdict: **NO-OP / PREMATURE (NOT-YET-RUN)**. Defaulting to the conservative reading per audit protocol.
5. **修正 memo 的站不住宣稱:** the referenced `2026-06-03-…stepE2…` memo **does not exist**, so there is nothing to correct there. The nearest real memo (Step E, 2026-06-02) was checked and is **honest/accurate** — no corrections needed.

---

## Recommendation
**Do not treat exp28 as a result.** When the concurrent session finishes a real ≥10-epoch run and emits a result JSON + memo, re-run `experiments/audit/audit_*` and apply the standing checks: (a) `lora_gn > 0` every epoch (grad-checkpointing-detach landmine the exp28 config itself warns about); (b) ep0-vs-final adapter delta > 0; (c) **AUC must beat frozen 0.7764** (not just Step E's 0.7626) to claim discrimination; (d) mid_frac ≥ 0.15, FPR/recall not runaway, Red `combo_top1_share` < 1.0; (e) exclude fallback/render-fail rows and inspect the full 28-dim distribution, not just `max`. And **serialise the two sessions** to avoid GPU/git collisions.
