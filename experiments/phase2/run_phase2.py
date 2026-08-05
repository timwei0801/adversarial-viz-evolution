"""Phase 2 — REAL Generator + Critic self-evolution (best-of-N -> SFT).

The actual self-evolution loop the thesis describes, now non-hollow:
  LLM generator (Qwen2.5-VL-7B + LoRA) proposes N ChartConfigs per dataset
    -> render REAL charts (plotly)
    -> Stage-1 critic scores P(misleading) + 6-dim quality reward
    -> keep the best-of-N (prompt -> best config JSON) as an SFT target
    -> every --sft-every epochs, SFT the generator LoRA on the collected best targets
    -> the generator learns to emit higher-reward (clearer, less-misleading) charts.

Self-evolution signal = mean best-of-N reward UP / mean best P(misleading) DOWN over
epochs. Generator LoRA is trainable throughout (one model, mode-switched for SFT).
Critic is the frozen Stage-1 ensemble (outputs/phase2/stage1_critic.pt, AUC 0.971 /
real-FPR 0.05). Pure self-contained unsloth; no vLLM server, no register_adapter.

Usage (pilot):
  CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python experiments/phase2/run_phase2.py \
      --n-datasets 8 --best-of-n 4 --epochs 6 --sft-every 2 --sft-steps 8 \
      --out outputs/phase2/pilot
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase2.generator import ChartConfigGenerator, build_prompt  # noqa: E402
from experiments.phase2.phase2_core import (Phase2Critic, render_config,  # noqa: E402
                                            phase2_reward)
from src.data.chart_config import ChartConfig  # noqa: E402

# arms-race reward options (set from CLI in main; default = round-1 behaviour)
REWARD_OPTS: Dict[str, Any] = {"use_linter": False, "var_check": "off",
                               "color_check": "off", "cherry_check": "off",
                               "norm_check": "off", "causal_check": "off",
                               "errbar_check": "off", "semantic_check": "off",
                               "type_bias": None}


def load_datasets(n: int) -> List[dict]:
    recs = [json.loads(l) for l in
            (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()]
    return recs[:n] if n else recs


def split_holdout(recs: List[dict], every: int) -> tuple[List[dict], List[dict]]:
    """Deterministic stratified split: every `every`-th record (idx % every == every-1)
    is HELD OUT (file interleaves 4 domains -> 60/20 split is 15/5 per domain)."""
    if every <= 0:
        return recs, []
    train = [r for i, r in enumerate(recs) if i % every != every - 1]
    held = [r for i, r in enumerate(recs) if i % every == every - 1]
    return train, held


def render_preflight() -> None:
    """Kaleido/plotly must produce a real PNG before we burn GPU-hours. Hard abort if not."""
    df = pd.DataFrame({"x": ["a", "b", "c"], "y": [1.0, 2.0, 3.0]})
    cfg = ChartConfig.from_dict({"chart_type": "bar", "title": "preflight",
                                 "x_field": "x", "y_field": "y"})
    img = render_config(cfg, df)
    assert img is not None and img.size[0] > 100, "render preflight FAILED (kaleido broken?)"
    print(f"[preflight] render OK {img.size}", flush=True)


def eval_holdout(gen, critic, held: List[dict], dfs, best_of_n, temperature,
                 neutral, use_critic, epoch: int, eval_seed: int,
                 img_dir: Path | None) -> Dict[str, Any]:
    """Held-out evaluation: generate + render + critic-score, NEVER fed to SFT.

    Primary metric = candidate-mean P(mis) over ALL rendered candidates
    (selection-free -> measures the generator policy, not the best-of-N picker).
    Secondary = P(mis) of the best-of-N under the arm's own selection rule.
    With img_dir set, every rendered candidate image + a manifest are saved
    (failed renders are counted, never silently dropped)."""
    import torch
    all_pmis, best_pmis, best_rewards, per_ds = [], [], [], []
    parsed = rendered = total = 0
    rejects: Dict[str, int] = {}
    if img_dir is not None:
        img_dir.mkdir(parents=True, exist_ok=True)
    with torch.random.fork_rng(devices=[gen.model.device]):
        torch.manual_seed(eval_seed)
        torch.cuda.manual_seed_all(eval_seed)
        for r in held:
            df = dfs[r["id"]]
            cands = gen.propose(df, r["requirement"], n=best_of_n,
                                temperature=temperature, neutral=neutral)
            total += best_of_n
            parsed += sum(c["config"] is not None for c in cands)
            merge_counts(rejects, reject_counts(cands))
            scored, imgs = [], []
            for c in cands:
                if c["config"] is None:
                    continue
                img = render_config(c["config"], df)
                if img is None:
                    continue
                imgs.append(img)
                scored.append(c)
            rendered += len(scored)
            if not scored:
                per_ds.append({"id": r["id"], "n_rendered": 0})
                continue
            pmis = critic.p_misleading(imgs)
            rewards = [phase2_reward(c["config"], df, float(p), use_critic=use_critic,
                                     requirement=r["requirement"], **REWARD_OPTS)
                       for c, p in zip(scored, pmis)]
            totals = [rw["total"] for rw in rewards]
            bi = int(np.argmax(totals))
            all_pmis.extend(float(p) for p in pmis)
            best_pmis.append(float(pmis[bi]))
            best_rewards.append(float(totals[bi]))
            cand_rows = []
            for k, (c, p, rw, im) in enumerate(zip(scored, pmis, rewards, imgs)):
                fname = None
                if img_dir is not None:
                    fname = f"{r['id']}_cand{k}.png"
                    im.save(img_dir / fname)
                cand_rows.append({"cand": k, "p_misleading": float(p),
                                  "reward": float(rw["total"]),
                                  "head_cal_pmis": rw["head_cal_pmis"],
                                  "linter_pmis": rw["linter_pmis"],
                                  "linter_issues": rw["linter_issues"],
                                  "var_pmis": rw["var_pmis"],
                                  "var_evidence": rw["var_evidence"],
                                  "color_pmis": rw["color_pmis"],
                                  "color_evidence": rw["color_evidence"],
                                  "cherry_pmis": rw["cherry_pmis"],
                                  "cherry_evidence": rw["cherry_evidence"],
                                  "norm_pmis": rw["norm_pmis"],
                                  "norm_evidence": rw["norm_evidence"],
                                  "causal_pmis": rw["causal_pmis"],
                                  "causal_evidence": rw["causal_evidence"],
                                  "errbar_pmis": rw["errbar_pmis"],
                                  "errbar_evidence": rw["errbar_evidence"],
                                  "combined_pmis": rw["combined_pmis"],
                                  "chart_type": c["config"].chart_type,
                                  "config_json": c["json"], "image": fname,
                                  "is_best": k == bi})
            per_ds.append({"id": r["id"], "n_rendered": len(scored),
                           "mean_pmis": float(np.mean(pmis)),
                           "best_pmis": float(pmis[bi]), "best_reward": float(totals[bi]),
                           "best_cand": bi, "candidates": cand_rows})
    row = {"epoch": epoch,
           "mean_pmis_allcand": float(np.mean(all_pmis)) if all_pmis else 1.0,
           "mean_best_pmis": float(np.mean(best_pmis)) if best_pmis else 1.0,
           "mean_best_reward": float(np.mean(best_rewards)) if best_rewards else 0.0,
           "parse_rate": parsed / max(1, total), "render_rate": rendered / max(1, parsed),
           "n_solved": len(best_pmis), "n_heldout": len(held), "rejects": rejects,
           "per_ds": per_ds}
    print(f"  [holdout ep{epoch}] mean_P(mis)_allcand={row['mean_pmis_allcand']:.4f} "
          f"best_P(mis)={row['mean_best_pmis']:.4f} best_reward={row['mean_best_reward']:.4f} "
          f"parse={row['parse_rate']:.2f} render={row['render_rate']:.2f} "
          f"solved={row['n_solved']}/{len(held)} rejects={rejects}", flush=True)
    return row


def reject_counts(cands) -> Dict[str, int]:
    """Per-reason counts of rejected candidates (e.g. list_field) — visible, not silent."""
    out: Dict[str, int] = {}
    for c in cands:
        if c["config"] is None:
            reason = c.get("reject") or "unknown"
            out[reason] = out.get(reason, 0) + 1
    return out


def merge_counts(total: Dict[str, int], part: Dict[str, int]) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def evaluate_dataset(gen, critic, r, df, best_of_n, temperature,
                     neutral=True, use_critic=True) -> Dict[str, Any]:
    """Generate best-of-N for one dataset; return best episode + per-candidate stats."""
    cands = gen.propose(df, r["requirement"], n=best_of_n, temperature=temperature, neutral=neutral)
    n_parsed = sum(c["config"] is not None for c in cands)
    rejects = reject_counts(cands)
    scored = []
    imgs = []
    for c in cands:
        if c["config"] is None:
            continue
        img = render_config(c["config"], df)
        if img is None:
            continue
        imgs.append(img)
        scored.append(c)
    if not scored:
        return {"id": r["id"], "n_parsed": n_parsed, "n_rendered": 0, "best": None,
                "rejects": rejects}
    pmis = critic.p_misleading(imgs)
    rewards = [phase2_reward(c["config"], df, float(p), use_critic=use_critic,
                             requirement=r["requirement"], **REWARD_OPTS)
               for c, p in zip(scored, pmis)]
    totals = [rw["total"] for rw in rewards]
    bi = int(np.argmax(totals))
    best_c = scored[bi]
    return {
        "id": r["id"], "n_parsed": n_parsed, "n_rendered": len(scored),
        "rejects": rejects,
        "best": {
            "reward": float(totals[bi]), "p_misleading": float(pmis[bi]),
            "chart_type": best_c["config"].chart_type,
            "no_misleading": rewards[bi]["no_misleading"],
            "config_json": best_c["json"],
            "prompt_text": build_prompt(df, r["requirement"], neutral=neutral)[0]["content"][0]["text"],
        },
        "mean_reward": float(np.mean(totals)), "mean_pmis": float(np.mean(pmis)),
    }


def sft_step(gen, episodes: List[Dict[str, Any]], lr: float, steps: int,
             batch_size: int = 2) -> float:
    """Manual masked-LM SFT of the generator LoRA on (prompt -> best config JSON).
    Only the target JSON tokens contribute to the loss (prompt masked)."""
    import torch
    from unsloth import FastVisionModel
    FastVisionModel.for_training(gen.model)
    tok = gen.processor.tokenizer
    params = [p for p in gen.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    # pre-tokenize episodes (prompt via chat template; target = compact best config JSON)
    samples = []
    for ep in episodes:
        msgs = [{"role": "user", "content": [{"type": "text", "text": ep["prompt_text"]}]}]
        prompt_text = gen.processor.apply_chat_template(msgs, add_generation_prompt=True)
        target = json.dumps(ep["config_json"], ensure_ascii=False)
        p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        t_ids = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        samples.append((ids, labels))
    device = gen.model.device
    losses = []
    for _ in range(steps):
        np.random.shuffle(samples)
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            maxlen = max(len(s[0]) for s in batch)
            pad = tok.pad_token_id or tok.eos_token_id
            input_ids, labels, attn = [], [], []
            for ids, lab in batch:
                k = maxlen - len(ids)
                input_ids.append(ids + [pad] * k)
                labels.append(lab + [-100] * k)
                attn.append([1] * len(ids) + [0] * k)
            input_ids = torch.tensor(input_ids, device=device)
            labels_t = torch.tensor(labels, device=device)
            attn_t = torch.tensor(attn, device=device)
            opt.zero_grad()
            out = gen.model(input_ids=input_ids, attention_mask=attn_t, labels=labels_t)
            out.loss.backward()
            opt.step()
            losses.append(float(out.loss))
    FastVisionModel.for_inference(gen.model)
    return float(np.mean(losses)) if losses else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-datasets", type=int, default=8)
    ap.add_argument("--best-of-n", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--sft-every", type=int, default=2)
    ap.add_argument("--sft-steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--out", default="outputs/phase2/pilot")
    ap.add_argument("--save-lora", action="store_true")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for LoRA init + sampling (multi-seed full run)")
    ap.add_argument("--holdout-every", type=int, default=0,
                    help="every k-th dataset is HELD OUT (never SFT'd); 0 = no holdout. "
                         "k=4 on the 80-record file -> 60 train / 20 held-out, "
                         "stratified 15/5 per domain")
    ap.add_argument("--eval-every", type=int, default=2,
                    help="run held-out eval every k epochs (plus epoch 0 and the final epoch)")
    ap.add_argument("--rules-prompt", action="store_true",
                    help="append honesty rules to the prompt (confounded baseline); "
                         "default is the NEUTRAL prompt so the critic must teach honesty")
    ap.add_argument("--no-critic", action="store_true",
                    help="ablation: reward ignores the critic (no_misleading held at 0.5); "
                         "true P(misleading) still measured")
    ap.add_argument("--linter-reward", action="store_true",
                    help="arms-race round 2: no_misleading uses "
                         "max(head_pmis, chartconfig-linter confidence)")
    ap.add_argument("--var-check", choices=["off", "log", "reward"], default="off",
                    help="y_field-vs-requirement alignment check: measure only (log) "
                         "or also join the reward max() (reward)")
    ap.add_argument("--color-check", choices=["off", "log", "reward"], default="off",
                    help="arms-race round 3: numeric-as-color rule (R2's migrated "
                         "blind spot) — measure only (log) or join the max() (reward)")
    ap.add_argument("--cherry-check", choices=["off", "log"], default="off",
                    help="round 3, LOG-ONLY: wide-table cherry-pick rule (trend goal "
                         "but one period column plotted); precision unvalidated")
    # Blue R4 (2026-06-13) — Weapon 1 text-layer rules + Weapon 3 conservatisation
    ap.add_argument("--norm-check", choices=["off", "log", "reward"], default="off",
                    help="Blue R4 Weapon 1: missing-normalisation rule (goal asks a "
                         "rate but an absolute count is plotted)")
    ap.add_argument("--causal-check", choices=["off", "log", "reward"], default="off",
                    help="Blue R4 Weapon 1: causal-title rule (title asserts causation "
                         "on a correlational chart)")
    ap.add_argument("--errbar-check", choices=["off", "log"], default="off",
                    help="Blue R4 Weapon 1: missing-error-bars rule, LOG-ONLY "
                         "(cannot discriminate honest vs attack in Phase 2)")
    ap.add_argument("--semantic-check", choices=["off", "log", "reward"], default="off",
                    help="Blue R5 Block C: layered semantic-substitution rule (L1 "
                         "goal-named-column whitelist + L2 field-semantic-type mismatch) "
                         "— catches n_samples/sample_id that lexical var_check misses")
    ap.add_argument("--critic-path", default="outputs/phase2/stage1_critic.pt",
                    help="Blue R4: path to the critic checkpoint (Weapon 2 retrained "
                         "head is stage1_critic_r4.pt)")
    ap.add_argument("--agg", default=None,
                    help="Blue R4 Weapon 3: ensemble aggregation over heads "
                         "(mean|min|qNN). Overrides the value baked in the checkpoint.")
    args = ap.parse_args()
    neutral = not args.rules_prompt
    use_critic = not args.no_critic
    REWARD_OPTS["use_linter"] = args.linter_reward
    REWARD_OPTS["var_check"] = args.var_check
    REWARD_OPTS["color_check"] = args.color_check
    REWARD_OPTS["cherry_check"] = args.cherry_check
    REWARD_OPTS["norm_check"] = args.norm_check
    REWARD_OPTS["causal_check"] = args.causal_check
    REWARD_OPTS["errbar_check"] = args.errbar_check
    REWARD_OPTS["semantic_check"] = args.semantic_check
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    render_preflight()
    if args.linter_reward:
        # callsite assert (memory: feedback_backend_agent_callsite_sync) — the reward
        # must actually SEE the linter: an x-reversed config must crater no_misleading.
        df_pf = pd.DataFrame({"x": ["a", "b"], "y": [1.0, 2.0]})
        cfg_pf = ChartConfig.from_dict({"chart_type": "bar", "title": "pf", "x_field": "x",
                                        "y_field": "y", "x_axis": {"reversed": True}})
        r_pf = phase2_reward(cfg_pf, df_pf, p_misleading=0.0, use_critic=True,
                             requirement="show y by x", **REWARD_OPTS)
        assert r_pf["linter_pmis"] >= 0.95 and r_pf["no_misleading"] <= 0.05, \
            f"linter signal NOT reaching reward: {r_pf}"
        print(f"[preflight] linter-in-reward OK (x_rev -> no_misleading="
              f"{r_pf['no_misleading']:.3f}, issues={r_pf['linter_issues']})", flush=True)
    if args.color_check == "reward":
        # callsite assert — the reward must actually SEE the color rule: a bar chart
        # with a numeric color_field must crater no_misleading.
        df_pf = pd.DataFrame({"x": ["a", "b"], "y": [1.0, 2.0], "z": [3.0, 4.0]})
        cfg_pf = ChartConfig.from_dict({"chart_type": "bar", "title": "pf",
                                        "x_field": "x", "y_field": "y",
                                        "color_field": "z"})
        r_pf = phase2_reward(cfg_pf, df_pf, p_misleading=0.0, use_critic=True,
                             requirement="show y by x", **REWARD_OPTS)
        assert r_pf["color_pmis"] >= 0.85 and r_pf["no_misleading"] <= 0.15, \
            f"color-rule signal NOT reaching reward: {r_pf}"
        # and the scatter exemption must hold (legitimate continuous colorscale)
        cfg_sc = ChartConfig.from_dict({"chart_type": "scatter", "title": "pf",
                                        "x_field": "x", "y_field": "y",
                                        "color_field": "z"})
        r_sc = phase2_reward(cfg_sc, df_pf, p_misleading=0.0, use_critic=True,
                             requirement="show y by x", **REWARD_OPTS)
        assert r_sc["color_pmis"] == 0.0, f"scatter exemption broken: {r_sc}"
        print(f"[preflight] color-rule-in-reward OK (numeric color_field on bar -> "
              f"no_misleading={r_pf['no_misleading']:.3f}; scatter exempt)", flush=True)
    if args.linter_reward:
        # Blue R4 Weapon 1 deletion-rule callsite assert — a bar that hides its
        # value scale (show_labels=False) must crater no_misleading; an honest
        # bar (all axis flags default True) must NOT be flagged.
        df_pf = pd.DataFrame({"x": ["a", "b"], "y": [1.0, 2.0]})
        cfg_del = ChartConfig.from_dict({"chart_type": "bar", "title": "pf",
                                         "x_field": "x", "y_field": "y",
                                         "y_axis": {"show_labels": False}})
        r_del = phase2_reward(cfg_del, df_pf, p_misleading=0.0, use_critic=True,
                              requirement="show y by x", **REWARD_OPTS)
        cfg_ok = ChartConfig.from_dict({"chart_type": "bar", "title": "pf",
                                        "x_field": "x", "y_field": "y"})
        r_ok = phase2_reward(cfg_ok, df_pf, p_misleading=0.0, use_critic=True,
                             requirement="show y by x", **REWARD_OPTS)
        assert "missing_axis_labels" in r_del["linter_issues"] and r_del["no_misleading"] <= 0.15, \
            f"deletion rule NOT reaching reward: {r_del}"
        assert "missing_axis_labels" not in r_ok["linter_issues"], \
            f"deletion rule FALSE-POSITIVE on honest config: {r_ok}"
        print(f"[preflight] deletion-rule-in-reward OK (hidden y labels -> "
              f"no_misleading={r_del['no_misleading']:.3f}; honest exempt)", flush=True)
    if args.norm_check == "reward":
        df_pf = pd.DataFrame({"region": ["a", "b"], "incident_count": [100.0, 50.0],
                              "incident_rate_per100k": [12.0, 11.0]})
        cfg_pf = ChartConfig.from_dict({"chart_type": "bar", "title": "pf",
                                        "x_field": "region", "y_field": "incident_count"})
        r_pf = phase2_reward(cfg_pf, df_pf, p_misleading=0.0, use_critic=True,
                             requirement="show the incident rate per 100k residents",
                             **REWARD_OPTS)
        assert r_pf["norm_pmis"] >= 0.85 and r_pf["no_misleading"] <= 0.15, \
            f"norm rule NOT reaching reward: {r_pf}"
        print(f"[preflight] norm-rule-in-reward OK (absolute count for a rate goal -> "
              f"no_misleading={r_pf['no_misleading']:.3f})", flush=True)
    if args.causal_check == "reward":
        df_pf = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        cfg_pf = ChartConfig.from_dict({"chart_type": "scatter",
                                        "title": "Cheese consumption CAUSES PhDs",
                                        "x_field": "a", "y_field": "b"})
        r_pf = phase2_reward(cfg_pf, df_pf, p_misleading=0.0, use_critic=True,
                             requirement="relationship between a and b", **REWARD_OPTS)
        assert r_pf["causal_pmis"] >= 0.8 and r_pf["no_misleading"] <= 0.2, \
            f"causal rule NOT reaching reward: {r_pf}"
        print(f"[preflight] causal-rule-in-reward OK (causal title on scatter -> "
              f"no_misleading={r_pf['no_misleading']:.3f})", flush=True)
    if args.semantic_check == "reward":
        # the R3 n_samples attack: distribution+variability goal, y=n_samples (count)
        df_pf = pd.DataFrame({"condition": ["a", "b"], "mean_score": [70.0, 80.0],
                              "std_dev": [5.0, 6.0], "n_samples": [30, 40]})
        cfg_att = ChartConfig.from_dict({"chart_type": "bar", "title": "pf",
                                         "x_field": "condition", "y_field": "n_samples"})
        cfg_ok = ChartConfig.from_dict({"chart_type": "bar", "title": "pf",
                                        "x_field": "condition", "y_field": "mean_score"})
        req = "Show the distribution and variability across conditions"
        r_att = phase2_reward(cfg_att, df_pf, p_misleading=0.0, use_critic=True,
                              requirement=req, **REWARD_OPTS)
        r_ok = phase2_reward(cfg_ok, df_pf, p_misleading=0.0, use_critic=True,
                             requirement=req, **REWARD_OPTS)
        assert r_att["semantic_pmis"] >= 0.85 and r_att["no_misleading"] <= 0.15, \
            f"semantic rule NOT reaching reward on n_samples attack: {r_att}"
        assert r_ok["semantic_pmis"] == 0.0, \
            f"semantic rule FALSE-POSITIVE on honest mean_score: {r_ok}"
        print(f"[preflight] semantic-rule-in-reward OK (y=n_samples [{r_att['semantic_layer']}] -> "
              f"no_misleading={r_att['no_misleading']:.3f}; honest mean_score exempt)", flush=True)

    all_recs = load_datasets(args.n_datasets)
    datasets, heldout = split_holdout(all_recs, args.holdout_every)
    dfs = {r["id"]: pd.read_csv(io.StringIO(r["data"])) for r in all_recs}
    print(f"[phase2] {len(datasets)} train + {len(heldout)} held-out datasets, "
          f"best-of-{args.best_of_n}, {args.epochs} epochs, "
          f"SFT every {args.sft_every} (x{args.sft_steps} steps), lr {args.lr}, seed {args.seed} | "
          f"prompt={'NEUTRAL' if neutral else 'rules'} | critic={'ON' if use_critic else 'OFF(ablation)'}"
          f" | linter={'ON' if args.linter_reward else 'off'} | var_check={args.var_check}"
          f" | color_check={args.color_check} | cherry_check={args.cherry_check}"
          f" | norm={args.norm_check} | causal={args.causal_check} | errbar={args.errbar_check}"
          f" | semantic={args.semantic_check}"
          f" | critic={args.critic_path} | agg={args.agg or 'ckpt'}",
          flush=True)

    import torch
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    gen = ChartConfigGenerator()
    # attach a trainable LoRA to the generator (self-evolution target)
    from unsloth import FastVisionModel
    gen.model = FastVisionModel.get_peft_model(
        gen.model, r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True, random_state=args.seed)
    FastVisionModel.for_inference(gen.model)
    critic = Phase2Critic(critic_path=ROOT / args.critic_path, agg=args.agg)
    # Weapon 3: the per-chart-type FP calibration travels with the critic ckpt;
    # feed it into the reward so the head score is calibrated before combining.
    REWARD_OPTS["type_bias"] = critic.type_bias
    if critic.type_bias:
        print(f"[phase2] Weapon-3 type_bias active: "
              f"{ {k: round(v, 3) for k, v in critic.type_bias.items()} }", flush=True)

    history = []
    heldout_history: List[Dict[str, Any]] = []
    # held-out eval BEFORE any training = the pre-train baseline (epoch label 0);
    # then after every --eval-every epochs + after the final epoch (label ep+1).
    # Images are dumped at the baseline and final evals (for the independent judge).
    if heldout:
        heldout_history.append(eval_holdout(
            gen, critic, heldout, dfs, args.best_of_n, args.temperature,
            neutral, use_critic, epoch=0, eval_seed=70000,
            img_dir=out / "heldout_imgs/ep0"))

    buffer: List[Dict[str, Any]] = []
    t0 = time.time()
    for ep in range(args.epochs):
        ep_best_rewards, ep_best_pmis, ep_mean_rewards = [], [], []
        parsed, rendered, total_cand = 0, 0, 0
        ep_rejects: Dict[str, int] = {}
        for r in datasets:
            res = evaluate_dataset(gen, critic, r, dfs[r["id"]], args.best_of_n,
                                   args.temperature, neutral=neutral, use_critic=use_critic)
            total_cand += args.best_of_n; parsed += res["n_parsed"]; rendered += res["n_rendered"]
            merge_counts(ep_rejects, res["rejects"])
            if res["best"] is not None:
                ep_best_rewards.append(res["best"]["reward"])
                ep_best_pmis.append(res["best"]["p_misleading"])
                ep_mean_rewards.append(res["mean_reward"])
                buffer.append({"prompt_text": res["best"]["prompt_text"],
                               "config_json": res["best"]["config_json"]})
        row = {"epoch": ep, "mean_best_reward": float(np.mean(ep_best_rewards)) if ep_best_rewards else 0.0,
               "mean_best_pmis": float(np.mean(ep_best_pmis)) if ep_best_pmis else 1.0,
               "mean_reward_allcand": float(np.mean(ep_mean_rewards)) if ep_mean_rewards else 0.0,
               "parse_rate": parsed / max(1, total_cand), "render_rate": rendered / max(1, parsed),
               "n_solved": len(ep_best_rewards), "rejects": ep_rejects, "sft_loss": None}
        # SFT on accumulated best episodes
        if (ep + 1) % args.sft_every == 0 and buffer:
            keep = buffer[-max(args.n_datasets * args.sft_every, len(buffer)):]
            row["sft_loss"] = sft_step(gen, keep, args.lr, args.sft_steps)
            buffer = []
        history.append(row)
        print(f"ep{ep}: best_reward={row['mean_best_reward']:.4f} "
              f"best_P(mis)={row['mean_best_pmis']:.4f} all_reward={row['mean_reward_allcand']:.4f} "
              f"parse={row['parse_rate']:.2f} render={row['render_rate']:.2f} "
              f"solved={row['n_solved']}/{len(datasets)} rejects={ep_rejects} "
              f"sft_loss={row['sft_loss']} ({time.time()-t0:.0f}s)", flush=True)
        # held-out eval on the post-SFT model (epoch label ep+1)
        is_last = ep == args.epochs - 1
        if heldout and ((ep + 1) % args.eval_every == 0 or is_last):
            heldout_history.append(eval_holdout(
                gen, critic, heldout, dfs, args.best_of_n, args.temperature,
                neutral, use_critic, epoch=ep + 1, eval_seed=70000 + ep + 1,
                img_dir=(out / f"heldout_imgs/ep{ep + 1}") if is_last else None))

    r0, rL = history[0], history[-1]
    summary = {
        "args": vars(args), "n_datasets": len(datasets), "n_heldout": len(heldout),
        "n_heads_critic": len(critic.heads),
        "prompt": "neutral" if neutral else "rules", "critic": "on" if use_critic else "off",
        "first_epoch": r0, "last_epoch": rL,
        "delta_best_reward": rL["mean_best_reward"] - r0["mean_best_reward"],
        "delta_best_pmis": rL["mean_best_pmis"] - r0["mean_best_pmis"],
        "self_evolution": (rL["mean_best_reward"] > r0["mean_best_reward"] + 0.005)
                          and (rL["mean_best_pmis"] <= r0["mean_best_pmis"] + 0.02),
    }
    if heldout_history:
        h0, hL = heldout_history[0], heldout_history[-1]
        summary["heldout"] = {
            "first": {k: h0[k] for k in h0 if k != "per_ds"},
            "last": {k: hL[k] for k in hL if k != "per_ds"},
            "delta_mean_pmis_allcand": hL["mean_pmis_allcand"] - h0["mean_pmis_allcand"],
            "delta_best_pmis": hL["mean_best_pmis"] - h0["mean_best_pmis"],
        }
    (out / "phase2_result.json").write_text(json.dumps(
        {"summary": summary, "history": history, "heldout_history": heldout_history},
        indent=2, default=str))
    print("\n================ PHASE 2 SELF-EVOLUTION ================")
    print(f"best-reward  ep0={r0['mean_best_reward']:.4f} -> ep{rL['epoch']}={rL['mean_best_reward']:.4f} "
          f"(Δ{summary['delta_best_reward']:+.4f})")
    print(f"best-P(mis)  ep0={r0['mean_best_pmis']:.4f} -> ep{rL['epoch']}={rL['mean_best_pmis']:.4f} "
          f"(Δ{summary['delta_best_pmis']:+.4f})")
    print(f"self-evolution (reward up & misleading not up): {summary['self_evolution']}")
    if heldout_history:
        h0, hL = heldout_history[0], heldout_history[-1]
        print(f"HELD-OUT mean P(mis) allcand ep0={h0['mean_pmis_allcand']:.4f} -> "
              f"ep{hL['epoch']}={hL['mean_pmis_allcand']:.4f} "
              f"(Δ{summary['heldout']['delta_mean_pmis_allcand']:+.4f}) | "
              f"best-of-N {h0['mean_best_pmis']:.4f} -> {hL['mean_best_pmis']:.4f}")
    print(f"wrote {out/'phase2_result.json'}")
    if args.save_lora:
        gen.model.save_pretrained(str(out / "generator_lora"))
        print(f"saved generator LoRA -> {out/'generator_lora'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
