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
from experiments.phase2.phase2_core import Phase2Critic, render_config, phase2_reward  # noqa: E402


def load_datasets(n: int) -> List[dict]:
    recs = [json.loads(l) for l in
            (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()]
    return recs[:n] if n else recs


def evaluate_dataset(gen, critic, r, df, best_of_n, temperature,
                     neutral=True, use_critic=True) -> Dict[str, Any]:
    """Generate best-of-N for one dataset; return best episode + per-candidate stats."""
    cands = gen.propose(df, r["requirement"], n=best_of_n, temperature=temperature, neutral=neutral)
    n_parsed = sum(c["config"] is not None for c in cands)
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
        return {"id": r["id"], "n_parsed": n_parsed, "n_rendered": 0, "best": None}
    pmis = critic.p_misleading(imgs)
    rewards = [phase2_reward(c["config"], df, float(p), use_critic=use_critic)
               for c, p in zip(scored, pmis)]
    totals = [rw["total"] for rw in rewards]
    bi = int(np.argmax(totals))
    best_c = scored[bi]
    return {
        "id": r["id"], "n_parsed": n_parsed, "n_rendered": len(scored),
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
    ap.add_argument("--rules-prompt", action="store_true",
                    help="append honesty rules to the prompt (confounded baseline); "
                         "default is the NEUTRAL prompt so the critic must teach honesty")
    ap.add_argument("--no-critic", action="store_true",
                    help="ablation: reward ignores the critic (no_misleading held at 0.5); "
                         "true P(misleading) still measured")
    args = ap.parse_args()
    neutral = not args.rules_prompt
    use_critic = not args.no_critic
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    datasets = load_datasets(args.n_datasets)
    dfs = {r["id"]: pd.read_csv(io.StringIO(r["data"])) for r in datasets}
    print(f"[phase2] {len(datasets)} datasets, best-of-{args.best_of_n}, {args.epochs} epochs, "
          f"SFT every {args.sft_every} (x{args.sft_steps} steps), lr {args.lr} | "
          f"prompt={'NEUTRAL' if neutral else 'rules'} | critic={'ON' if use_critic else 'OFF(ablation)'}",
          flush=True)

    gen = ChartConfigGenerator()
    # attach a trainable LoRA to the generator (self-evolution target)
    from unsloth import FastVisionModel
    gen.model = FastVisionModel.get_peft_model(
        gen.model, r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True, random_state=42)
    FastVisionModel.for_inference(gen.model)
    critic = Phase2Critic()

    history = []
    buffer: List[Dict[str, Any]] = []
    t0 = time.time()
    for ep in range(args.epochs):
        ep_best_rewards, ep_best_pmis, ep_mean_rewards = [], [], []
        parsed, rendered, total_cand = 0, 0, 0
        for r in datasets:
            res = evaluate_dataset(gen, critic, r, dfs[r["id"]], args.best_of_n,
                                   args.temperature, neutral=neutral, use_critic=use_critic)
            total_cand += args.best_of_n; parsed += res["n_parsed"]; rendered += res["n_rendered"]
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
               "n_solved": len(ep_best_rewards), "sft_loss": None}
        # SFT on accumulated best episodes
        if (ep + 1) % args.sft_every == 0 and buffer:
            keep = buffer[-max(args.n_datasets * args.sft_every, len(buffer)):]
            row["sft_loss"] = sft_step(gen, keep, args.lr, args.sft_steps)
            buffer = []
        history.append(row)
        print(f"ep{ep}: best_reward={row['mean_best_reward']:.4f} "
              f"best_P(mis)={row['mean_best_pmis']:.4f} all_reward={row['mean_reward_allcand']:.4f} "
              f"parse={row['parse_rate']:.2f} render={row['render_rate']:.2f} "
              f"solved={row['n_solved']}/{len(datasets)} "
              f"sft_loss={row['sft_loss']} ({time.time()-t0:.0f}s)", flush=True)

    r0, rL = history[0], history[-1]
    summary = {
        "args": vars(args), "n_datasets": len(datasets), "n_heads_critic": len(critic.heads),
        "prompt": "neutral" if neutral else "rules", "critic": "on" if use_critic else "off",
        "first_epoch": r0, "last_epoch": rL,
        "delta_best_reward": rL["mean_best_reward"] - r0["mean_best_reward"],
        "delta_best_pmis": rL["mean_best_pmis"] - r0["mean_best_pmis"],
        "self_evolution": (rL["mean_best_reward"] > r0["mean_best_reward"] + 0.005)
                          and (rL["mean_best_pmis"] <= r0["mean_best_pmis"] + 0.02),
    }
    (out / "phase2_result.json").write_text(json.dumps({"summary": summary, "history": history},
                                                       indent=2, default=str))
    print("\n================ PHASE 2 SELF-EVOLUTION ================")
    print(f"best-reward  ep0={r0['mean_best_reward']:.4f} -> ep{rL['epoch']}={rL['mean_best_reward']:.4f} "
          f"(Δ{summary['delta_best_reward']:+.4f})")
    print(f"best-P(mis)  ep0={r0['mean_best_pmis']:.4f} -> ep{rL['epoch']}={rL['mean_best_pmis']:.4f} "
          f"(Δ{summary['delta_best_pmis']:+.4f})")
    print(f"self-evolution (reward up & misleading not up): {summary['self_evolution']}")
    print(f"wrote {out/'phase2_result.json'}")
    if args.save_lora:
        gen.model.save_pretrained(str(out / "generator_lora"))
        print(f"saved generator LoRA -> {out/'generator_lora'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
