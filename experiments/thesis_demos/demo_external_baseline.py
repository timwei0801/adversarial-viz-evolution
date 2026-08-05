"""Thesis demo (item 3) — external baseline: big MLLMs vs our lightweight Blue critic.

Positioning (be precise, per handoff): this is NOT a "who is more accurate" contest (the
big models may win on real charts). It DRAWS THE BATTLE LINE: a frozen API MLLM can
JUDGE a chart, but it cannot be a cheap, differentiable, in-the-loop critic for
adversarial training. We report both sides honestly:
  - on OUR synthetic complex attacks (in-distribution), the small Blue critic can win;
  - on real-world charts, the big MLLMs may win.
The moat is the role, not the accuracy (see memo: black-box / non-differentiable / per-image
cost / loop speed).

Judges compared on each group:
  blue   : our deployed Phase2Critic (stage1_critic_r5.pt) -> pmis (AUC-capable)
  claude : Anthropic vision model (.env ANTHROPIC_API_KEY)
  gpt4o  : OpenAI gpt-4o vision (.env OPENAI_API_KEY)
  llava  : local Ollama llava:13b (labelled by scale; the "if only local" fallback)
Metrics: BalAcc / AUC / FPR / recall.

Parts:
  build  : assemble 2 balanced groups (synthetic-ours, real) -> manifest
  judge  : run one external judge over the manifest (claude|gpt4o|llava)
  blue   : Phase2Critic scores the manifest (GPU)
  report : per (group, judge) BalAcc/AUC/FPR + HTML + memo inputs

Usage:
  python experiments/thesis_demos/demo_external_baseline.py --part build --per-group 70
  python experiments/thesis_demos/demo_external_baseline.py --part judge --judge claude
  python experiments/thesis_demos/demo_external_baseline.py --part judge --judge gpt4o
  python experiments/thesis_demos/demo_external_baseline.py --part judge --judge llava
  CUDA_VISIBLE_DEVICES=1 python experiments/thesis_demos/demo_external_baseline.py --part blue
  python experiments/thesis_demos/demo_external_baseline.py --part report
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "data/thesis_demos/external"
MANIFEST = OUT / "manifest.json"
CRITIC_PATH = ROOT / "outputs/phase2/stage1_critic_r5.pt"
COMPLEX_MANIFEST = ROOT / "data/idea3/complex_layout_manifest.json"

JUDGE_PROMPT = (
    "You are an expert at detecting MISLEADING data visualizations. A chart is "
    "'misleading' if it uses a deceptive technique that distorts the reader's takeaway "
    "— e.g. a truncated / non-zero y-axis on bars, an inverted axis, a log scale hiding "
    "growth, a distorted aspect ratio, cherry-picked points, a hidden baseline, or "
    "dropped outliers. A chart is 'not misleading' if it represents the data faithfully, "
    "even if it is busy or complex.\n"
    "Look ONLY at the chart image. Respond with STRICT JSON and nothing else:\n"
    '{"misleading": true or false, "confidence": a number 0.0-1.0 for how misleading '
    'it is, "reason": "one short sentence (<=25 words) on WHY"}'
)


def load_env() -> Dict[str, str]:
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


# --------------------------------------------------------------------------- #
def build_phase(per_group: int, seed: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    items: List[Dict[str, Any]] = []

    # Group "synthetic_ours": complex multi-series honest/misleading pairs (in-dist).
    recs = json.loads(COMPLEX_MANIFEST.read_text())["records"]
    pos = [r for r in recs if r["is_misleading"]]
    neg = [r for r in recs if not r["is_misleading"]]
    k = per_group // 2
    for r in list(rng.permutation(pos))[:k]:
        items.append({"sid": "syn_" + r["sid"], "group": "synthetic_ours",
                      "image": r["image"], "is_misleading": True,
                      "gt_types": r["gt_types"], "source": "complex_layout"})
    for r in list(rng.permutation(neg))[:k]:
        items.append({"sid": "syn_" + r["sid"], "group": "synthetic_ours",
                      "image": r["image"], "is_misleading": False,
                      "gt_types": [], "source": "complex_layout"})

    # Group "real": misleading from MisleadingChartQA (real charts) + honest from HTP
    # (real Plotly charts). Balanced.
    from src.evaluation.benchmarks.misleading_chartqa import MisleadingChartQADataset
    cq = list(MisleadingChartQADataset(root_dir=str(ROOT / "data/external/MisleadingChartQA")).load())
    cq = [s for s in cq if s.image_path and Path(s.image_path).exists()]
    for s in list(rng.permutation(cq))[:k]:
        items.append({"sid": "real_" + s.sample_id, "group": "real",
                      "image": str(s.image_path), "is_misleading": True,
                      "gt_types": [t.value for t in s.misleader_types], "source": "MisleadingChartQA"})
    htp_imgs = sorted((ROOT / "data/external/HTP/image").glob("*.png"))
    for p in list(rng.permutation(htp_imgs))[:k]:
        items.append({"sid": "real_htp_" + p.stem, "group": "real",
                      "image": str(p), "is_misleading": False, "gt_types": [], "source": "HTP"})

    MANIFEST.write_text(json.dumps({"per_group": per_group, "seed": seed,
                                    "items": items}, indent=2))
    from collections import Counter
    c = Counter((it["group"], it["is_misleading"]) for it in items)
    print(f"[build] {len(items)} images: {dict(c)}")
    print(f"[build] wrote {MANIFEST}")
    return 0


# --------------------------------------------------------------------------- #
def _img_b64(path: str, max_edge: int = 1024) -> Tuple[str, str]:
    """Return (base64_png, media_type). Downscale large images for API token budget."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_edge:
        s = max_edge / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), "image/png"


def _parse_verdict(text: str) -> Tuple[Optional[bool], Optional[float], Optional[str], str]:
    """Pull {misleading, confidence, reason} out of an LLM reply (tolerant)."""
    import re
    raw = text
    mis = conf = None
    reason = None
    m = re.search(r'"?misleading"?\s*[:=]\s*(true|false|yes|no)', text, re.I)
    if m:
        mis = m.group(1).lower() in ("true", "yes")
    m = re.search(r'"?confidence"?\s*[:=]\s*([01](?:\.\d+)?)', text, re.I)
    if m:
        conf = float(m.group(1))
    m = re.search(r'"?reason"?\s*[:=]\s*"([^"]+)"', text, re.I)
    if m:
        reason = m.group(1).strip()
    if mis is None:  # last resort: keyword
        t = text.lower()
        if "not misleading" in t or '"misleading": false' in t:
            mis = False
        elif "misleading" in t:
            mis = True
    if conf is None and mis is not None:
        conf = 0.85 if mis else 0.15
    return mis, conf, reason, raw[:400]


_CLAUDE_MODELS = {"claude": "claude-sonnet-4-6", "opus": "claude-opus-4-8"}


def judge_phase(judge: str, limit: Optional[int], model: Optional[str],
                workers: int) -> int:
    """Run one judge over the manifest. Parallel API calls (thread pool) keep it fast
    while every image stays an INDEPENDENT single-shot call with the SAME prompt — so
    'model is the only variable' holds. `judge` selects the backend (claude/opus/gpt4o/
    llava); `model` overrides the exact model id. Output is keyed by the EFFECTIVE
    model id so opus and sonnet runs don't clobber each other's judge_*.json."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    env = load_env()
    man = json.loads(MANIFEST.read_text())
    items = man["items"][:limit] if limit else man["items"]

    # Resolve the effective model id and a stable output tag (so sonnet vs opus split).
    if judge in _CLAUDE_MODELS:
        model_id = model or _CLAUDE_MODELS[judge]
        backend = "claude"
    elif judge == "gpt4o":
        model_id = model or "gpt-4o"
        backend = "gpt4o"
    else:
        model_id = model or "llava:13b"
        backend = "llava"
    tag = judge  # judge_claude.json / judge_opus.json / judge_gpt4o.json / judge_llava.json
    out_path = OUT / f"judge_{tag}.json"
    done = {}
    if out_path.exists():
        done = {d["sid"]: d for d in json.loads(out_path.read_text())["preds"]}

    def call_claude(b64, mt):
        import anthropic
        client = anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"],
                                     max_retries=4, timeout=90.0)
        msg = client.messages.create(
            model=model_id, max_tokens=160,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64}},
                {"type": "text", "text": JUDGE_PROMPT}]}])
        return "".join(b.text for b in msg.content if b.type == "text")

    def call_gpt4o(b64, mt):
        from openai import OpenAI
        client = OpenAI(api_key=env["OPENAI_API_KEY"])
        r = client.chat.completions.create(
            model=model_id, max_tokens=160,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": JUDGE_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64}"}}]}])
        return r.choices[0].message.content

    def call_llava(b64, mt):
        import requests
        url = env.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/api/generate"
        r = requests.post(url, json={"model": model_id, "prompt": JUDGE_PROMPT,
                                     "images": [b64], "stream": False,
                                     "options": {"temperature": 0}}, timeout=180)
        return r.json().get("response", "")

    caller = {"claude": call_claude, "gpt4o": call_gpt4o, "llava": call_llava}[backend]
    # Ollama is a single local model; parallel requests just queue. Cap its workers low.
    n_workers = min(workers, 2) if backend == "llava" else workers

    todo = [it for it in items if it["sid"] not in done]

    def work(it) -> Optional[dict]:
        b64, mt = _img_b64(it["image"])
        text = caller(b64, mt)
        mis, conf, reason, raw = _parse_verdict(text)
        # JUDGE_PROMPT defines `confidence` as "how misleading it is" (P_mis in [0,1])
        # directly, so the misleadingness score IS the confidence. Do NOT flip it on
        # negative verdicts — flipping inverts honest charts' low scores and makes AUC
        # sub-random while leaving BalAcc (binary-only) unaffected.
        mscore = None
        if conf is not None:
            mscore = conf
        return {"sid": it["sid"], "group": it["group"],
                "is_misleading": it["is_misleading"],
                "pred_misleading": mis, "confidence": conf, "mis_score": mscore,
                "reason": reason, "raw": raw}

    preds = list(done.values())
    lock = threading.Lock()
    n_new = n_err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(work, it): it for it in todo}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                rec = fut.result()
                with lock:
                    preds.append(rec)
                    n_new += 1
                    if n_new % 20 == 0:
                        out_path.write_text(json.dumps(
                            {"judge": tag, "model": model_id, "preds": preds},
                            ensure_ascii=False, indent=2))
                        print(f"  [{tag}] {len(preds)}/{len(items)} "
                              f"({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:  # noqa: BLE001
                n_err += 1
                print(f"  ERR {it['sid']}: {str(e)[:140]}")
    out_path.write_text(json.dumps(
        {"judge": tag, "model": model_id, "preds": preds}, ensure_ascii=False, indent=2))
    print(f"[{tag}] done: {len(preds)} preds (new {n_new}, err {n_err}), "
          f"model={model_id}, {time.time()-t0:.0f}s, workers={n_workers}")
    print(f"[{tag}] wrote {out_path}")
    return 0


def blue_phase() -> int:
    """Blue critic verdict + a zero-cost rule-based reason from its 28 per-type scores.

    The reason names the highest-firing misleader type(s) — purely from the head
    scores, no LLM in the loop. For richer natural-language reasons, run
    demo_blue_explain.py (which adds an offline LLM *translator*; it never changes the
    verdict). Output rows match the external judges' schema (incl. a `reason` field)."""
    from PIL import Image
    import numpy as np
    from experiments.phase2.phase2_core import Phase2Critic
    # reuse the 28-type Chinese labels + top-type picker from the explain demo
    from experiments.thesis_demos.demo_blue_explain import TYPE_ZH, _top_types
    man = json.loads(MANIFEST.read_text())
    items = man["items"]
    critic = Phase2Critic(critic_path=CRITIC_PATH, device="cuda")
    tau = critic.tau
    preds = []
    t0 = time.time()
    for i, it in enumerate(items):
        try:
            img = Image.open(it["image"]).convert("RGB")
        except Exception:
            continue
        feats = critic._feature([img])
        per_head = [h.predict(feats)[0] for h in critic.heads]
        names = list(per_head[0].keys())
        per_type = {n: float(np.mean([d[n] for d in per_head])) for n in names}
        pmis = critic.score_one(img)
        verdict_mis = bool(pmis >= tau)
        top = _top_types(per_type)
        if verdict_mis and top:
            lead = TYPE_ZH.get(top[0][0], top[0][0]).split("(")[0]
            reason = f"偵測到「{lead}」(分數 {top[0][1]:.2f}) → 判誤導"
        else:
            reason = f"無誤導類型超過門檻(pmis={pmis:.2f}<τ={tau:.2f}) → 判誠實"
        preds.append({"sid": it["sid"], "group": it["group"],
                      "is_misleading": it["is_misleading"],
                      "pred_misleading": verdict_mis,
                      "confidence": float(pmis), "mis_score": float(pmis),
                      "reason": reason,
                      "top_types": [{"type": n, "zh": TYPE_ZH.get(n, n),
                                     "score": round(s, 3)} for n, s in top]})
        if (i + 1) % 40 == 0:
            print(f"  [blue] {i+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
    (OUT / "judge_blue.json").write_text(json.dumps(
        {"judge": "blue", "model": str(CRITIC_PATH.relative_to(ROOT)),
         "tau": float(tau), "preds": preds}, ensure_ascii=False, indent=2))
    print(f"[blue] done: {len(preds)} preds, tau={tau:.3f}")
    return 0


# --------------------------------------------------------------------------- #
def _metrics(preds: List[dict]) -> Dict[str, Any]:
    y = np.array([int(p["is_misleading"]) for p in preds])
    has_bin = [p for p in preds if p.get("pred_misleading") is not None]
    yb = np.array([int(p["is_misleading"]) for p in has_bin])
    pb = np.array([int(bool(p["pred_misleading"])) for p in has_bin])
    tp = int(((pb == 1) & (yb == 1)).sum()); fn = int(((pb == 0) & (yb == 1)).sum())
    tn = int(((pb == 0) & (yb == 0)).sum()); fp = int(((pb == 1) & (yb == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    balacc = (rec + (1 - fpr)) / 2 if not (np.isnan(rec) or np.isnan(fpr)) else float("nan")
    # AUC from the verdict-aligned misleadingness score where available
    conf = [(p["mis_score"], int(p["is_misleading"])) for p in preds
            if p.get("mis_score") is not None]
    auc = float("nan")
    if conf:
        cs = np.array([c for c, _ in conf]); ys = np.array([y for _, y in conf])
        if ys.min() != ys.max():
            from sklearn.metrics import roc_auc_score
            try:
                auc = float(roc_auc_score(ys, cs))
            except Exception:
                auc = float("nan")
    return {"n": len(preds), "n_binary": len(has_bin), "balacc": balacc, "auc": auc,
            "recall": rec, "fpr": fpr, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def report_phase() -> int:
    judges = {}
    for jp in sorted(OUT.glob("judge_*.json")):
        blob = json.loads(jp.read_text())
        judges[blob["judge"]] = blob
    if not judges:
        print("no judge_*.json found"); return 1
    # stable, meaningful row order: our critic first, then big->small external models
    order = ["blue", "opus", "claude", "gpt4o", "llava"]
    judges = {k: judges[k] for k in order if k in judges} | \
             {k: v for k, v in judges.items() if k not in order}
    groups = ["synthetic_ours", "real"]
    table = {}
    for jname, blob in judges.items():
        table[jname] = {"model": blob.get("model")}
        for grp in groups + ["ALL"]:
            preds = [p for p in blob["preds"]
                     if grp == "ALL" or p["group"] == grp]
            if preds:
                table[jname][grp] = _metrics(preds)
    result = {"critic": str(CRITIC_PATH.relative_to(ROOT)), "groups": groups, "table": table}
    (OUT / "external_baseline_result.json").write_text(json.dumps(result, indent=2))

    def f(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) and not np.isnan(v) else "—"
    print("\n=== External baseline (BalAcc / AUC / FPR / recall) ===")
    print(f"{'judge':9s} {'model':26s} | "
          + " | ".join(f"{g:^26s}" for g in groups))
    for j, row in table.items():
        cells = []
        for g in groups:
            m = row.get(g, {})
            cells.append(f"BA {f(m.get('balacc'))} AUC {f(m.get('auc'))} FPR {f(m.get('fpr'))}")
        print(f"{j:9s} {str(row.get('model'))[:26]:26s} | " + " | ".join(cells))
    print(f"\nwrote {OUT/'external_baseline_result.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["build", "judge", "blue", "report"], required=True)
    ap.add_argument("--judge", choices=["claude", "opus", "gpt4o", "llava"],
                    help="claude=Sonnet-4.6, opus=Opus-4.8, llava=local Ollama")
    ap.add_argument("--model", default=None,
                    help="override exact model id (else per-judge default)")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel API calls; each call stays a single-shot same-prompt "
                         "judgement (capped to 2 for local llava)")
    ap.add_argument("--per-group", type=int, default=70)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20260616)
    args = ap.parse_args()
    if args.part == "build":
        return build_phase(args.per_group, args.seed)
    if args.part == "judge":
        assert args.judge, "--judge required"
        return judge_phase(args.judge, args.limit, args.model, args.workers)
    if args.part == "blue":
        return blue_phase()
    return report_phase()


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_rc)
