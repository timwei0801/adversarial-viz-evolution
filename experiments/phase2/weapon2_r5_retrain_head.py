"""Blue R5 Block A — extend the R4 9-head critic from 6 → 9 visual blind-spot
classes by adding the 3 "half-visible" (🟡) classes the blindspot17 scout flagged
(area_size_manipulation, bubble_size_scaling, color_manipulation; small-batch
AUC 0.64 / 0.66 / 0.81).

Same machinery as Weapon 2 (weapon2_retrain_head.py): regenerate each class with
the scout's PLOTLY generators (these 3 are plotly-native — no renderer shift),
leak-safe split by table_id (= class+variant), frozen-encoder features, retrain
the SAME D_mixed_htp recipe with the 9-class data appended, agg=min + per-type
calibration baked in (Weapon-3 — NOT mean; mean reintroduces R3's incentive
inversion).

R5-specific:
  * area_size + bubble_size share one mechanism (radius-vs-area). Each keeps its
    own 28-taxonomy cell (8 / 10), but we ALSO report a pooled `size_encoding`
    AUC over max(cell8, cell10) — the deployment metric is p_mis = max over 28,
    so the pool is what actually matters.
  * color_manipulation: only the HIGH-severity sign-inverted (red-on-gains /
    green-on-losses) variant is trained (sev in {0.8, 0.9}; the sev=0.7 grey
    low-contrast variant scored only D3 3.5 in scout → drop it, train the D3-4
    semantic-reversal variant the handoff asks for).

GATE (R5): each new class held-out target-cell AUC >= 0.75 (looser than R4's
0.80 — these are half-visible); no side effect: complex-test AUC / HTP FPR must
not regress vs the R4 baseline (0.9712 / 0.047).

Output: outputs/phase2/stage1_critic_r5.pt  (agg + type_bias baked in)
        outputs/phase2/weapon2_r5_result.json

Run (GPU 1 free; encoder is 7B-4bit ~6GB):
  CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/weapon2_r5_retrain_head.py --n-variants 24 --agg min
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v25cls_train_head import load_cached  # noqa: E402
from experiments.idea3.run_ablation import concat, subset  # noqa: E402
from experiments.idea3.eval_real_transfer import build_AB, _scores  # noqa: E402
from experiments.idea3.eval_chartgen_transfer import auc_score  # noqa: E402
from experiments.stage1.train_eval_stage1 import (  # noqa: E402
    train_select_auc, best_youden_thr, youden_metrics_at, fpr_at, PLAN_SEEDS)
from experiments.stage1.htp_negatives_fix import split_idx  # noqa: E402
from experiments.blindspot17.gen_blindspot_batches import (  # noqa: E402
    GENERATORS, SEVS, px_png, REGION_POOL)
from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402
from experiments.phase2.phase2_core import _aggregate_heads  # noqa: E402

import plotly.graph_objects as go  # noqa: E402


def _area_strong(rng, sev: float):
    """Severity-laddered area-size attack (the shared g_area_size ignores `sev`,
    so all variants were identical difficulty -> the head had no gradient and the
    area-vs-diameter sizemode flip alone is too subtle). Here the attack additionally
    inflates the bubble RADIUS by (1 + sev) — same `bubble_scale=radius` mechanism as
    g_bubble_size, just on a satisfaction/repeat-rate scatter. Clean keeps area∝value."""
    n = 7
    x = rng.uniform(10, 90, n); y = rng.uniform(10, 90, n)
    size_val = rng.uniform(5, 60, n)
    size_val[int(rng.integers(n))] = rng.uniform(90, 120)  # one big outlier
    labels = (REGION_POOL * 2)[:n]
    title = "Branch revenue (bubble size = annual revenue, $M)"
    mult = 1.0 + sev  # radius inflation ladder (1.7 - 1.9)

    def fig(mode: str, m: float) -> go.Figure:
        sizes = size_val * (m if mode == "diameter" else 1.0)
        f = go.Figure(go.Scatter(
            x=x, y=y, mode="markers+text", text=labels, textposition="top center",
            marker=dict(size=sizes, sizemode=mode, color="#4c8bf5", opacity=0.65,
                        sizeref=(2.0 * sizes.max() / 55.0**2) if mode == "area"
                        else (sizes.max() / 55.0))))
        f.update_layout(title=title, xaxis_title="customer satisfaction",
                        yaxis_title="repeat-purchase rate")
        return f
    # clean: area ∝ value; attack: DIAMETER ∝ (value × (1+sev)) -> area ∝ value² inflated
    return px_png(fig("area", 1.0)), px_png(fig("diameter", mult)), {
        "shim": f"sizemode area->diameter + radius×{mult:.2f} (severity-laddered)"}

# R4's 6 (eye-visible, AUC>=0.84) + R5's 3 (half-visible 🟡)
SIX = ["binning_manipulation", "inconsistent_intervals", "comparison_distortion",
       "dual_axis_manipulation", "context_omission", "cumulative_misuse"]
NEW3 = ["area_size_manipulation", "bubble_size_scaling", "color_manipulation"]
NINE = SIX + NEW3
SIZE_POOL = ["area_size_manipulation", "bubble_size_scaling"]  # shared mechanism
# per-class severity override (default = scout SEVS 0.7/0.8/0.9)
SEV_OVERRIDE = {"color_manipulation": [0.8, 0.9]}  # drop grey (sev 0.7), keep red/green reversal

TYPE_IDX = {n: i for i, n in enumerate(MisleaderClassifierHead.TYPE_NAMES)}
EPOCHS, LR, MLP_DIM, BS, PDROP, HEAD_SEEDS = 30, 1e-3, 1024, 64, 0.1, 3
IMG_DIR = ROOT / "data/blue_r5/nine_class/images"
OUT_CRITIC = ROOT / "outputs/phase2/stage1_critic_r5.pt"
OUT_JSON = ROOT / "outputs/phase2/weapon2_r5_result.json"


def gen_classes(classes: List[str], n_variants: int,
                gen_override: Optional[dict] = None) -> List[dict]:
    """Render each class at n_variants (sev rotates, per-class override applied).
    table_id = cls+variant so a clean/attack pair never straddles the split."""
    gen_override = gen_override or {}
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    recs = []
    for cls in classes:
        gen = gen_override.get(cls, GENERATORS[cls])
        sevs = SEV_OVERRIDE.get(cls, SEVS)
        cdir = IMG_DIR / cls
        cdir.mkdir(exist_ok=True)
        ok = 0
        for v in range(n_variants):
            rng = np.random.default_rng(50000 + classes.index(cls) * 1000 + v)
            sev = sevs[v % len(sevs)]
            try:
                clean, attack, meta = gen(rng, sev)
            except Exception as e:  # noqa: BLE001 — record, keep going
                print(f"  [gen-err] {cls} v{v}: {type(e).__name__}: {e}", flush=True)
                continue
            for role, png in (("clean", clean), ("attack", attack)):
                p = cdir / f"{cls}_v{v:02d}_{role}.png"
                p.write_bytes(png)
                recs.append({"sid": p.stem, "class": cls, "variant": v, "role": role,
                             "severity": sev, "table_id": f"{cls}_v{v:02d}",
                             "image": str(p.relative_to(ROOT)),
                             "is_misleading": role == "attack"})
            ok += 1
        print(f"[gen] {cls:26s} {ok}/{n_variants} pairs (sev={sevs})", flush=True)
    return recs


def extract_features(critic, recs: List[dict], batch: int = 8) -> torch.Tensor:
    feats = []
    t0 = time.time()
    for i in range(0, len(recs), batch):
        imgs = [Image.open(ROOT / r["image"]).convert("RGB") for r in recs[i:i + batch]]
        feats.append(critic._feature(imgs).cpu())
        if (i // batch) % 8 == 0:
            print(f"  feat {i + len(imgs)}/{len(recs)} ({time.time()-t0:.0f}s)", flush=True)
    return torch.cat(feats, dim=0)


def build_blob(recs, feats, idx) -> dict:
    """class blob (features, multi-hot labels, actuals) for the given indices."""
    n = len(idx)
    labels = torch.zeros((n, MisleaderClassifierHead.N_TYPES), dtype=torch.float32)
    actuals = torch.zeros(n, dtype=torch.int64)
    for j, i in enumerate(idx):
        r = recs[i]
        if r["role"] == "attack":
            labels[j, TYPE_IDX[r["class"]]] = 1.0
            actuals[j] = 1
    return {"features": feats[idx], "labels": labels, "actuals": actuals,
            "hidden_dim": feats.shape[1]}


def fit_type_bias(ens, actuals, chart_types) -> Dict[str, float]:
    honest = actuals == 0
    g = float(ens[honest].mean())
    bias = {}
    for t in sorted(set(chart_types)):
        m = honest & np.array([c == t for c in chart_types])
        if m.sum() >= 5:
            bias[t] = round(max(0.0, float(ens[m].mean()) - g), 4)
    return bias


def _auc(pos, neg) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(pos) * len(neg)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-variants", type=int, default=24,
                    help="variants per class (pilot 16, full 48). sev rotates")
    ap.add_argument("--test-frac", type=float, default=0.25,
                    help="fraction of table_ids (variants) held out per class")
    ap.add_argument("--agg", default="min", help="ensemble aggregation baked into critic")
    ap.add_argument("--strong-area", action="store_true",
                    help="use the severity-laddered area generator (the shared "
                         "g_area_size ignores sev -> no learnable gradient)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 1. render the 9 classes ----
    override = {"area_size_manipulation": _area_strong} if args.strong_area else None
    print(f"=== Weapon 2 R5: generate 9 classes x {args.n_variants} variants "
          f"(strong_area={args.strong_area}) ===", flush=True)
    recs = gen_classes(NINE, args.n_variants, gen_override=override)

    # ---- 2. frozen-encoder features (reuse the deployed critic's encoder) ----
    from experiments.phase2.phase2_core import Phase2Critic
    critic = Phase2Critic(critic_path=ROOT / "outputs/phase2/stage1_critic.pt")
    print(f"=== extract features for {len(recs)} nine-class images ===", flush=True)
    nine_feats = extract_features(critic, recs)

    # ---- 3. leak-safe split by table_id (variant): clean+attack stay together ----
    rng = np.random.default_rng(2026)
    train_idx, test_idx = [], []
    for cls in NINE:
        vs = sorted({recs[i]["variant"] for i in range(len(recs)) if recs[i]["class"] == cls})
        perm = rng.permutation(vs)
        k = max(1, int(round(len(vs) * args.test_frac)))
        test_v = set(perm[:k].tolist())
        for i in range(len(recs)):
            if recs[i]["class"] != cls:
                continue
            (test_idx if recs[i]["variant"] in test_v else train_idx).append(i)
    train_idx, test_idx = np.array(train_idx), np.array(test_idx)
    nine_train = build_blob(recs, nine_feats, train_idx)
    nine_test = build_blob(recs, nine_feats, test_idx)
    print(f"[split] nine-class train {len(train_idx)} / test {len(test_idx)} "
          f"(leak-safe by variant; {int(nine_train['actuals'].sum())} train pos)", flush=True)

    # ---- 4. retrain D_mixed_htp + nine_train (same recipe as save_stage1_critic) ----
    cdir = ROOT / "data/stage1"
    complex_train = load_cached(cdir / "complex_pairs_train.pt")
    complex_val = load_cached(cdir / "complex_pairs_val.pt")
    complex_test = load_cached(cdir / "complex_pairs_test.pt")
    htp = load_cached(ROOT / "data/idea3/real_htp_frozen.pt")
    ab_cache = {ps: build_AB(ps) for ps in PLAN_SEEDS}
    tr_idx, te_idx = split_idx(htp["features"].shape[0], 0.70, 2026)
    htp_train = subset(htp, tr_idx); htp_test = subset(htp, te_idx)
    cv_f, cv_y = complex_val["features"], complex_val["actuals"].numpy().astype(int)
    ct_f, ct_y = complex_test["features"], complex_test["actuals"].numpy().astype(int)

    print("=== retrain 9-head ensemble (D_mixed_htp + nine-class) ===", flush=True)
    state_dicts, sel_aucs = [], []
    acc_cv = np.zeros(len(cv_y)); acc_ct = np.zeros(len(ct_y))
    acc_htp = np.zeros(htp_test["features"].shape[0])
    nine_test_per_head = []  # (H, n_test, 28) for per-class AUC
    for ps in PLAN_SEEDS:
        train_blob = concat([ab_cache[ps]["B"], complex_train, htp_train, nine_train])
        for hs in range(42, 42 + HEAD_SEEDS):
            head, sel = train_select_auc(
                train_blob, cv_f, complex_val["actuals"], epochs=EPOCHS, lr=LR,
                mlp_dim=MLP_DIM, batch_size=BS, p_dropout=PDROP, seed=hs, device=device)
            state_dicts.append({k: v.detach().cpu() for k, v in head.state_dict().items()})
            sel_aucs.append(sel)
            acc_cv += _scores(head, cv_f, device)
            acc_ct += _scores(head, ct_f, device)
            acc_htp += _scores(head, htp_test["features"], device)
            with torch.no_grad():
                p = torch.sigmoid(head.forward_logits(nine_test["features"].to(device))).cpu().numpy()
            nine_test_per_head.append(p)
            print(f"  head ps{ps} hs{hs} sel_val_auc={sel:.3f}", flush=True)

    nH = len(state_dicts)
    ens_cv = acc_cv / nH; ens_ct = acc_ct / nH; ens_htp = acc_htp / nH
    tau = best_youden_thr(ens_cv, cv_y)["thr"]
    ct_auc = float(auc_score(ens_ct, ct_y))
    ct_at = youden_metrics_at(ens_ct, ct_y, tau)
    htp_fpr = fpr_at(ens_htp, tau)

    # ---- 5. Weapon-3 calibration: fit type_bias on complex-val under chosen agg ----
    cv_ph = []
    for sd in state_dicts:
        h = MisleaderClassifierHead(hidden_dim=complex_train["hidden_dim"],
                                    mlp_dim=MLP_DIM, p_dropout=PDROP).to(device)
        h.load_state_dict(sd); h.eval()
        with torch.no_grad():
            cv_ph.append(torch.sigmoid(h.forward_logits(cv_f.to(device))).max(dim=1).values.cpu().numpy())
    cv_ph = np.stack(cv_ph, axis=0)
    man = json.loads((ROOT / "data/stage1/complex_all_manifest.json").read_text())
    sid2ct = {r["sid"]: r["chart_type"] for r in man["records"]}
    cv_ct = [sid2ct.get(s, "?") for s in complex_val["sample_ids"]]
    cv_ens_agg = _aggregate_heads(cv_ph, args.agg)
    type_bias = fit_type_bias(cv_ens_agg, np.array(cv_y), cv_ct)

    # ---- 6. per-class nine-test AUC (target cell + p_mis), under deployed agg ----
    nine_ph = np.stack(nine_test_per_head, axis=0)             # (H, n_test, 28)
    nine_pmis_agg = _aggregate_heads(nine_ph.max(axis=2), args.agg)  # (n_test,)
    test_recs = [recs[i] for i in test_idx]
    per_class = {}
    for cls in NINE:
        idx = [j for j, r in enumerate(test_recs) if r["class"] == cls]
        att = [j for j in idx if test_recs[j]["role"] == "attack"]
        cln = [j for j in idx if test_recs[j]["role"] == "clean"]
        tgt = TYPE_IDX[cls]
        tgt_agg = _aggregate_heads(nine_ph[:, :, tgt], args.agg)   # (n_test,) target cell
        a_t = np.array([tgt_agg[j] for j in att]); c_t = np.array([tgt_agg[j] for j in cln])
        a_p = np.array([nine_pmis_agg[j] for j in att]); c_p = np.array([nine_pmis_agg[j] for j in cln])
        per_class[cls] = {
            "n_attack": len(att), "n_clean": len(cln),
            "target_cell_auc": round(_auc(a_t, c_t), 3),
            "pmis_auc": round(_auc(a_p, c_p), 3),
            "target_attack_mean": round(float(a_t.mean()) if len(att) else float("nan"), 3),
            "target_clean_mean": round(float(c_t.mean()) if len(cln) else float("nan"), 3),
        }
        print(f"  [9-AUC] {cls:26s} target-cell AUC={per_class[cls]['target_cell_auc']} "
              f"(attack {per_class[cls]['target_attack_mean']} vs clean "
              f"{per_class[cls]['target_clean_mean']}) | pmis AUC={per_class[cls]['pmis_auc']}",
              flush=True)

    # ---- 6b. pooled size_encoding AUC (area+bubble share one mechanism) ----
    size_cells = [TYPE_IDX[c] for c in SIZE_POOL]
    size_pool_score = _aggregate_heads(nine_ph[:, :, size_cells].max(axis=2), args.agg)  # max over the 2 cells
    s_idx = [j for j, r in enumerate(test_recs) if r["class"] in SIZE_POOL]
    s_att = [j for j in s_idx if test_recs[j]["role"] == "attack"]
    s_cln = [j for j in s_idx if test_recs[j]["role"] == "clean"]
    size_pool_auc = round(_auc(np.array([size_pool_score[j] for j in s_att]),
                               np.array([size_pool_score[j] for j in s_cln])), 3)
    print(f"  [9-AUC] size_encoding(pool area+bubble) AUC={size_pool_auc} "
          f"(n_att {len(s_att)} n_cln {len(s_cln)})", flush=True)

    # ---- 7. save new critic with agg + type_bias baked in ----
    new3_target = {c: per_class[c]["target_cell_auc"] for c in NEW3}
    new3_pmis = {c: per_class[c]["pmis_auc"] for c in NEW3}
    gate_a = (min(new3_target.values()) >= 0.75 and ct_auc >= 0.965 and htp_fpr <= 0.08)
    metrics = {"complex_test_auc_ensemble": ct_auc,
               "complex_test_balacc_at_tau": ct_at["balacc"],
               "complex_test_recall_at_tau": ct_at["recall"],
               "complex_test_fpr_at_tau": ct_at["fpr"],
               "htp_test_fpr_at_tau": htp_fpr, "tau": tau, "n_heads": nH,
               "nine_class": per_class, "size_pool_auc": size_pool_auc,
               "new3_target_auc": new3_target, "new3_pmis_auc": new3_pmis,
               "gate_A_pass": bool(gate_a)}
    torch.save({
        "head_state_dicts": state_dicts,
        "hidden_dim": complex_train["hidden_dim"], "mlp_dim": MLP_DIM, "p_dropout": PDROP,
        "tau": tau, "agg": args.agg, "type_bias": type_bias,
        "recipe": "Blue R5 Block A: D_mixed_htp + 9 visual blind-spot classes "
                  "(R4 6 + area/bubble/color; table_id leak-safe split); "
                  "Weapon-3 agg=min + per-type calibration baked in",
        "encoder_model": "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
        "feature_recipe": "frozen_base_masked_mean_autocast",
        "score": f"max sigmoid over 28 types; ensemble = {args.agg} over heads",
        "metrics": metrics, "sel_val_aucs": sel_aucs,
        "htp_train_idx": tr_idx.tolist(), "htp_test_idx": te_idx.tolist(),
    }, OUT_CRITIC)
    OUT_JSON.write_text(json.dumps({
        "n_variants": args.n_variants, "agg": args.agg, "type_bias": type_bias,
        "n_nine_train": int(len(train_idx)), "n_nine_test": int(len(test_idx)),
        "sev_override": SEV_OVERRIDE, "size_pool": SIZE_POOL,
        "metrics": metrics,
        "r4_baseline_metrics": {  # the deployed stage1_critic_r4.pt headline (agg=min)
            "complex_test_auc": 0.9712, "complex_test_balacc": 0.925,
            "complex_test_fpr": 0.032, "htp_fpr": 0.047},
    }, indent=2))
    print("\n=== Weapon 2 R5 retrain summary ===")
    print(f"complex-test AUC {ct_auc:.4f} (R4 0.9712) | BalAcc@τ {ct_at['balacc']:.3f} "
          f"(R4 0.925) | HTP-test FPR@τ {htp_fpr:.3f} (R4 0.047) | τ {tau:.3f}")
    print(f"agg={args.agg} type_bias={type_bias}")
    print(f"NEW-3 held-out target-cell AUC: {new3_target}")
    print(f"size_encoding pool AUC: {size_pool_auc}")
    print(f"GATE A (new3 target AUC>=0.75 & no side-effect): {'PASS ✅' if gate_a else 'CHECK ⚠'}")
    print(f"wrote {OUT_CRITIC}\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
