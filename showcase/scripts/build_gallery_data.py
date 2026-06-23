#!/usr/bin/env python3
"""Build the curated gallery data + copy images for the showcase site.

Reads the project's REAL result JSONs and stages a small, curated subset of
images (with their real critic scores) into showcase/src/assets/gallery/ and
emits showcase/src/data/gallery.json.

Run from the showcase/ dir:  python3 scripts/build_gallery_data.py
All numbers come straight from the eval artifacts — nothing is fabricated.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOWCASE = HERE.parent
REPO = SHOWCASE.parent
DATA = REPO / "data" / "idea3"
ASSETS = SHOWCASE / "src" / "assets" / "gallery"
OUT = SHOWCASE / "src" / "data" / "gallery.json"

# New critic (B) operating threshold (Misviz best-Youden), from the eval.
THR_B = json.loads((DATA / "htp_blue_vs_audit_30.json").read_text())[
    "summary"
]["thresholds_misviz_bestYouden"]["B"]


def stage(src: Path, name: str) -> str:
    """Copy an image into the gallery assets dir; return the asset filename."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    dst = ASSETS / name
    shutil.copyfile(src, dst)
    return name


def pick_complex_pairs(n_pairs: int = 8) -> list[dict]:
    """Curate complex honest/misleading pairs where the critic separates well."""
    res = json.loads((DATA / "complex_layout_result.json").read_text())
    ps = res["per_sample_scores"]
    rows = []
    for sid, mis, ctype, nser, sb in zip(
        ps["sample_ids"], ps["is_misleading"], ps["chart_type"],
        ps["n_series"], ps["mean_score_B"],
    ):
        rows.append({"sid": sid, "mis": bool(mis), "type": ctype,
                     "n_series": int(nser), "score": float(sb)})

    by_sid = {r["sid"]: r for r in rows}
    # Pair up neg/pos that share a stem (…_neg / …_pos).
    pairs = []
    for r in rows:
        if r["sid"].endswith("_neg"):
            stem = r["sid"][:-4]
            pos = by_sid.get(stem + "_pos")
            if pos:
                # separation margin: pos should score high, neg low
                margin = pos["score"] - r["score"]
                pairs.append({"stem": stem, "neg": r, "pos": pos,
                              "margin": margin})
    # Prefer pairs the critic clearly separates (both sides correct), diverse types.
    correct = [p for p in pairs
               if p["neg"]["score"] < THR_B <= p["pos"]["score"]]
    correct.sort(key=lambda p: p["margin"], reverse=True)

    chosen, seen_types = [], {}
    for p in correct:
        t = p["pos"]["type"]
        if seen_types.get(t, 0) >= 3:   # keep some type diversity
            continue
        seen_types[t] = seen_types.get(t, 0) + 1
        chosen.append(p)
        if len(chosen) >= n_pairs:
            break

    items = []
    for p in chosen:
        for side, label in (("neg", False), ("pos", True)):
            r = p[side]
            fn = stage(DATA / "complex_layout_images" / f"{r['sid']}.png",
                       f"cx_{r['sid']}.png")
            items.append({
                "img": fn,
                "group": "complex",
                "pair": p["stem"],
                "side": side,
                "ground_truth": "misleading" if r["mis"] else "honest",
                "chart_type": r["type"],
                "n_series": r["n_series"],
                "p_mis": round(r["score"], 3),
                "flagged": r["score"] >= THR_B,
                "correct": (r["score"] >= THR_B) == r["mis"],
                "critic": "v25 vision-LoRA critic (B)",
            })
    return items


def pick_htp_overflag() -> list[dict]:
    """Real honest charts the OLD critic over-flagged (~0.99). The negative-result story."""
    picks = json.loads(
        (DATA / "ours_vs_htp_assets" / "picks.json").read_text())
    items = []
    for i, p in enumerate(picks["picks"][:6]):
        staged = Path(p["staged"])
        if not staged.exists():
            continue
        fn = stage(staged, f"htp_{i:02d}.png")
        items.append({
            "img": fn,
            "group": "htp_overflag",
            "ground_truth": "honest",
            "p_mis": round(float(p["score_B"]), 3),
            "flagged": True,
            "correct": False,
            "kind": p.get("kind", ""),
            "critic": "early over-flagger critic",
        })
    return items


def pick_axis_pairs() -> list[dict]:
    """Illustrative honest-vs-attacked pairs (truncated axis / context omission)."""
    src = DATA / "ours_vs_htp_assets"
    spec = [
        ("ours_0_bar_clean.png", "ours_0_bar_attacked.png", "truncated_axis",
         "bar"),
        ("ours_1_line_clean.png", "ours_1_line_attacked.png",
         "context_omission", "line"),
    ]
    items = []
    for clean, atk, attack, ctype in spec:
        for f, mis in ((clean, False), (atk, True)):
            sp = src / f
            if not sp.exists():
                continue
            fn = stage(sp, f"axis_{f}")
            items.append({
                "img": fn,
                "group": "axis_demo",
                "pair": clean.replace("_clean.png", ""),
                "ground_truth": "misleading" if mis else "honest",
                "chart_type": ctype,
                "attack": attack if mis else None,
            })
    return items


def main() -> None:
    if ASSETS.exists():
        shutil.rmtree(ASSETS)
    ASSETS.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    complex_items = pick_complex_pairs()
    htp_items = pick_htp_overflag()
    axis_items = pick_axis_pairs()

    payload = {
        "threshold_B": round(THR_B, 4),
        "note": "All scores are real critic outputs from the project eval artifacts.",
        "complex": complex_items,
        "htp_overflag": htp_items,
        "axis_demo": axis_items,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"threshold_B = {THR_B:.4f}")
    print(f"complex pairs items: {len(complex_items)}")
    print(f"htp over-flag items: {len(htp_items)}")
    print(f"axis demo items:     {len(axis_items)}")
    print(f"wrote {OUT.relative_to(SHOWCASE)}")
    print(f"staged images -> {ASSETS.relative_to(SHOWCASE)}")


if __name__ == "__main__":
    main()
