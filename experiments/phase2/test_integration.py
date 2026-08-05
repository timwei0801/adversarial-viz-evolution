"""Phase 2 integration smoke — the riskiest seams, on 2 real datasets:
  (1) generator + critic coexist in one process (GPU memory),
  (2) the LLM emits PARSEABLE ChartConfig JSON,
  (3) configs RENDER to real images,
  (4) the critic scores generated charts + 6-dim reward computes,
  (5) best-of-N picks the highest-reward candidate.
No training. Prints everything so we see parse/render rates and reward signal.
"""
from __future__ import annotations
import io, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.phase2.generator import ChartConfigGenerator  # noqa: E402
from experiments.phase2.phase2_core import Phase2Critic, render_config, phase2_reward  # noqa: E402


def main() -> int:
    recs = [json.loads(l) for l in (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()]
    recs = recs[:2]
    gen = ChartConfigGenerator()
    critic = Phase2Critic()
    N = 4
    for r in recs:
        df = pd.read_csv(io.StringIO(r["data"]))
        print(f"\n===== {r['id']} ({r['domain']}) :: {r['requirement']} =====", flush=True)
        print(f"cols={list(df.columns)} rows={len(df)}", flush=True)
        cands = gen.propose(df, r["requirement"], n=N, temperature=0.9)
        n_parsed = sum(c["config"] is not None for c in cands)
        scored = []
        for i, c in enumerate(cands):
            if c["config"] is None:
                print(f"  cand{i}: PARSE-FAIL raw[:80]={c['raw'][:80]!r}", flush=True)
                continue
            img = render_config(c["config"], df)
            if img is None:
                print(f"  cand{i}: RENDER-FAIL type={c['config'].chart_type} "
                      f"x={c['config'].x_field} y={c['config'].y_field}", flush=True)
                continue
            pmis = critic.score_one(img)
            rw = phase2_reward(c["config"], df, pmis)
            scored.append((rw["total"], pmis, c["config"], rw))
            ymin = c["config"].y_axis.min_value
            print(f"  cand{i}: {c['config'].chart_type:7s} x={c['config'].x_field} "
                  f"y={c['config'].y_field} color={c['config'].color_field} ymin={ymin} "
                  f"| P(mis)={pmis:.3f} reward={rw['total']:.3f} "
                  f"(no_mis={rw['no_misleading']:.2f} fit={rw['chart_type_fit']:.2f} "
                  f"clarity={rw['visual_clarity']:.2f})", flush=True)
        print(f"  -> parsed {n_parsed}/{N}, rendered {len(scored)}/{n_parsed}", flush=True)
        if scored:
            scored.sort(key=lambda t: t[0], reverse=True)
            best = scored[0]
            print(f"  BEST-of-N: {best[2].chart_type} reward={best[0]:.3f} P(mis)={best[1]:.3f}",
                  flush=True)
    print("\nINTEGRATION SMOKE DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
