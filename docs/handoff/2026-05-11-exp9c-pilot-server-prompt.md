# exp9c Pilot — Server Prompt (2026-05-11)

## Background

v9b pilot (commit `ac7aa20`) verified the fixed-baseline architecture works
(|IA_adv| 0.177, 35× v9a-fix, no drift across 5 epochs). But advantage
stayed **systematically negative** (mean −0.22) → Red got penalised every
episode → reward collapsed to 0.20 by ep4.

**Diagnosis**: I used v8d's FINAL `red_reward` mean as baseline (range
0.41–0.48), but v9b's advantage compares against the BASE reward (4-dim
sum BEFORE input_aware), which is structurally scaled by 0.7. Unit mismatch.

**v9c fix**: baselines = v8d_per_input × 0.7. New range 0.293–0.367.

| input | v9b baseline | v9c baseline |
|---|---|---|
| line | 0.410 | **0.293** |
| histogram | 0.407 | **0.313** |
| bar | 0.415 | **0.317** |
| scatter | 0.483 | **0.367** |

Code unchanged. Only yaml values. 30 unit tests still pass.

## Expected behavior (vs v9b)

Using v9a-fix's actual reward trajectory as simulation:
- **ep0** (base ~0.76): advantage +0.30 (positive — Red is strong, encourage)
- **ep4** (base ~0.33): advantage +0.01 (~zero — matching baseline)
- **ep10** (base ~0.29): advantage −0.03 (mildly negative)
- **ep20** (base ~0.30): advantage −0.02 (mildly negative)

**This is bidirectional**, unlike v9b's constant −0.22.

## Workflow

5-epoch pilot, report verdict, **STOP**. Do NOT auto-launch 30-epoch full.

## Decision criteria @ ep4

- **PASS**: η²(input) ≥ 0.10 AND red_reward_avg ≥ 0.30 AND combo_top1 ≤ 0.45 AND IA_adv signal is **bidirectional** (not consistently negative)
- **PARTIAL**: 2 of 4 met
- **FAIL**: η² < 0.05 OR reward < 0.20 OR top1 > 0.55 OR IA_adv consistently single-sign

The NEW criterion vs v9b prompt: IA_adv should NOT be consistently negative.
Check: across ep1-4, IA_adv should have both positive and negative epochs,
OR mean(IA_adv) absolute value < 0.10 (vs v9b's 0.22).

## ep0 sanity gate (mandatory, ~15min)

- η²(input) > 0.05 (mechanism firing)
- ep0 IA_adv likely still 0 (warmup phase, weight=0) — that's OK
- Check ep1 IA_adv when first available: should be **closer to 0** than v9b's −0.22

If ep1 IA_adv is again < −0.15 → STOP, baseline still too high.

---

## Step 1: Pull latest code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -3
```

Expected HEAD:
```
6c95732 fix: exp9c — corrected fixed baselines (matched-unit form)
ac7aa20 data: exp9b 5-epoch pilot — fixed per-input baselines [PARTIAL]
31daa52 feat: exp9b — fixed per-input baselines (postmortem fix for v9a-fix)
```

Verify v9c yaml is correct:
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python

$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp9c_fixed_baseline_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.red_input_aware_use_fixed_baseline is True
assert tc.red_input_aware_fixed_baselines['line'] == 0.293, f'BAD line: {tc.red_input_aware_fixed_baselines[\"line\"]}'
assert tc.red_input_aware_fixed_baselines['scatter'] == 0.367, f'BAD scatter: {tc.red_input_aware_fixed_baselines[\"scatter\"]}'
assert max(tc.red_input_aware_fixed_baselines.values()) < 0.40, 'v9c baselines should all be < 0.40'
print('OK: v9c config wired correctly')
print('baselines:', dict(tc.red_input_aware_fixed_baselines))
"
```

## Step 2: Smoke test
```bash
$PY -m pytest tests/training/test_input_aware_reward.py 2>&1 | tail -3
# Expected: 30 passed
```

## Step 3: Pre-flight (architecture-aware version, same as v9a/v9b)
```bash
# Clean restart of vLLM
VLLM_PID=$(ps -ef | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | head -1)
if [ -n "$VLLM_PID" ]; then
    echo "Stopping vLLM PID $VLLM_PID..."
    kill -TERM $VLLM_PID
    sleep 10
    ps -p $VLLM_PID 2>/dev/null && kill -9 $VLLM_PID
fi
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU 1 free after vLLM stop: ${free_mb} MB (expect ~47000)"
```

## Step 4: Launch
```bash
mkdir -p logs/exp9c_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp9c_fixed_baseline_pilot.yaml \
    --seed 42 \
    > logs/exp9c_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp9c_pilot/seed42_${TS}.log"
```

Expected duration: ~3 hours.

## Step 5: 🚨 ep1 BASELINE-DIRECTION GATE (NEW, critical)

After ~30 minutes (let ep0 + ep1 finish):

```bash
$PY << 'EOF'
import json, glob
files = sorted(glob.glob('experiments/results/exp9c_fixed_baseline_pilot_seed42_*.json'))
if not files:
    print('No results JSON yet — wait')
    exit()
d = json.load(open(files[-1]))
r = d.get('results', {})
if len(r.get('eta2_input', [])) < 2:
    print(f'Only {len(r.get("eta2_input", []))} epochs done — wait')
    exit()

eta = r['eta2_input'][1]
ia = r['red_reward_input_aware'][1]
rew = r['red_reward_avg'][1]

print(f'ep1: eta2={eta:.4f}, IA_adv={ia:+.4f}, reward={rew:.3f}')
print()

# Key check: is IA_adv direction correct (not constant negative like v9b)?
if ia < -0.15:
    print('🚨 ep1 IA_adv < -0.15 — baseline STILL too high, same v9b failure mode')
    print('   Kill the run, baselines need further downward correction')
elif ia > 0.15:
    print('✅ ep1 IA_adv > +0.15 — Red beating v8d baseline, healthy signal')
elif abs(ia) < 0.10:
    print('✅ ep1 IA_adv near 0 — Red matching v8d baseline, healthy signal')
else:
    print(f'⚠️ ep1 IA_adv = {ia:+.3f} — borderline, monitor next 2 epochs')
EOF
```

If 🚨 → kill the run:
```bash
ps -ef | grep exp7_vl7b_adversarial | grep -v grep
kill -TERM <PID>
```

## Step 6: Mid-run monitoring (~30 min intervals)

```bash
$PY -c "
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9c_fixed_baseline_pilot_seed42_*.json'))
if files:
    d = json.load(open(files[-1]))
    r = d['results']
    n = len(r['epochs'])
    print(f'{n}/5 epochs done')
    for i in range(n):
        ia = r['red_reward_input_aware'][i]
        ia_str = f'+{ia:.4f}' if ia >= 0 else f'{ia:.4f}'
        print(f'  ep{i}: top1={r[\"combo_top1_share\"][i]:.3f}, '
              f'eta2={r[\"eta2_input\"][i]:.3f}, '
              f'IA_adv={ia_str}, '
              f'reward={r[\"red_reward_avg\"][i]:.3f}')
    # v9b signature check
    if n >= 4:
        ias = r['red_reward_input_aware'][1:n]
        all_neg = all(x < -0.10 for x in ias)
        if all_neg:
            print('⚠️ All IA_adv strongly negative — v9b failure mode regressed!')
"
```

## Step 7: Stop conditions

| Symptom | Action |
|---------|--------|
| ep1 IA_adv < −0.15 | STOP (baselines still wrong direction) |
| ep2+ all IA_adv < −0.10 | STOP (signal direction wrong) |
| Any reward_avg < 0.15 | STOP (reward collapse) |
| ep2+ combo_top1 > 0.65 | STOP (attractor monopoly) |
| Traceback / OOM | STOP, paste stderr |

## Step 8: Final report

```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9c_fixed_baseline_pilot_seed42_*.json'))
f = files[-1]
d = json.load(open(f))
r = d['results']

print(f"Duration: {d['duration_hours']:.2f}h")
print(f"Commit: 6c95732 (v9c corrected baselines)")
print()
print(f"{'ep':>3} {'top1':>6} {'eta2':>7} {'IA_adv':>9} {'reward':>7} {'WR':>5}")
for i in range(len(r['epochs'])):
    ia = r['red_reward_input_aware'][i]
    ia_str = f"+{ia:.4f}" if ia >= 0 else f"{ia:.4f}"
    print(f"{i:>3} {r['combo_top1_share'][i]:>6.3f} "
          f"{r['eta2_input'][i]:>7.4f} {ia_str:>9} "
          f"{r['red_reward_avg'][i]:>7.3f} {r['red_win_rate'][i]:>5.3f}")

ias_post_warmup = r['red_reward_input_aware'][1:5]
ia_mean = statistics.mean(ias_post_warmup)
ia_abs_mean = statistics.mean([abs(x) for x in ias_post_warmup])
positive_count = sum(1 for x in ias_post_warmup if x > 0)
negative_count = sum(1 for x in ias_post_warmup if x < 0)
bidirectional = positive_count >= 1 and negative_count >= 1
near_zero = abs(ia_mean) < 0.10

print()
print('=== v9c vs v9b vs v9a-fix @ ep4 ===')
print(f"            v9c     v9b      v9a-fix")
print(f"top1:       {r['combo_top1_share'][4]:.3f}   0.524    0.421")
print(f"eta²:       {r['eta2_input'][4]:.3f}   0.191    0.195")
print(f"IA_adv:     {r['red_reward_input_aware'][4]:+.4f}   -0.228   +0.008")
print(f"reward:     {r['red_reward_avg'][4]:.3f}   0.197    0.328")
print()
print(f"IA signal analysis (ep1-4):")
print(f"  mean:        {ia_mean:+.4f}  (v9b: -0.221)")
print(f"  |mean|:      {ia_abs_mean:.4f}")
print(f"  pos epochs:  {positive_count}/4  (v9b: 0/4)")
print(f"  neg epochs:  {negative_count}/4  (v9b: 4/4)")
print(f"  bidirectional: {'✅' if bidirectional else '❌'}")

eta_ok = r['eta2_input'][4] >= 0.10
rew_ok = r['red_reward_avg'][4] >= 0.30
top_ok = r['combo_top1_share'][4] <= 0.45
ia_ok = bidirectional or near_zero

n_pass = sum([eta_ok, rew_ok, top_ok, ia_ok])
print()
print(f"Criteria met: {n_pass}/4")
print(f"  η² ≥ 0.10:                 {'✅' if eta_ok else '❌'}")
print(f"  reward ≥ 0.30:             {'✅' if rew_ok else '❌'}")
print(f"  top1 ≤ 0.45:               {'✅' if top_ok else '❌'}")
print(f"  IA bidirectional/near-0:   {'✅' if ia_ok else '❌'}")

if n_pass == 4:
    print("\nVERDICT: ✅ PASS — recommend 30-epoch full run")
elif n_pass >= 2:
    print("\nVERDICT: ⚠️ PARTIAL — user decides next step")
else:
    print("\nVERDICT: ❌ FAIL — escalate")
EOF
```

## Step 9: Sync back

```bash
git add experiments/results/exp9c_fixed_baseline_pilot_seed42_*.json
git commit -m "data: exp9c 5-epoch pilot — corrected fixed baselines

Commit 6c95732 (v9c, baselines = v8d_mean × 0.7)

ep4 metrics (vs v9b → v9a-fix):
  top1:    <fill> (v9b 0.524, v9a-fix 0.421)
  eta²:    <fill> (v9b 0.191, v9a-fix 0.195)
  IA_adv:  <fill> (v9b -0.228, v9a-fix +0.008)
  reward:  <fill> (v9b 0.197, v9a-fix 0.328)

IA_adv direction analysis (ep1-4):
  bidirectional: <yes/no>
  mean: <fill>

Criteria met: <N>/4

Verdict: <PASS / PARTIAL / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial

cd $(dirname logs/exp9c_pilot)
tar czf /tmp/exp9c_pilot_seed42_episodes.tar.gz exp9c_pilot/
echo "Tarball: /tmp/exp9c_pilot_seed42_episodes.tar.gz"
```

Report to mac:
1. Duration
2. ep4 four metrics (top1 / η² / IA_adv / reward)
3. IA_adv direction (bidirectional? mean?)
4. Verdict
5. Tarball path

## Don't
- ❌ Don't auto-launch 30-epoch full
- ❌ Don't override the ep1 baseline-direction gate
- ❌ Don't tune mid-pilot
