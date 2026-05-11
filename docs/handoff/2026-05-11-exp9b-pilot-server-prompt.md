# exp9b Pilot — Server Prompt (2026-05-11)

## Background

v9a-fix 30-epoch full (seed 42, 2026-05-11, commit `9069d22`) verified
the input-aware mechanism conceptually but Red lost to v8d on ep14-29:

| metric | v9a-fix | v8d | note |
|---|---|---|---|
| η²(input) mean | 0.131 | 0.013 | ✅ mechanism works |
| ep14-22 top1 mean | 0.533 | 0.472 | ❌ +13% worse |
| ep23-29 top1 mean | 0.541 | 0.488 | ❌ +11% worse |
| IA_adv mean | +0.003 | n/a | signal self-cancelled |

Postmortem: rolling baseline drifts with Red's behaviour, so advantage
collapses to ~0 (mean +0.003).

**v9b fix**: replace rolling with FIXED per-input baselines pre-measured
from v8d (§4.5 diagnostic). Advantage = current_reward - constant.
mac-side integration test verified advantage stays CONSTANT across 100
consecutive episodes (no drift).

## Workflow (user direction 2026-05-11)

Run 5-epoch pilot, report verdict, STOP. Do NOT auto-launch 30-epoch full.
User reviews and decides next step.

## Decision criteria

- **PASS**: ep4 η²(input) ≥ 0.10 AND red_reward_avg ≥ 0.30 AND combo_top1 ≤ 0.45 AND IA_adv mean (|.|) > 0.02 → schedule 30-epoch full
- **PARTIAL**: 2 of 4 criteria met → discuss A3 (add anti-monopoly) or weight tuning
- **FAIL**: η² < 0.05 OR reward < 0.20 OR top1 > 0.55 → A1 mechanism insufficient, escalate

The IA_adv magnitude criterion is NEW (v9b-specific): it directly tests
whether the fixed-baseline fix kept the advantage signal alive.

## ep0 sanity gate (mandatory, ~14min in)

- **η²(input) > 0.05**: mechanism firing (Bug 1 still fixed)
- **IA_adv non-zero**: fixed baseline working (NEW check)

If either fails → kill the run, no point burning 3h.

---

## Step 1: Pull latest code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -3
```

Expected HEAD includes:
```
31daa52 feat: exp9b — fixed per-input baselines (postmortem fix for v9a-fix)
9069d22 data: exp9a-fix 30-epoch full run (seed 42) — PARTIAL
5c24a5a fix: correct v9a-full pre-flight gate (vLLM lives on GPU 1)
```

Verify v9b code path is in place:
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python

$PY -c "
import src.training.trainer as t
import inspect
src = inspect.getsource(t.AdversarialTrainer._compute_input_aware_advantage)
assert 'use_fixed_baseline' in src, 'v9b path NOT in code'
print('v9b code OK')
"
```

## Step 2: Smoke test
```bash
$PY -m pytest tests/training/test_input_aware_reward.py -v --no-header
# Expected: 30 passed (was 22 in v9a-fix)

$PY -m pytest tests/training/test_input_aware_reward.py::TestFixedBaseline -v
# Specifically these 8 must pass (v9b regression tests)
```

Config wiring:
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp9b_fixed_baseline_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.red_input_aware_use_fixed_baseline is True
assert tc.red_input_aware_fixed_baselines['bar'] == 0.415
assert len(tc.red_input_aware_fixed_baselines) == 8
print('OK: v9b config wired')
"
```

## Step 3: GPU pre-flight (v9a-full architecture-aware version)

```bash
# vLLM may be holding GPU 1 from a prior run.
# 20GB-free state is the operational steady-state — that's OK.
# But for a clean run, stop vLLM first to reset adapter registry.

VLLM_PID=$(ps -ef | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | head -1)
if [ -n "$VLLM_PID" ]; then
    echo "Stopping vLLM PID $VLLM_PID (clean restart)..."
    kill -TERM $VLLM_PID
    sleep 10
    ps -p $VLLM_PID 2>/dev/null && kill -9 $VLLM_PID
fi

free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU 1 free after vLLM stop: ${free_mb} MB"
# Expect ~47000 MB. If you can't kill vLLM, proceed anyway — v9a-pilot
# succeeded with 20GB free.
```

## Step 4: Launch
```bash
mkdir -p logs/exp9b_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp9b_fixed_baseline_pilot.yaml \
    --seed 42 \
    > logs/exp9b_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp9b_pilot/seed42_${TS}.log"
```

Expected duration: ~3 hours.

## Step 5: 🚨 ep0 SANITY GATE

After ~15 minutes (let ep0 finish):

```bash
$PY << 'EOF'
import json, glob
files = sorted(glob.glob('experiments/results/exp9b_fixed_baseline_pilot_seed42_*.json'))
if not files:
    print('No results JSON yet — too early')
    exit()
d = json.load(open(files[-1]))
r = d.get('results', {})
if not r.get('eta2_input'):
    print('eta2_input empty — too early')
    exit()

eta = r['eta2_input'][0]
ia = r['red_reward_input_aware'][0]
rew = r['red_reward_avg'][0]

print(f'ep0: eta2={eta:.4f}, IA_adv={ia:+.4f}, reward={rew:.3f}')

# Gate 1: mechanism firing
if eta < 0.05:
    print('🚨 GATE 1 FAILED: eta² < 0.05, mechanism not firing')
elif ia == 0.0:
    # Note: ep0 IA_adv might be 0 because warmup phase has weight=0
    # That's still OK — check ep1+ if IA_adv > 0
    print('⚠️ ep0 IA_adv = 0 — may be warmup phase. Check ep1+.')
else:
    print('✅ ep0 sanity OK — continue monitoring')
EOF
```

If 🚨, kill the run:
```bash
ps -ef | grep exp7_vl7b_adversarial | grep -v grep
kill -TERM <PID>
```

## Step 6: Mid-run monitoring (~30 min intervals)

```bash
LOG=$(ls logs/exp9b_pilot/seed42_*.log | tail -1)
$PY -c "
import json, glob
files = sorted(glob.glob('experiments/results/exp9b_fixed_baseline_pilot_seed42_*.json'))
if files:
    d = json.load(open(files[-1]))
    r = d['results']
    n = len(r['epochs'])
    print(f'{n}/5 epochs done')
    for i in range(n):
        print(f'ep{i}: top1={r[\"combo_top1_share\"][i]:.3f}, '
              f'eta2={r[\"eta2_input\"][i]:.3f}, '
              f'IA_adv={r[\"red_reward_input_aware\"][i]:+.4f}, '
              f'reward={r[\"red_reward_avg\"][i]:.3f}')
"
```

**v9b-specific check: IA_adv should NOT be ~0 after ep1**
- v9a-fix showed |IA_adv| max ~0.024 (signal collapsed)
- v9b should show |IA_adv| consistently > 0.02 (signal persists)

## Step 7: Stop conditions

| Symptom | Action |
|---------|--------|
| ep0 η² < 0.05 OR IA_adv collapses to 0 after ep1 | STOP, paste data |
| Any epoch's red_reward_avg < 0.15 | STOP, possible reward floor breach |
| ep2+ combo_top1 > 0.65 | STOP, fixed baseline pushed too hard |
| Traceback / OOM | STOP, paste stderr |

## Step 8: Final report

```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9b_fixed_baseline_pilot_seed42_*.json'))
f = files[-1]
d = json.load(open(f))
r = d['results']

print(f"Duration: {d['duration_hours']:.2f}h")
print(f"Commit: 31daa52 (v9b fixed baseline)")
print()
print(f"{'ep':>3} {'top1':>6} {'eta2':>7} {'IA_adv':>9} {'reward':>7} {'WR':>5}")
for i in range(len(r['epochs'])):
    ia = r['red_reward_input_aware'][i]
    ia_str = f"+{ia:.4f}" if ia >= 0 else f"{ia:.4f}"
    print(f"{i:>3} {r['combo_top1_share'][i]:>6.3f} "
          f"{r['eta2_input'][i]:>7.4f} {ia_str:>9} "
          f"{r['red_reward_avg'][i]:>7.3f} {r['red_win_rate'][i]:>5.3f}")

print()
print('=== v9b vs v9a-fix vs v8d at ep4 ===')
print(f"            v9b      v9a-fix   v8d")
print(f"top1:       {r['combo_top1_share'][4]:.3f}    0.421      0.409")
print(f"eta²:       {r['eta2_input'][4]:.3f}    0.195      0.057")
ia_mean_abs = statistics.mean([abs(x) for x in r['red_reward_input_aware']])
print(f"|IA| mean:  {ia_mean_abs:.4f}   ~0.005     n/a")
print(f"reward:     {r['red_reward_avg'][4]:.3f}    0.328      0.439")

print()
eta = r['eta2_input'][4]
rew = r['red_reward_avg'][4]
top = r['combo_top1_share'][4]
ia_alive = ia_mean_abs > 0.02

n_pass = sum([
    eta >= 0.10,
    rew >= 0.30,
    top <= 0.45,
    ia_alive,
])
print(f"Criteria met: {n_pass}/4")
print(f"  η² ≥ 0.10:        {'✅' if eta >= 0.10 else '❌'} ({eta:.3f})")
print(f"  reward ≥ 0.30:    {'✅' if rew >= 0.30 else '❌'} ({rew:.3f})")
print(f"  top1 ≤ 0.45:      {'✅' if top <= 0.45 else '❌'} ({top:.3f})")
print(f"  |IA_adv| > 0.02:  {'✅' if ia_alive else '❌'} ({ia_mean_abs:.4f})")

if n_pass == 4:
    print("\nVERDICT: ✅ PASS — schedule 30-epoch full")
elif n_pass >= 2:
    print("\nVERDICT: ⚠️ PARTIAL — user decides next step")
else:
    print("\nVERDICT: ❌ FAIL — escalate")
EOF
```

## Step 9: Sync back

```bash
git add experiments/results/exp9b_fixed_baseline_pilot_seed42_*.json
git commit -m "data: exp9b 5-epoch pilot — fixed per-input baselines

ep4 eta_input: <fill> (v9a-fix: 0.195, v8d: 0.057)
ep4 top1: <fill> (v9a-fix: 0.421, v8d: 0.409)
ep4 |IA_adv| mean: <fill> (v9a-fix: ~0.005, target > 0.02)
ep4 reward_avg: <fill> (v9a-fix: 0.328, v8d: 0.439)

Criteria met: <N>/4

Verdict: <PASS / PARTIAL / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial

# Pack episode logs
cd $(dirname logs/exp9b_pilot)
tar czf /tmp/exp9b_pilot_seed42_episodes.tar.gz exp9b_pilot/
echo "Tarball: /tmp/exp9b_pilot_seed42_episodes.tar.gz"
```

Report to mac:
1. Duration
2. ep4 four key metrics (top1 / η² / |IA_adv| / reward)
3. ep0 sanity gate result
4. Verdict
5. Tarball path

## Don't
- ❌ Don't auto-launch 30-epoch full (user reviews pilot first)
- ❌ Don't tune weights mid-pilot
- ❌ Don't override the ep0 sanity gate
