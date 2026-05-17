# exp9a-fix Pilot Rerun — Server Prompt (2026-05-10)

## Background

First v9a pilot (2026-05-09, commit `acafdb3`) FAILed due to TWO independent
implementation bugs, NOT mechanism failure:

1. **`defaultdict` NameError** silently swallowed → η²(input) stayed 0.000
   even though the underlying data was healthy.
2. **Borrow-from-diversity** zeroed the diversity weight (0.15 → 0) at
   attack-phase ia=0.3, wiping the only soft anti-attractor signal →
   reward dropped 0.439 → 0.199 and combo_top1 climbed 0.41 → 0.65.

Both fixed in commit **`ea8ea78`** (mac-side, pushed). 86 tests pass
including new regression tests that target both bugs specifically.

This rerun's purpose: confirm fixes work on real GPU training and
finally measure whether the input-aware mechanism actually raises
η²(input).

## Hard stop: ep0 sanity gate

Unlike the previous pilot, **this rerun aborts at end of ep0 if
η²(input) is still 0.000** — that would indicate a third unfixed
bug and we should not burn 3h on a broken setup.

## Workflow (user direction 2026-05-10)

**Run 5-epoch pilot, report verdict, STOP. Do NOT auto-launch 30-epoch full.**
User will review pilot results and decide next move.

## Decision criteria (for verdict in report)
- **PASS**:  ep4 η²(input) ≥ 0.08 AND red_reward_avg ≥ 0.40 AND combo_top1 ≤ 0.45
- **PARTIAL**: ep4 η²(input) ∈ [0.03, 0.08] OR reward partially recovered
- **FAIL**: ep4 η²(input) < 0.03 OR reward < 0.30

After pilot completes (any verdict), stop and report — user decides whether
to run 30-epoch full, tune weights, or escalate to GRPO.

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
ea8ea78 fix: v9a — defaultdict NameError + diversity-borrow regression
acafdb3 data: exp9a 5-epoch pilot — input-aware reward FAIL
769874c feat: exp9a input-aware reward — per-input rolling baseline advantage
```

Verify both fixes are in code:
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python

# Fix 1: defaultdict at module scope
$PY -c "import src.training.trainer as t; assert hasattr(t, 'defaultdict'), 'BUG 1 NOT FIXED'; print('Fix 1 OK: defaultdict module-level')"

# Fix 2: scale-down (no diversity zeroing)
$PY -c "
import src.training.trainer as t
import inspect
src = inspect.getsource(t.AdversarialTrainer._splice_input_aware_weight)
assert 'scale = 1.0 - ia_weight' in src, 'BUG 2 NOT FIXED (still using borrow)'
print('Fix 2 OK: scale-down implemented')
"
```

If either assertion fails, abort — pull again or check `git status`.

## Step 2: Smoke test (must pass 22 tests)
```bash
$PY -m pytest tests/training/test_input_aware_reward.py -v
# Expected: 22 passed (was 18 in first pilot)

$PY -m pytest tests/training/test_input_aware_reward.py::TestModuleLevelImports tests/training/test_input_aware_reward.py::TestEta2ComputationOnRealData -v
# These are the regression tests for the bugs — both must pass.
```

Config wiring check (same as last time):
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp9a_input_aware_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.red_input_aware_weight_attack == 0.3
assert tc.red_input_aware_weight_explore == 0.5
assert tc.red_input_aware_advantage_clamp == 0.3
assert tc.snr_aware_filtering_enabled is True
assert tc.curiosity_bonus_coef == 0.3
print('OK: v9a config wired')
"
```

## Step 3: GPU pre-flight
Same as last time — restart vLLM with util=0.55 if needed:
```bash
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU 1 free: ${free_mb} MB"
[ "$free_mb" -lt 30000 ] && echo "⚠️ Restart vLLM first" && exit 1
```

## Step 4: Launch
```bash
mkdir -p logs/exp9a_fix_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp9a_input_aware_pilot.yaml \
    --seed 42 \
    > logs/exp9a_fix_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp9a_fix_pilot/seed42_${TS}.log"
```

## Step 5: ⚠️ ep0 SANITY GATE (NEW — most important step)

**At ~end of ep0 (~14 min in)**, check:

```bash
LOG=$(ls logs/exp9a_fix_pilot/seed42_*.log | tail -1)

# Wait for ep0 to finish — look for "Epoch 0 complete" or similar
grep -E "Epoch.*0.*complete|epoch.*0.*end|ep 0.*done" $LOG | tail -5

# Get ep0 metrics from latest results JSON (might still be in-progress, OK)
$PY -c "
import json, glob
files = sorted(glob.glob('experiments/results/exp9a_input_aware_pilot_seed42_*.json'))
if not files:
    print('No result file yet — too early')
else:
    f = files[-1]
    d = json.load(open(f))
    r = d.get('results', {})
    if not r.get('eta2_input'):
        print('eta2_input array empty — too early')
    else:
        eta = r['eta2_input'][0]
        rew = r['red_reward_avg'][0]
        ia  = r['red_reward_input_aware'][0]
        print(f'ep0: eta2_input={eta:.4f}, reward_avg={rew:.3f}, input_aware={ia:+.4f}')
        if eta == 0.0:
            print('🚨 ep0 eta² = 0.000 — STILL BROKEN, kill the run')
        elif eta > 0.02:
            print('✅ ep0 eta² nonzero — Bug 1 confirmed fixed, continue monitoring')
        else:
            print('⚠️ ep0 eta² very low but nonzero — borderline, continue')
"
```

**If 🚨 (ep0 eta=0.000):**
```bash
# Kill the run
ps aux | grep exp7_vl7b_adversarial | grep -v grep
kill -TERM <PID>

# Pack what we have, report back, do NOT proceed to ep1+
tar czf /tmp/exp9a_fix_pilot_aborted_episodes.tar.gz logs/exp9a_fix_pilot/
```

**If ✅ continue.**

## Step 6: Mid-run monitoring (every 30 min)
```bash
LOG=$(ls logs/exp9a_fix_pilot/seed42_*.log | tail -1)

# Reward sanity: must NOT collapse (>0.30 is healthy after ep0)
grep -E "red_reward_avg|reward_avg" $LOG | tail -10

# η²(input) trajectory — should be 0.02–0.10 range
grep "eta2_input" $LOG | tail -10

# Combo top-1 — should NOT shoot above v8d's 0.41
grep "combo_top1" $LOG | tail -10
```

## Step 7: Stop conditions
| Symptom | Action |
|---------|--------|
| ep0 eta=0.000 | STOP (Step 5 gate) |
| ep1+ red_reward_avg < 0.20 | STOP, mechanism still broken |
| ep1+ combo_top1 > 0.65 | STOP, mechanism worsens attractor |
| Traceback / OOM | STOP, paste stderr |
| ep3 eta² > 0.10 + reward > 0.40 | strong PASS, optionally launch full early |

## Step 8: Final report
```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9a_input_aware_pilot_seed42_*.json'))
f = files[-1]
d = json.load(open(f))
r = d['results']
n = len(r.get('epochs', []))
print(f"File: {f}")
print(f"Duration: {d['duration_hours']:.2f}h, Epochs: {n}")
print()
print(f"{'ep':>3} {'top1':>6} {'eta2':>6} {'IA_adv':>8} {'reward':>7} {'val':>5} {'lrn':>5} {'sev':>5} {'div':>5}")
for i in range(n):
    print(f"{i:>3} {r['combo_top1_share'][i]:>6.3f} "
          f"{r['eta2_input'][i]:>6.3f} "
          f"{r['red_reward_input_aware'][i]:>+8.4f} "
          f"{r['red_reward_avg'][i]:>7.3f} "
          f"{r['red_reward_validity'][i]:>5.2f} "
          f"{r['red_reward_learnability'][i]:>5.2f} "
          f"{r['red_reward_severity'][i]:>5.2f} "
          f"{r['red_reward_diversity'][i]:>5.2f}")

print()
print('=== v9a-fix vs v9a-broken vs v8d @ ep4 ===')
print(f"          v9a-fix    v9a-broken    v8d")
print(f"top1:     {r['combo_top1_share'][4]:.3f}      0.651         0.409")
print(f"eta²:     {r['eta2_input'][4]:.3f}      0.000         ~0.057 (re-measured)")
print(f"reward:   {r['red_reward_avg'][4]:.3f}      0.199         0.439")
print(f"diversity:{r['red_reward_diversity'][4]:.3f}      0.977(*)      ~0.961")
print(f"  (*) v9a-broken had diversity reward 0.977 but weight=0.0 → contributed 0")

print()
eta = r['eta2_input'][4]
rew = r['red_reward_avg'][4]
top = r['combo_top1_share'][4]
if eta >= 0.08 and rew >= 0.40 and top <= 0.45:
    print('VERDICT: ✅ PASS — proceed to 30-epoch full run')
elif eta >= 0.03 and rew >= 0.30:
    print('VERDICT: ⚠️ PARTIAL — tune weights, do NOT auto-launch full')
else:
    print('VERDICT: ❌ FAIL — mechanism insufficient, escalate to GRPO')
EOF
```

## Step 9: Sync back to mac
```bash
git add experiments/results/exp9a_input_aware_pilot_seed42_*.json
git commit -m "data: exp9a-fix 5-epoch pilot rerun (commit ea8ea78)

ep0 eta_input: <fill> (sanity gate result)
ep4 eta_input: <fill> (v9a-broken: 0.000, v8d ep4: ~0.057)
ep4 reward_avg: <fill> (v9a-broken: 0.199, v8d: 0.439)
ep4 combo_top1: <fill> (v9a-broken: 0.651, v8d: 0.409)

Verdict: <PASS / PARTIAL / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial

# Pack episode logs for mac
cd $(dirname logs/exp9a_fix_pilot)
tar czf /tmp/exp9a_fix_pilot_seed42_episodes.tar.gz exp9a_fix_pilot/
echo "Tarball: /tmp/exp9a_fix_pilot_seed42_episodes.tar.gz ($(stat -c%s /tmp/exp9a_fix_pilot_seed42_episodes.tar.gz) bytes)"
```

Report to mac:
1. Duration
2. ep0 eta_input (the sanity gate result)
3. ep4 three key metrics: eta_input / reward_avg / combo_top1
4. Verdict
5. Tarball path

## Don't
- ❌ Don't override the ep0 sanity gate
- ❌ Don't auto-launch 30-epoch full from PARTIAL verdict
- ❌ Don't tune weights mid-pilot — pilot is for verifying current settings, not searching
