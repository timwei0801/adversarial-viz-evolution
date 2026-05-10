# exp9a-fix 30-Epoch Full Run — Server Prompt (2026-05-10)

## Background

5-epoch pilot rerun (commit `95eb03c`, 2026-05-10) verdict: **PARTIAL PASS**.
- ✅ η²(input) = 0.171 @ ep4 (vs v8d 0.057, vs v9a-broken 0.000) — **13× improvement over v8d**
- ✅ combo_top1 = 0.405 (≤ 0.45 threshold, comparable to v8d's 0.409)
- ⚠️ red_reward_avg = 0.321 (< 0.40 threshold, but tradeoff is by design — see §4.5 of summary doc)

User decision (2026-05-10): proceed to 30-epoch full to test whether
v9a-fix can prevent the late-epoch attractor rebound observed in v8c
(ep29=0.682) and v8d (ep29=0.533).

## Hypothesis to test

If input-aware reward genuinely breaks template-collapse precondition,
the late-epoch attractor rebound (which structurally exists in all
prior SFT-paradigm runs) should be substantially suppressed.

Specifically, predict:
- **STRONG PASS**: ep29 ≤ 0.50 AND ep23-29 mean ≤ 0.45 → main result candidate
- **PASS**: ep29 ≤ 0.55 AND ep23-29 mean ≤ 0.50 → mechanism works, weight tuning may help
- **PARTIAL**: ep29 ∈ [0.55, 0.65] → mechanism partial, GRPO discussion in §6
- **FAIL**: ep29 > 0.65 OR reward floor breached → mechanism insufficient

## Mid-run safety gate (NEW)

Unlike pilot, this is 17h. Add a **ep10-15 reward floor check** to avoid
burning the full run if Red stops learning entirely:

- At end of ep15, if mean(red_reward_avg[10:16]) < 0.20 → **STOP**
  (reward too low, Red gradient signal collapsed, no point continuing)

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
95eb03c data: exp9a-fix 5-epoch pilot rerun (commit ea8ea78)
265d4d2 docs: v9a-fix rerun server prompt with ep0 sanity gate
ea8ea78 fix: v9a — defaultdict NameError + diversity-borrow regression
```

## Step 2: Create v9a-fix full config (30 epochs, same hyperparams as pilot)

```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python

# Copy pilot config and bump phase1_epochs to 30
cp experiments/configs/exp9a_input_aware_pilot.yaml \
   experiments/configs/exp9a_input_aware_full.yaml

# Edit phase1_epochs: 5 → 30
$PY -c "
import yaml
fp = 'experiments/configs/exp9a_input_aware_full.yaml'
with open(fp) as f:
    text = f.read()
text = text.replace('phase1_epochs: 5', 'phase1_epochs: 30')
text = text.replace('exp9a_input_aware_pilot', 'exp9a_input_aware_full')
with open(fp, 'w') as f:
    f.write(text)
print('OK: phase1_epochs=30, names updated')
"

# Verify
grep -E "phase1_epochs|name:" experiments/configs/exp9a_input_aware_full.yaml | head -5
```

## Step 3: Sanity check (same as pilot)

```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp9a_input_aware_full.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.phase1_epochs == 30, f'BAD: {tc.phase1_epochs}'
assert tc.red_input_aware_weight_attack == 0.3
assert tc.red_input_aware_weight_explore == 0.5
assert tc.snr_aware_filtering_enabled is True
assert tc.curiosity_bonus_coef == 0.3
print('OK: v9a full config wired (30 epochs)')
"
```

## Step 4: GPU pre-flight + vLLM check

⚠️ **Architecture note (corrected 2026-05-10)**: vLLM lives **permanently
on GPU 1** in this codebase (per yaml: `gpu_id: "1"`, `util: 0.55`).
Steady-state free memory during rollout is ~20GB, NOT 30GB. A naive
"≥30GB free" gate would always false-trigger.

The trainer stops vLLM before each LoRA finetune (frees the full ~47GB)
then restarts vLLM after — so 20GB free during steady-state is
operationally correct.

### Recommended pre-flight (cleaner restart for 17h run)

Since vLLM has likely been running across multiple pilots (v8d, v9a-broken,
v9a-fix-pilot) and accumulated stale LoRA adapters + KV cache fragmentation,
do a clean restart for the 17h run:

```bash
# 1. Find and stop existing vLLM (gracefully)
VLLM_PID=$(ps -ef | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | head -1)
if [ -n "$VLLM_PID" ]; then
    echo "Stopping vLLM PID $VLLM_PID..."
    kill -TERM $VLLM_PID
    sleep 10
    ps -p $VLLM_PID 2>/dev/null && echo "Force-killing..." && kill -9 $VLLM_PID
fi

# 2. Verify GPU 1 is now nearly empty
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU 1 free after vLLM stop: ${free_mb} MB"
# Expect ~47000 MB (full A6000)

# 3. Do NOT manually restart vLLM. The trainer (exp7_vl7b_adversarial.py)
#    auto-spawns vLLM with the yaml's util=0.55 config when it starts.
```

If vLLM kill fails or you don't have permissions, skip the restart and
proceed directly — the existing vLLM (20GB free state) is the same
state the v9a-fix pilot succeeded in.

## Step 5: Launch 30-epoch full

```bash
mkdir -p logs/exp9a_fix_full
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp9a_input_aware_full.yaml \
    --seed 42 \
    > logs/exp9a_fix_full/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp9a_fix_full/seed42_${TS}.log"
echo "Expected duration: ~17 hours"
echo ""
echo "Mid-run check at ep15 (~9h from now):"
date -d "now + 9 hours"
```

## Step 6: Mid-run monitoring (every 1-2 hours)

```bash
LOG=$(ls logs/exp9a_fix_full/seed42_*.log | tail -1)

# Quick health check (one-liner)
$PY -c "
import json, glob
files = sorted(glob.glob('experiments/results/exp9a_input_aware_full_seed42_*.json'))
if files:
    d = json.load(open(files[-1]))
    r = d.get('results', {})
    n = len(r.get('epochs', []))
    if n > 0:
        print(f'Progress: {n}/30 epochs')
        print(f'Latest ep{n-1}: top1={r[\"combo_top1_share\"][n-1]:.3f}, '
              f'eta2={r[\"eta2_input\"][n-1]:.3f}, '
              f'reward={r[\"red_reward_avg\"][n-1]:.3f}')
"
```

## Step 7: 🚨 ep15 SAFETY GATE (mandatory check at ~9h mark)

```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9a_input_aware_full_seed42_*.json'))
if not files:
    print("No file yet — too early")
    exit()
d = json.load(open(files[-1]))
r = d['results']
n = len(r.get('epochs', []))
if n < 16:
    print(f"Only {n} epochs done — gate not yet reachable, wait")
    exit()

reward_window = r['red_reward_avg'][10:16]
mean_reward = statistics.mean(reward_window)
print(f"ep10-15 mean reward: {mean_reward:.3f}")
print(f"Per-epoch: {[f'{x:.2f}' for x in reward_window]}")

if mean_reward < 0.20:
    print("\n🚨 SAFETY GATE TRIPPED — reward floor breached")
    print("Stop the run NOW:")
    print("  1. ps aux | grep exp7_vl7b_adversarial | grep -v grep")
    print("  2. kill -TERM <PID>")
    print("  3. Pack logs and report to mac")
elif mean_reward < 0.28:
    print("\n⚠️ Reward low but not collapsed — continue but flag in final report")
else:
    print("\n✅ Reward healthy — continue")
EOF
```

## Step 8: Stop conditions

| Symptom | Action |
|---------|--------|
| ep10-15 mean reward < 0.20 | STOP per Step 7 |
| Any epoch's red_reward_avg < 0.10 | STOP, paste reward decomposition |
| Traceback / OOM | STOP, paste stderr last 100 lines |
| ep20+ combo_top1 > 0.70 | STOP, attractor monopoly worse than v7 baseline |
| 連續 3 個 epoch top1 > 0.65 | STOP early, log result |

## Step 9: Final report (when 30 epochs complete)

```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9a_input_aware_full_seed42_*.json'))
f = files[-1]
d = json.load(open(f))
r = d['results']
n = len(r.get('epochs', []))

print(f"File: {f}")
print(f"Duration: {d['duration_hours']:.2f}h")
print(f"Epochs completed: {n}/30")
print()

print(f"{'ep':>3} {'lvl':>3} {'top1':>6} {'entrpy':>7} {'eta2':>6} {'IA_adv':>+8} {'reward':>7} {'WR':>5}")
for i in range(n):
    print(f"{i:>3} {r['curriculum_level'][i]:>3} "
          f"{r['combo_top1_share'][i]:>6.3f} "
          f"{r['combo_entropy'][i]:>7.3f} "
          f"{r['eta2_input'][i]:>6.3f} "
          f"{r['red_reward_input_aware'][i]:>+8.4f} "
          f"{r['red_reward_avg'][i]:>7.3f} "
          f"{r['red_win_rate'][i]:>5.3f}")

# v8d ground truth
v8d_top1 = [0.458,0.405,0.521,0.512,0.409,0.511,0.558,0.500,0.442,0.511,0.545,0.478,0.426,0.347,0.458,0.435,0.458,0.457,0.556,0.569,0.420,0.500,0.396,0.386,0.545,0.489,0.392,0.581,0.489,0.533]

print()
print('=== v9a-fix vs v8d at three phases ===')
def m(xs): return statistics.mean(xs) if xs else 0.0
def safe(xs, i): return xs[i] if i < len(xs) else None

phases = [('ep0-13', range(0,14)), ('ep14-22', range(14,23)), ('ep23-29', range(23,30))]
for name, rng in phases:
    v9a_chunk = [r['combo_top1_share'][i] for i in rng if i < n]
    v8d_chunk = [v8d_top1[i] for i in rng]
    if v9a_chunk:
        v9a_m = m(v9a_chunk)
        v8d_m = m(v8d_chunk)
        delta_pct = (v9a_m - v8d_m) / v8d_m * 100
        print(f"  {name:>10}: v9a={v9a_m:.3f}  v8d={v8d_m:.3f}  delta={delta_pct:+.1f}%")

# eta2 trajectory
print()
print('=== eta²(input) phase comparison ===')
for name, rng in phases:
    chunk = [r['eta2_input'][i] for i in rng if i < n]
    if chunk:
        print(f"  {name:>10}: v9a-fix mean={m(chunk):.3f}, max={max(chunk):.3f}, min={min(chunk):.3f}")

print()
ep29 = safe(r['combo_top1_share'], 29)
last_phase = [r['combo_top1_share'][i] for i in range(23,30) if i < n]
last_phase_mean = m(last_phase) if last_phase else None

if ep29 is not None and last_phase_mean is not None:
    print(f"=== Verdict ===")
    print(f"ep29 top1: {ep29:.3f}  (v8d: 0.533)")
    print(f"ep23-29 mean: {last_phase_mean:.3f}  (v8d: 0.488)")

    if ep29 <= 0.50 and last_phase_mean <= 0.45:
        print("\n🏆 STRONG PASS — main result candidate")
    elif ep29 <= 0.55 and last_phase_mean <= 0.50:
        print("\n✅ PASS — mechanism works, may benefit from weight tuning")
    elif ep29 <= 0.65:
        print("\n⚠️ PARTIAL — mechanism partial, discuss GRPO in §6")
    else:
        print("\n❌ FAIL — mechanism insufficient, escalate")
EOF
```

## Step 10: Sync back to mac

```bash
# Pack episode logs (1771 → 30×60=1800ish episodes, expect ~700K compressed)
cd $(dirname logs/exp9a_fix_full)
tar czf /tmp/exp9a_fix_full_seed42_episodes.tar.gz exp9a_fix_full/
echo "Tarball: /tmp/exp9a_fix_full_seed42_episodes.tar.gz"
ls -lh /tmp/exp9a_fix_full_seed42_episodes.tar.gz

# Commit results JSON
git add experiments/configs/exp9a_input_aware_full.yaml
git add experiments/results/exp9a_input_aware_full_seed42_*.json
git commit -m "data: exp9a-fix 30-epoch full run (seed 42)

Duration: <fill>h
Pilot pre-verified: eta²=0.171, combo_top1=0.405, reward=0.321 (commit 95eb03c)

Final ep29 top1: <fill> (v8d: 0.533)
ep23-29 mean: <fill> (v8d: 0.488)
ep29 eta²(input): <fill>

Verdict: <STRONG PASS / PASS / PARTIAL / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

Report to mac:
1. Total duration (vs v8d 17h baseline)
2. ep29 top1 + ep23-29 mean
3. ep29 η²(input) and trajectory across the three phases
4. Verdict
5. Tarball path

## Don't
- ❌ Don't override the ep15 safety gate
- ❌ Don't tune hyperparameters mid-run
- ❌ Don't restart from checkpoint if it crashes — start fresh and report the crash
