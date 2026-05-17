# exp9c 30-Epoch Full Run — Server Prompt (2026-05-11)

## Why we're skipping 5-epoch pilot

The v9c 5-epoch pilot reported FAIL, but **postmortem (2026-05-11) shows
the FAIL verdict was an artifact of pilot length, not v9c mechanism**:

- 5-epoch pilot: ep1 progress=0.2 → **attack phase** (validity weight 0.07)
- 30-epoch full: ep1 progress=0.033 → **warmup phase** (validity weight 0.4)

So the v9c pilot's ep1 reward cliff (0.78 → 0.30) is a phase-schedule
artifact that 30-epoch full does NOT experience until ep3+. Same applies
to v8d, v9a-full: their first 2-3 epochs all stayed in warmup with high
reward, and they only declined naturally afterward.

Therefore 5-epoch pilot v9b/v9c verdicts (PARTIAL/FAIL) **cannot be
generalised to 30-epoch behaviour**. Going straight to full.

## Hypothesis

v9c (fixed baseline = v8d_mean × 0.7) provides bidirectional IA signal
that survives the entire training run (unlike v9a-fix's self-cancelling
rolling baseline). If the fixed-baseline mechanism is genuinely useful,
30-epoch v9c should achieve:

- **STRONG PASS**: ep29 ≤ 0.50 AND ep23-29 mean ≤ 0.45 → main result
- **PASS**: ep29 ≤ 0.55 AND ep23-29 mean ≤ 0.50 → mechanism works
- **PARTIAL**: ep29 ∈ [0.55, 0.65] → mechanism partial
- **FAIL**: ep29 > 0.65 OR reward floor breached → mechanism insufficient

## Mid-run safety gate (preserve from v9a-full)

At end of ep15, if mean(red_reward_avg[10:16]) < 0.15 → STOP
(Red gradient signal fully collapsed, no point continuing)

Threshold lowered from 0.20 (v9a-full) to 0.15 because v9c's negative
IA bias means slightly lower base rewards are expected and OK.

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
<new commit> docs: v9c full 30-epoch server prompt + config
22865bc docs: v9c pilot server prompt with ep1 baseline-direction gate
6c95732 fix: exp9c — corrected fixed baselines (matched-unit form)
```

## Step 2: Sanity check the new full config

```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python

$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp9c_fixed_baseline_full.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.phase1_epochs == 30, f'BAD: {tc.phase1_epochs}'
assert tc.red_input_aware_use_fixed_baseline is True
assert tc.red_input_aware_fixed_baselines['scatter'] == 0.367
assert tc.red_input_aware_fixed_baselines['line'] == 0.293
print('OK: v9c full config wired (30 epochs, corrected baselines)')
"
```

## Step 3: Pre-flight (architecture-aware, same as v9a-full)
```bash
VLLM_PID=$(ps -ef | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | head -1)
if [ -n "$VLLM_PID" ]; then
    echo "Stopping vLLM PID $VLLM_PID for clean restart..."
    kill -TERM $VLLM_PID
    sleep 10
    ps -p $VLLM_PID 2>/dev/null && kill -9 $VLLM_PID
fi
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU 1 free after vLLM stop: ${free_mb} MB (expect ~47000)"
```

## Step 4: Launch 30-epoch full
```bash
mkdir -p logs/exp9c_full
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp9c_fixed_baseline_full.yaml \
    --seed 42 \
    > logs/exp9c_full/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp9c_full/seed42_${TS}.log"
echo "Expected duration: ~13 hours"
echo ""
echo "Mid-run gate at ep15 (~7-8h from now):"
date -d "now + 8 hours"
```

## Step 5: Mid-run monitoring (~1-2h intervals)

```bash
$PY -c "
import json, glob
files = sorted(glob.glob('experiments/results/exp9c_fixed_baseline_full_seed42_*.json'))
if files:
    d = json.load(open(files[-1]))
    r = d.get('results', {})
    n = len(r.get('epochs', []))
    print(f'Progress: {n}/30')
    if n > 0:
        i = n - 1
        print(f'Latest ep{i}: top1={r[\"combo_top1_share\"][i]:.3f}, '
              f'eta2={r[\"eta2_input\"][i]:.3f}, '
              f'IA={r[\"red_reward_input_aware\"][i]:+.4f}, '
              f'reward={r[\"red_reward_avg\"][i]:.3f}')
"
```

## Step 6: 🚨 ep15 SAFETY GATE (~7-8h mark)

```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9c_fixed_baseline_full_seed42_*.json'))
if not files:
    print("No file yet")
    exit()
d = json.load(open(files[-1]))
r = d['results']
n = len(r['epochs'])
if n < 16:
    print(f"Only {n}/30 done, wait")
    exit()

reward_window = r['red_reward_avg'][10:16]
mean_reward = statistics.mean(reward_window)
print(f"ep10-15 mean reward: {mean_reward:.3f}")
print(f"Per-epoch: {[round(x, 2) for x in reward_window]}")

if mean_reward < 0.15:
    print("\n🚨 GATE TRIPPED — reward floor breached")
    print("Stop: kill -TERM <PID>")
elif mean_reward < 0.22:
    print("\n⚠️ Reward low but tolerable — flag in final report")
else:
    print("\n✅ Reward healthy")
EOF
```

## Step 7: Stop conditions

| Symptom | Action |
|---------|--------|
| ep10-15 mean reward < 0.15 | STOP per Step 6 |
| Any reward_avg < 0.08 | STOP, paste data |
| ep20+ combo_top1 > 0.70 | STOP, worse than v7 baseline |
| 3 consecutive top1 > 0.65 | STOP early, log |
| Traceback / OOM | STOP, paste stderr |

## Step 8: Final report

```bash
$PY << 'EOF'
import json, glob, statistics
files = sorted(glob.glob('experiments/results/exp9c_fixed_baseline_full_seed42_*.json'))
f = files[-1]
d = json.load(open(f))
r = d['results']
n = len(r['epochs'])

print(f"Duration: {d['duration_hours']:.2f}h, Epochs: {n}/30")
print()
print(f"{'ep':>3} {'lvl':>3} {'top1':>6} {'eta2':>7} {'IA_adv':>9} {'reward':>7} {'WR':>5}")
for i in range(n):
    ia = r['red_reward_input_aware'][i]
    ia_str = f"+{ia:.4f}" if ia >= 0 else f"{ia:.4f}"
    print(f"{i:>3} {r['curriculum_level'][i]:>3} "
          f"{r['combo_top1_share'][i]:>6.3f} "
          f"{r['eta2_input'][i]:>7.4f} {ia_str:>9} "
          f"{r['red_reward_avg'][i]:>7.3f} {r['red_win_rate'][i]:>5.3f}")

# Reference data
v8d_top1   = [0.458,0.405,0.521,0.512,0.409,0.511,0.558,0.500,0.442,0.511,0.545,0.478,0.426,0.347,0.458,0.435,0.458,0.457,0.556,0.569,0.420,0.500,0.396,0.386,0.545,0.489,0.392,0.581,0.489,0.533]
v9a_top1   = [0.478,0.458,0.388,0.455,0.421,0.553,0.500,0.396,0.628,0.578,0.444,0.462,0.490,0.404,0.522,0.600,0.512,0.490,0.609,0.545,0.511,0.583,0.429,0.650,0.535,0.543,0.520,0.622,0.500,0.413]

def m(xs): return statistics.mean(xs) if xs else 0.0

print()
print('=== v9c vs v9a-full vs v8d ===')
phases = [('ep0-13', range(0,14)), ('ep14-22', range(14,23)), ('ep23-29', range(23,30))]
for name, rng in phases:
    v9c_chunk = [r['combo_top1_share'][i] for i in rng if i < n]
    v9a_chunk = [v9a_top1[i] for i in rng if i < len(v9a_top1)]
    v8d_chunk = [v8d_top1[i] for i in rng]
    if v9c_chunk:
        print(f"  {name:>10}: v9c={m(v9c_chunk):.3f}  v9a={m(v9a_chunk):.3f}  v8d={m(v8d_chunk):.3f}")

print()
print('=== eta²(input) across phases ===')
for name, rng in phases:
    chunk = [r['eta2_input'][i] for i in rng if i < n]
    if chunk:
        print(f"  {name:>10}: mean={m(chunk):.4f}, max={max(chunk):.4f}")

print()
print('=== IA_adv signal health ===')
ias = r['red_reward_input_aware'][3:n]  # post-warmup
if ias:
    pos = sum(1 for x in ias if x > 0.01)
    neg = sum(1 for x in ias if x < -0.01)
    near0 = len(ias) - pos - neg
    print(f"  Post-warmup epochs: positive={pos}, negative={neg}, near-0={near0}")
    print(f"  Mean: {m(ias):+.4f}, mean(|x|): {m([abs(x) for x in ias]):.4f}")

# Verdict
if n >= 30:
    ep29 = r['combo_top1_share'][29]
    last_mean = m(r['combo_top1_share'][23:30])
    print()
    print('=== Verdict ===')
    print(f"ep29 top1: {ep29:.3f}  (v8d: 0.533, v9a: 0.413)")
    print(f"ep23-29 mean: {last_mean:.3f}  (v8d: 0.488, v9a: 0.541)")

    if ep29 <= 0.50 and last_mean <= 0.45:
        print("\n🏆 STRONG PASS — main result candidate")
    elif ep29 <= 0.55 and last_mean <= 0.50:
        print("\n✅ PASS — mechanism works")
    elif ep29 <= 0.65:
        print("\n⚠️ PARTIAL — mechanism partial, discuss in §6")
    else:
        print("\n❌ FAIL — mechanism insufficient")
EOF
```

## Step 9: Sync back

```bash
git add experiments/configs/exp9c_fixed_baseline_full.yaml
git add experiments/results/exp9c_fixed_baseline_full_seed42_*.json
git commit -m "data: exp9c 30-epoch full run (fixed baselines)

Skipped pilot — postmortem showed 5-epoch pilot weight-schedule
artifact made v9b/v9c pilot verdicts unreliable. Going direct to full.

Duration: <fill>h
Final ep29 top1: <fill> (v8d 0.533, v9a-full 0.413)
ep23-29 mean: <fill> (v8d 0.488, v9a-full 0.541)
ep29 eta(input): <fill>
IA signal direction (ep3-29): <pos/neg/near-0 breakdown>

Verdict: <STRONG PASS / PASS / PARTIAL / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
git push origin feature/vl7b-adversarial

cd $(dirname logs/exp9c_full)
tar czf /tmp/exp9c_full_seed42_episodes.tar.gz exp9c_full/
ls -lh /tmp/exp9c_full_seed42_episodes.tar.gz
```

Report to mac:
1. Duration
2. ep29 top1 + ep23-29 mean
3. ep23-29 mean η²(input)
4. IA_adv signal direction (positive count / negative count)
5. ep15 safety gate result
6. Verdict
7. Tarball path

## Don't
- ❌ Don't override ep15 safety gate
- ❌ Don't tune mid-run
- ❌ Don't restart from checkpoint if it crashes — start fresh and report
