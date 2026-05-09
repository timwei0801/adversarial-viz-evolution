# exp9a Pilot — Server Prompt (2026-05-09)

## Background
v8d 的 attractor 根因經 §4.5 機制診斷確認為 **input-agnostic reward**
(η²(input) = 0.013 on v8d full retry).  v9a 加入 per-input rolling
baseline advantage 攻擊這個根因。本 pilot 5 epochs，確認 η²(input)
是否提升。

## Decision criteria
- **PASS**: ep4 η²(input) ≥ 0.08 AND combo_top1 ≤ v8d ep4 (0.409)
- **WARN**: ep4 η²(input) ∈ [0.03, 0.08]，跑完看 ep4 結果再決定 weight 加大
- **FAIL**: ep4 η²(input) < 0.03 → input-relative advantage 機制無效，跳路徑 B (GRPO)

---

## Step 1: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -5
```

預期 HEAD 包含：
- `feat: exp9a input-aware reward (per-input rolling baseline advantage)`
  （或類似訊息——mac 端 commit 完成後給）

驗證 code 真的進去：
```bash
grep "red_input_aware_weight_attack" src/training/trainer.py
# 預期看到 dataclass field 定義

grep "red_input_aware_weight_attack" experiments/configs/exp9a_input_aware_pilot.yaml
# 預期：red_input_aware_weight_attack: 0.3
```

## Step 2: Smoke test
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_input_aware_reward.py -v
# 預期：18 passed
```

```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp9a_input_aware_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.red_input_aware_weight_attack == 0.3, f'BAD: {tc.red_input_aware_weight_attack}'
assert tc.red_input_aware_weight_explore == 0.5, f'BAD: {tc.red_input_aware_weight_explore}'
assert tc.red_input_aware_advantage_clamp == 0.3, f'BAD: {tc.red_input_aware_advantage_clamp}'
assert tc.snr_aware_filtering_enabled is True
assert tc.curiosity_bonus_coef == 0.3
print('OK: v9a config wired')
"
```

## Step 3: GPU pre-flight
```bash
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
[ "$free_mb" -lt 30000 ] && echo "⚠️ GPU 1 < 30GB — abort" && exit 1
echo "✓ GPU 1 has ${free_mb} MB free"
```

## Step 4: 啟動 v9a pilot
```bash
mkdir -p logs/exp9a_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp9a_input_aware_pilot.yaml \
    --seed 42 \
    > logs/exp9a_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp9a_pilot/seed42_${TS}.log"
```

預期時長：**3 小時**（v8d full 17h × 5/30）。

## Step 5: Mid-run monitoring (every ~30 min)
```bash
LOG=$(ls logs/exp9a_pilot/seed42_*.log | tail -1)
tail -50 $LOG

# Critical: η²(input) trajectory (this is the GO/NO-GO metric)
grep -E "eta2_input|red_reward_input_aware" $LOG | tail -20

# Sanity: combo top1 + entropy
grep -E "combo_top1_share|combo_entropy" $LOG | tail -10
```

**Watch for**:
- ep0: input_aware=0.0 (warmup)，eta2 任意
- ep1+: input_aware should start non-zero (some inputs hit cold_start)
- ep4: **eta2_input ≥ 0.08** ⇒ PASS

## Step 6: Stop conditions
| 症狀 | 處理 |
|------|------|
| `red_reward_avg` 變負 | clamp 沒生效，停下來貼 reward 細節 |
| ep1 後仍看到 `input_aware_active_inputs = 0` | history 沒被填，stop & debug |
| Traceback / OOM | 停，貼 stderr 最後 100 行 |
| ep4 eta2_input ≥ 0.10 + top1 < 0.40 | **強訊號**，提前回報 |

## Step 7: Final report
```bash
$PY << EOF
import json, glob, statistics
f = sorted(glob.glob('experiments/results/exp9a_input_aware_pilot_seed42_*.json'))[-1]
d = json.load(open(f))
r = d['results']

print(f"Duration: {d['duration_hours']:.2f}h")
print()
print(f"{'ep':>3} {'lvl':>3} {'top1':>6} {'entrpy':>7} {'eta2':>6} {'IA_adv':>7} {'reward':>7}")
for i in range(5):
    print(f"{i:>3} {r['curriculum_level'][i]:>3} "
          f"{r['combo_top1_share'][i]:>6.3f} "
          f"{r['combo_entropy'][i]:>7.3f} "
          f"{r['eta2_input'][i]:>6.3f} "
          f"{r['red_reward_input_aware'][i]:>+7.3f} "
          f"{r['red_reward_avg'][i]:>7.3f}")

print()
print('=== v9a vs v8d comparison @ ep4 ===')
v8d_ep4_top1 = 0.409  # v8d full retry seed 42
v8d_eta2 = 0.013       # measured 2026-05-09
print(f"top1: v9a={r['combo_top1_share'][4]:.3f}  v8d={v8d_ep4_top1:.3f}  delta={r['combo_top1_share'][4]-v8d_ep4_top1:+.3f}")
print(f"eta²(input): v9a={r['eta2_input'][4]:.3f}  v8d=~{v8d_eta2:.3f}  delta={r['eta2_input'][4]-v8d_eta2:+.3f}")
print(f"reward_avg: v9a={r['red_reward_avg'][4]:.3f}  v8d=~{0.439:.3f}")

print()
if r['eta2_input'][4] >= 0.08 and r['combo_top1_share'][4] <= 0.41:
    print('VERDICT: ✅ PASS — proceed to 30-epoch full run')
elif r['eta2_input'][4] >= 0.03:
    print('VERDICT: ⚠️ WARN — partial response, consider weight tuning')
else:
    print('VERDICT: ❌ FAIL — input-aware mechanism insufficient, escalate to GRPO')
EOF
```

## Step 8: 把結果同步回 mac

```bash
# Pack episode logs (for mac-side η²(input) re-validation)
cd $(dirname logs/exp9a_pilot)
tar czf /tmp/exp9a_pilot_seed42_episodes.tar.gz exp9a_pilot/

# Commit results JSON (small, safe to push)
git add experiments/results/exp9a_input_aware_pilot_seed42_*.json
git commit -m "data: exp9a 5-epoch pilot — input-aware reward

ep4 eta2_input: <填> (v8d ~0.013)
ep4 combo_top1: <填> (v8d 0.409)
ep4 IA advantage: <填>
Reward sanity: avg <填>, no negative excursions

Verdict: <PASS / WARN / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

回報以下訊息給 mac：
1. Pilot 跑完總時長
2. ep4 的三個關鍵指標：eta2_input / combo_top1 / red_reward_avg
3. Verdict
4. tarball 路徑（給 mac 用 base64 拉回來分析）
5. 是否要直接接 30-epoch full run（如果 PASS 就接著跑 v9a_full）

## Don't
- ❌ 不要降 advantage_clamp（保險用的）
- ❌ 不要先試 weight=0.5/0.7（pilot 是要驗證 0.3/0.5 是否夠強，亂調無法判斷）
- ❌ 不要中途停手除非看到 stop condition
