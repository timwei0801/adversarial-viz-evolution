# Server Re-run Prompt — exp6sysopt **v4** seed 42

**Why v4 instead of v3**:

- v3 (commit d8f7b04): SFT augmented + Pattern A (unescaped quotes) repaired
- **v4 (commit 4c3d30e)**: + Pattern B (arithmetic in value) + Pattern C (truncation) repair

Server claude's analysis of v2 stdout log showed v3's Pattern A only covers ~36%
of LLM JSON failures. The remaining 64% (Pattern B 14% + C 27% + other 23%)
would have continued to silently kill data.* proposals. v4 covers ~77% total.

**Optional cleanup before re-run**: server's outputs dir has leftover v1 LoRA
checkpoints (finetune_v2-5_epoch14-44/) that v2 didn't overwrite. The new v4
yaml uses a different `output.base_dir` (`outputs/exp6sysopt_v4_vl7b_adversarial/`)
so it won't conflict, but the v1 leftovers also aren't being used. Optional
to clean — see Step 0.

## 貼給 server claude

```
v4 (commit 4c3d30e) extends the JSON repair to cover Pattern B + C from your
分析. v3 only handled ~36% of LLM JSON failures; v4 should cover ~77%.

## Step 0 (optional): 清理 outputs/ v1 leftover
v4 用新的 output.base_dir (outputs/exp6sysopt_v4_vl7b_adversarial)，不會跟 v1 撞。
但 v1 的 LoRA checkpoint (outputs/exp6sysopt_vl7b_adversarial/) 約幾 GB 沒在用。
要清的話：
```bash
du -sh outputs/exp6sysopt_vl7b_adversarial/
# 確認大小
# 確認你沒在用：
ls -la outputs/exp6sysopt_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed42/finetune_v*/
# 全部都是 4-29 的舊檔，可以直接刪掉：
# rm -rf outputs/exp6sysopt_vl7b_adversarial/
```
不刪也沒關係，只是占空間。

## Step 1: Pull
```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
git fetch origin
git pull origin feature/vl7b-adversarial
git log --oneline -3
# 確認看到 4c3d30e fix: extend JSON repair for Pattern B + C
```

## Step 2: Smoke test (3 分鐘)
```bash
PY=<server 上 conda env python>
$PY -m pytest tests/llm/test_json_repair.py \
              tests/test_freeform_data_fields.py \
              tests/training/test_data_manipulators.py \
              -q --no-header 2>&1 | tail -5
# 預期：~107 passed (28 JSON repair + 80 既有)
```

## Step 3: 確認augmented SFT + GPU 1 free
```bash
wc -l data/red_agent_coldstart_sft_augmented.jsonl
# 預期：2830

ps aux | grep -E "vllm|exp5_vl7b" | grep -v grep
nvidia-smi
# GPU 1 應該空閒
```

## Step 4: 啟動 v4 訓練（用新 yaml）
```bash
mkdir -p logs/exp6sysopt_v4
LOG=logs/exp6sysopt_v4/seed42_$(date +%Y%m%d_%H%M%S).log
nohup $PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_v4_vl7b_adversarial.yaml \
    --seed 42 \
    > $LOG 2>&1 &

PID=$!
echo "Training PID: $PID"
echo "Log: $LOG"
echo "Wandb run name: exp6sysopt_v4_vl7b_adversarial"
```

## Step 5: 30 分鐘 checkpoint — 這次重點看 JSON repair 的覆蓋率提升
等 cold-start + epoch 0 完成（~15-20 分鐘），跑：

```bash
LOG=<上一步的 log>

echo "=== A. JSON repair 各 stage 啟動次數 (v3 只有 unescaped-quote, v4 應該看到 4 種) ==="
grep "JSON parse succeeded after repair=" $LOG | \
    awk -F'repair=' '{print $2}' | awk '{print $1}' | sort | uniq -c

echo ""
echo "=== B. data.* apply 次數 (v1 v2 都是 0, v3 只修 36% 可能仍很低)==="
grep -c "Applied data modification" $LOG
grep "Applied data modification" $LOG | head -3

echo ""
echo "=== C. data.* manipulator 真的有跑 ==="
grep -c "CherryPickingManipulator: dropped" $LOG
grep -c "OutlierHidingManipulator: removed" $LOG
grep -c "BaselineManipulator:" $LOG

echo ""
echo "=== D. JSON parse 失敗總數 (v2 epoch 0 是 22 條，v4 應該大幅減少) ==="
grep -c "FreeForm LLM call failed" $LOG
grep -c "Failed to parse JSON response (also after all repair attempts)" $LOG

echo ""
echo "=== E. 從 epoch JSON 讀新 observability metric ==="
$PY -c "
import json
from pathlib import Path
files = sorted(Path('logs/exp6sysopt_v4_vl7b_adversarial_seed42/epochs').glob('epoch_*.json'))
if files:
    last = json.loads(files[-1].read_text())
    print('Latest epoch:', last['epoch'])
    print('freeform_stats:', last.get('freeform_stats', 'MISSING'))
    print('blue_acc:', last['blue_accuracy'])
    print('red_wr:', last['red_win_rate'])
"

echo ""
echo "=== F. misleader_type 分布 (應該開始看到 cherry/outlier/baseline) ==="
$PY -c "
import json
from collections import Counter
from pathlib import Path
mts = Counter()
for f in sorted(Path('logs/exp6sysopt_v4_vl7b_adversarial_seed42/episodes').glob('episodes_epoch_*.json')):
    eps = json.loads(f.read_text())
    for e in eps:
        mts[e.get('misleader_type','none')] += 1
print(dict(mts))
"
```

回報 6 組數字。**這次要全部 > 0 才算 fix 真的生效**：
- A: 應該看到 unescaped-quote, arithmetic-value, all-three 至少 2 種有 count > 0
- B: > 0 (v1+v2+v3 都是 0)
- C: 三個 manipulator 至少有 2 個 count > 0
- D: 失敗總數應該明顯比 22 少
- E: freeform_data_field_attempted 跟 freeform_data_field_applied 都 > 0
- F: cherry_picking / outlier_hiding / baseline_manipulation 至少有 2 個出現

如果其中有任何一個是 0 (除了 D 那個越少越好)，停下來貼數字找使用者。

## Step 6: 全程監控（每 4 小時抽查）
重點 wandb metrics:
- `phase1/freeform_data_attempted` 每 epoch ~5-30
- `phase1/freeform_data_applied` 每 epoch ≥ attempted 的 50%
- `phase1/freeform_failures` < 10% of `freeform_calls`
- `phase1/curriculum_level` 至少 L4
- `phase1/combo_top1_share` for L2: < 0.40 才算 attractor 真的鬆動

## 完成後輸出（30 小時後）
1. 訓練總時長 + 最終 epoch + final curriculum level
2. `freeform_data_attempted` / `freeform_data_applied` 全程合計
3. **misleader_type 分布**（attack-only） — 重點看 cherry / outlier / baseline 各佔多少
4. **L2 top-5 combo**
5. Final + max blue_accuracy / red_win_rate
6. JSON repair 各 stage 全程啟動次數
7. Log + result + wandb URL

## 重要：你不要做的事
- 不要修任何 code 或 yaml
- 不要 commit / push
- 不要動 GPU 0
- 訓練中斷不要自己 restart — 先回報

## 已知限制
- 30 個 SFT augmentation 是「啟動劑」。如果 attractor 還是 ~50%，下一輪要做：
  reward shaping (data.* 攻擊更高 R_diversity bonus) 或 SFT 加到 100+。
- ~23% 的 JSON 失敗類型 (smart quotes / Python None 等) v4 還沒覆蓋——這些會
  繼續 bubble up 為 parse error，但會被新的 freeform_failures metric 計數，
  之後可以針對性修復。
```

---

## 給原始使用者

把上面 ``` ``` 整段貼給 server。**v4 的 30 分鐘 checkpoint 是真正的關鍵時刻** —
如果 B 跟 C 還是 0，那問題不在 JSON 也不在 SFT，而在更上游（可能 LLM 連嘗試
都不嘗試），下一輪要改 reward shaping。

如果 v4 的 30 分鐘 checkpoint 看到 data.* apply > 0，就放著跑完 30 小時，
回來看完整的 attractor 分析。
