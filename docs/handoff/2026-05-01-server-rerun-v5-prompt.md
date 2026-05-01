# Server Execution Prompt — exp6sysopt v5 seed 42

**Date**: 2026-05-01
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: ~18-22 hours on RTX 6000 Ada 49GB (GPU 1)
**v5 hypothesis**: 12x SFT scale + strict anti-attractor rules can finally break
the `baseline+color+truncated` attractor that survived 8 prior runs.

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
注意：v5 訓練要跑在 GPU 1 (49GB)，不是 GPU 0。yaml 已寫死 gpu_id: "1"。
49GB 對 Qwen2.5-VL-7B + LoRA 足夠（v1-v4 都在這跑過）。

## 任務
跑 exp6sysopt v5 seed 42 的對抗訓練（30 epochs，~18-22 小時）。
這是 v4 的後繼版本，差異在於 SFT cold-start 從 30 條擴大到 350 條，
並且嚴格排除 attractor 元素 (y_axis.min_value, baseline+color+truncated combo)。

## v4 vs v5 對比
- v4: 30 條 SFT augmentation → data-layer apply rate 0%→65.7% ✓
       但 L2 attractor share 仍 59.2%（v1 是 57.4%，沒改善）
- v5: 350 條 SFT (12x 擴大) + 嚴格排除 attractor 元素
      hypothesis: 規模 + 純度 = 突破 attractor

## v5 acceptance criteria
- L2 combo_top1_share < 0.50 (was 0.59 in v4) — 主要目標
- cherry_picking + outlier_hiding 合計 > 25% (vs 10.5% in v4)
- 至少有一個 alternative combo (cherry+color or cherry+outlier) 出現在 L2/L3 top-3

## 環境
- 專案路徑: /path/to/adversarial-viz-evolution（請替換成 server 上的實際路徑）
- Python: /home/<user>/miniconda3/envs/adviz/bin/python
- GPU: 1 號（v5 yaml 會自動寫死 gpu_id: "1"）
- vLLM server: 訓練腳本會自動啟動/重啟（埠 8001）

## 執行步驟

### Step 1: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -5
```

預期最近的 commit 應包含：
- `feat: exp6sysopt v5 yaml + 350-sample anti-attractor SFT`
- (or 其他 v5 命名的 commit)

確認 `data/red_agent_coldstart_sft_v5.jsonl` 已存在且 line count 約 350：
```bash
wc -l data/red_agent_coldstart_sft_v5.jsonl
```
預期 ~350 行。如果不存在，停下來向使用者確認。

### Step 2: 確認 v5 SFT 資料品質
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -c "
import json, collections
samples = [json.loads(l) for l in open('data/red_agent_coldstart_sft_v5.jsonl')]
print(f'Total: {len(samples)}')

# Check 1: NO y_axis.min_value (attractor anchor)
attractor_count = 0
for s in samples:
    asst = json.loads(s['messages'][2]['content'])
    for m in asst.get('config_modifications', []):
        if m.get('field') == 'y_axis.min_value':
            attractor_count += 1
print(f'y_axis.min_value occurrences (target=0): {attractor_count}')

# Check 2: misleader type distribution
type_count = collections.Counter()
for s in samples:
    asst = json.loads(s['messages'][2]['content'])
    primary = asst.get('config_modifications', [{}])[0].get('field', '?')
    type_count[primary] += 1
print('Top 5 primary fields:')
for f, n in type_count.most_common(5):
    print(f'  {f:35s} {n} ({100*n/len(samples):.0f}%)')
"
```

預期：
- attractor count = 0
- 主要 primary field 為 data.cherry_pick_keep_ratio, data.outlier_iqr_multiplier, data.baseline_shift_ratio

如果有 attractor 出現或分布奇怪，**停下來向使用者報告**，不要繼續。

### Step 3: Smoke test（10 分鐘）
```bash
$PY -m pytest tests/training/test_data_manipulators.py \
              tests/training/test_severity_clamping.py \
              tests/llm/test_vllm_client_shared_state.py \
              -q --no-header
```
預期 pass。如果有 fail，貼錯誤訊息向使用者確認。

### Step 4: Dry-run（2-5 分鐘）
```bash
$PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_v5_vl7b_adversarial.yaml \
    --dry-run 2>&1 | tail -30
```

確認：
- 載入 350 條 SFT samples
- num_epochs = 30
- output_dir = outputs/exp6sysopt_v5_vl7b_adversarial/

### Step 5: 開始全量訓練
```bash
mkdir -p logs/exp6sysopt_v5
nohup $PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_v5_vl7b_adversarial.yaml \
    --seed 42 \
    > logs/exp6sysopt_v5/seed42_$(date +%Y%m%d_%H%M%S).log 2>&1 &

echo "PID: $!"
```

### Step 6: 監控
每 30-60 分鐘檢查：
```bash
tail -50 logs/exp6sysopt_v5/seed42_*.log
nvidia-smi
```

關鍵監控點：
1. **Cold-start LoRA finetune**：應該 ~10-15 分鐘完成（350 條 SFT）
2. **Epoch 1-5 (L1)**：cherry_picking 應該明顯出現（v4 也有，v5 應更多）
3. **L1→L2 advance**：v4 在 epoch 14 advance，v5 預期類似時點
4. **L2 epoch 15-25**：**這是 v5 的關鍵測試窗**
   - 如果看到 attractor combo 仍主導 (>50%) → v5 也失敗，但回報數據
   - 如果看到 cherry+color 或 cherry+outlier 上升 → v5 成功

### Step 7: 完成後回報
訓練結束（30 epochs 完成 或 patience early-stop），請報告：

1. 最終 epoch 數、實際時長
2. Final Blue Accuracy / Max Blue Accuracy
3. Final Curriculum Level
4. **L2 combo top-3 + share**（最重要）
5. **L3 combo top-3 + share**（如果有 advance 到 L3）
6. Misleader type 分佈（attack-only）vs v4
7. freeform_data apply rate（應該維持高位）
8. 任何 traceback / OOM / finetune rollback

### Step 8: 把結果同步回 mac
```bash
# Push back to origin so mac claude-code can pull
git add experiments/results/exp6sysopt_v5_*.json
git add logs/exp6sysopt_v5_vl7b_adversarial_seed42/
git commit -m "data: exp6sysopt v5 seed 42 results"
git push origin feature/vl7b-adversarial
```

## 結果判讀指南
- **L2 top-1 < 0.40** → 大成功，attractor 被打破，寫進論文 §5.X
- **L2 top-1 0.40-0.50** → 部分成功，attractor 鬆動，論文 + 1
- **L2 top-1 0.50-0.55** → 微改善，可能要看 L3 才確認
- **L2 top-1 > 0.55** → 失敗，但這是強 negative result：
  「即使 12x SFT scale + 嚴格 anti-attractor 規則都打不破 →
   SFT 框架已徹底窮盡，DAPO/GRPO 是必要下一步」

不論成敗，請完整保留：
- experiments/results/*.json
- logs/exp6sysopt_v5_vl7b_adversarial_seed42/{epochs,episodes}/
- outputs/exp6sysopt_v5_vl7b_adversarial/*_lora_checkpoints_seed42/
```
