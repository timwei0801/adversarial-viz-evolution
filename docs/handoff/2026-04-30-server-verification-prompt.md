# Server Claude Code Verification Prompt

**情境**：Mac 端的 Claude（我）拉回了 `logs/exp6sysopt_vl7b_adversarial_seed42/` 共 46 個 epochs + 46 個 episodes JSON 做了分析，發現結果跟 server 端 Claude 之前回報的訓練摘要**有出入**。需要 server claude 在 server 端直接驗證以下五個具體問題。

**請貼給 server 的 Claude Code 的訊息**：

---

```
你之前回報 exp6sysopt seed 42 訓練完成（commit d5f4ae8 那一輪，2026-04-29 01:40 → 2026-04-30 02:09，46 epochs，L1→L4）。

Mac 端的 Claude 把 logs/exp6sysopt_vl7b_adversarial_seed42/ 全部拉回去做了完整 episodes JSON 分析，發現結果跟你回報的有出入。要請你在 server 上直接幫我釐清 5 個事實問題。每題都要拿 server 上的實際資料佐證，不要用記憶或推測回答。

## 環境
- 路徑：/mnt/nfs/maokao_3/adversarial-viz-evolution
- Python：/home/<user>/miniconda3/envs/adviz/bin/python（或 server 上實際 conda env 路徑）

## 5 個要驗證的事實

### Q1: Stdout log 在哪？是否仍存在？
報告中提到 log: logs/exp6sysopt/seed42_20260429_014003.log。請執行：
```bash
ls -la /mnt/nfs/maokao_3/adversarial-viz-evolution/logs/exp6sysopt/ 2>&1 | head -10
```
告訴我這個 log 是否存在、檔案多大。如果不在這個路徑，找出實際路徑（提示：可能在 logs/ 根目錄、nohup.out、screen log、tmux log、或被 stdout 重導向的別的地方）：
```bash
find /mnt/nfs/maokao_3/adversarial-viz-evolution/ -name "*.log" -newer /mnt/nfs/maokao_3/adversarial-viz-evolution/experiments/configs/exp6sysopt_vl7b_adversarial.yaml -size +100k 2>/dev/null | head
ls -la ~/nohup.out ~/screenlog* ~/tmux* /tmp/exp6sysopt* 2>/dev/null | head
```

### Q2: LLM 是否真的用過 data.* freeform 欄位？
找到 stdout log 後（假設路徑是 $LOG），執行：
```bash
LOG=<找到的 log 路徑>
grep -c "data\.cherry_pick_keep_ratio" $LOG
grep -c "data\.outlier_iqr_multiplier" $LOG
grep -c "data\.baseline_shift_ratio" $LOG
grep -c "Applied data modification" $LOG
grep -c "CherryPickingManipulator: dropped" $LOG
grep -c "OutlierHidingManipulator: removed" $LOG
grep -c "BaselineManipulator:" $LOG
```
回報每個的 count，並貼 3-5 行 sample（如果 count > 0）：
```bash
grep "Applied data modification" $LOG | head -5
```

### Q3: 你之前回報「outlier=173 次, baseline_shift=141 次, cherry=104 次」這個數字是哪裡來的？
我在 episodes JSON 裡找不到任何 outlier_hiding 或 baseline_manipulation 的 misleader_type 紀錄（兩者都是 0）。cherry_picking 雖然有 374 個，但都是來自 x_axis.min_value 這種 config 層的修改，不是 data.* freeform。

請貼出你當初算出 173/141/104 這組數字的指令或來源（例如 grep 哪個檔、看哪個 metric）。如果是用 issues_found 欄位算的，那是 Blue Agent 對 chart 的指控不是 Red 的動作——請確認。

### Q4: episodes JSON 裡 misleader_type='none' 佔 20.7% (943/4554)
看起來是 negative_sample_ratio: 0.2 設定的乾淨樣本（normal chart，不是 attack）。請確認這個解讀對不對：
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -c "
import json
from pathlib import Path
none_eps = []
for f in sorted(Path('logs/exp6sysopt_vl7b_adversarial_seed42/episodes').glob('episodes_epoch_*.json')):
    eps = json.loads(f.read_text())
    for e in eps:
        if e.get('misleader_type', '').lower() == 'none':
            none_eps.append(e)
            break
print(f'Sample none episode: {none_eps[0]}')"
```
看 detected/severity/strategy_combo 是不是都是 0/empty/['none']。

### Q5: 紅藍 agent attractor 真的換了嗎？
我的分析 (3611 個 attack episode):
- L2 top-1 combo: color_manipulation + truncated_axis (57.4%)
- exp5e 的 L2 top-1: baseline+color+truncated (56.5%)
- 表面上 attractor 從 3 件套變 2 件套，但這只是因為修1 把 BASELINE_MANIPULATION 從 y_axis.min_value 的 NoveltyClassifier signature 移除——實質的 chart_config 攻擊型態（改 color + 改 y_axis.min_value）完全沒變，share 從 56.5% → 57.4% (+0.9pp)，幾乎沒動。

請執行：
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY << 'PYEOF'
import json
from collections import Counter
from pathlib import Path

# Load all episodes by curriculum level
epoch_meta = {}
for f in sorted(Path('logs/exp6sysopt_vl7b_adversarial_seed42/epochs').glob('epoch_*.json')):
    d = json.loads(f.read_text())
    epoch_meta[d['epoch']] = d['curriculum_level']

l2_attacks = []
for f in sorted(Path('logs/exp6sysopt_vl7b_adversarial_seed42/episodes').glob('episodes_epoch_*.json')):
    eps = json.loads(f.read_text())
    if not eps:
        continue
    if epoch_meta.get(eps[0]['epoch']) != 2:
        continue
    for e in eps:
        if e.get('misleader_type', '').lower() != 'none':
            l2_attacks.append(e)

combos = Counter()
for e in l2_attacks:
    sc = e.get('strategy_combo') or [e.get('misleader_type')]
    types = sorted([s for s in sc if s and str(s).lower() != 'none'])
    if types:
        combos[tuple(types)] += 1

total = sum(combos.values())
print(f'L2 attack episodes: {total}')
print('Top 5 combos:')
for c, n in combos.most_common(5):
    print(f'  {100*n/total:.1f}%  ({n})  {" + ".join(c)}')
PYEOF
```
回報結果並確認 L2 top-1 確實是 color+truncated 57.4%。

## 6 個附加問題（如果 stdout log 還在的話）

```bash
LOG=<stdout log path>
echo "Q6 prompt rejection rate:"
grep -c "Rejected modification" $LOG
echo "Q7 freeform LLM call failures:"
grep -c "FreeForm LLM call failed" $LOG
echo "Q8 final novelty score distribution:"
grep "novelty_score" $LOG | tail -20
echo "Q9 LoRA finetune rounds completed:"
grep -c "LoRA fine-tune complete" $LOG
echo "Q10 curriculum advancement events:"
grep "Advancing curriculum\|Regressing curriculum\|level advanced" $LOG
echo "Q11 max GPU memory observed:"
grep -i "gpu.*memory\|cuda.*memory" $LOG | tail -5
```

## 交付格式
按 Q1-Q11 順序逐題回答。每題都要附 grep / ls 的實際 output（前 3-5 行就好），不要用記憶推測。

## 重要：你不要做的事
- 不要修改任何程式碼或 yaml
- 不要重新跑訓練
- 不要 commit 或 push
- 如果 vLLM server 還在跑可以保留，不需要 kill
```

---

## 給原始使用者（chwei9181@gmail.com）的提示

把上面 ``` ``` 框起來的整段複製，貼給 server 那台 Claude Code。Server claude 跑完後把每題的回答帶回給我，我會幫你判斷我的分析跟 server claude 之前的回報哪邊出問題、下一步怎麼修。

如果 server claude 同時把 stdout log（`logs/exp6sysopt/`）也拉成 zip 或 tar，可以順便一起帶回 Mac 給我做更深入分析。
