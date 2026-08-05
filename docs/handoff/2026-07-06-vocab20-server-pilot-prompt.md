# Server 執行 Prompt — Red 動作空間 12→20 擴充驗證＋pilot（exp33）

> 交付對象：GPU server 上的 Claude Code agent。
> 分支：`feature/expand-combo-vocab`（先 `git fetch && git checkout feature/expand-combo-vocab && git pull`）。
> 背景：本機已修復 8 種操縱器的渲染器缺口（12→20），以合成資料矩陣驗證（詳
> `docs/analysis/2026-07-06-combo-vocab-expansion-local.md`）。你的任務是在真實
> Misviz 池上覆核，重建冷啟動資料，跑一個單 seed pilot，與 exp30 正典結果對照。
> Python 一律用專案慣用的 conda 環境路徑。**每個 GATE 不過就停下回報，不要硬跑。**

## GATE 0 — 環境與回歸確認（CPU，~10 分鐘）
1. `pytest tests/agents/ tests/rendering/ -q`：除已知既有失敗（unknown_pattern_detector 2 項）外必須全過。
2. 抽 5 張乾淨 config（bar/line/scatter/pie/histogram 各一）渲染，與 main 分支渲染結果比對（本機已驗 sha256 一致；server matplotlib 版本若不同，允許像素級差異但不得有結構差異）。

## GATE 1 — 真實池驗證矩陣（CPU，~30 分鐘）
```
python experiments/red_combo/manipulator_validation_matrix.py \
  --out experiments/results/red_combo_stepC_matrix_realpool_vocab20.json
```
（不帶 `--synthetic`，用真實 MisvizDataPool。）

**通過標準**：
- 原 12 種全部 usable、格子數不少於原始 41 格（零回歸）
- 新 8 種中每一種至少在一個圖表類型 usable

**若有新類型未過**：從 `USABLE_COMBO_TYPES` 與 `USABLE_MANIPULATORS_BY_CHART_TYPE`
移除該類型（`src/agents/red_agent/combo_pipeline.py`，兩處都要改），記錄原因，
以剩餘類型繼續。**若原 12 種出現回歸：全面停止，回報，不進 GATE 2。**

特別覆核（本機報告 §4 的已知事項）：
- `chart_type_mismatch` 在負值表（池中約 6.6%）應為誠實 failure 而非 crash
- `area` 圖表類型上 `dual_axis` 是否有 2-數值欄案例可用（若真實池驗證通過，
  把 `dual_axis_manipulation` 加進 area 的 per-chart 清單）
- pie 基線 y-bounds quirk 未修（design 決策）：`area_size/pie`、`misrepresentation/pie`
  預期仍不過，屬預期內，不算回歸

## GATE 2 — 重建冷啟動 SFT（CPU/輕 GPU，~30 分鐘）
舊的 `data/red_combo_coldstart_sft.jsonl` 只涵蓋 12 種，必須重建讓 Red 從第一個
epoch 就會發出新類型的合法 JSON：
```
python experiments/red_combo/build_combo_coldstart_sft.py \
  --out data/red_combo_coldstart_sft_vocab20.jsonl
```
（腳本會從 GATE 1 之後的 USABLE_COMBO_TYPES 取樣；確認產出樣本中新 8 種的出現
比例合理——每種至少數十例、無單一類型 >30%。若腳本無 --out 參數，看它的輸出
路徑約定並對齊 exp33 config 的 `red_coldstart_sft_path`。）
跑冷啟動 SFT（沿 exp30 的冷啟動流程），解析成功率須 ≥99%。

## GATE 3 — Pilot 訓練（GPU，~1-2 小時）
```
config: experiments/configs/exp33_redcombo_vocab20_pilot.yaml
```
與 exp30 唯一差異＝實驗名/輸出路徑/冷啟動資料（已 diff 驗證），seed 42、
20 epochs，直接用 exp30 的既有跑法執行。

## GATE 4 — 對照分析與回報
與 exp30 seed42 正典結果（`experiments/results/exp30_redcombo_vlora_volmatched_seed42_*.json`）對照，重點指標：

| 維度 | 指標 | 預期方向 |
|---|---|---|
| Red 多樣性 | unique combos / type coverage（20 種中實際使用幾種）/ type entropy | 上升；新 8 種被實際選用 |
| Red 有效性 | 攻擊解析率（應維持 ~100%）、oracle severity 分布、對 Blue 的成功率 | 解析率不降；成功率不崩 |
| Blue 偵測 | 測試集 best-Youden BalAcc / AUC（與 exp30 的 0.744/0.828 warm-start、0.724/0.796 fresh 對照——exp33 是哪種起點就對照哪種） | 不顯著下降即算安全；上升是 bonus |
| 訓練穩定 | 無 collapse（confidence 分布、combo top-1 share） | 與 exp30 相當 |

**回報格式**：GATE 逐項結果 → 對照表（exp33 vs exp30）→ 新 8 種各自的
被選用次數與成功率 → 你的結論（擴充後訓練是否健康）。寫進
`docs/analysis/2026-07-XX-exp33-vocab20-pilot-result.md` 並 commit push 到本分支。

## 範圍紀律
- 這是論文的「附錄/未來工作前導驗證」定位：**不動論文正文的任何結果**，不改
  exp30 的任何輸出，不重跑 exp30。
- 只允許改：combo_pipeline.py 的類型清單（GATE 1 修剪時）、新資料檔、新結果檔、
  新分析文件。渲染器與 manipulator 程式碼不准再動（已凍結為本機驗證版）；若
  GATE 1 發現非修不可的 bug，停下回報。
- 所有 commit 留在 `feature/expand-combo-vocab` 分支。
