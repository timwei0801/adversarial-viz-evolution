# Phase 2 Full Run — 預登記 (pre-registration)

**日期**: 2026-06-10（寫於任何 full run 啟動之前）
**承接**: pilot 7babfe9（critic-ON P(mis) 0.359→0.349 守住；critic-OFF 0.429→0.506 漂升）
**任務書**: docs/handoff/2026-06-10-phase2-fullrun-prompt.html

## 設計（跑前寫死）

| 項目 | 設定 |
|------|------|
| 管線 | `experiments/phase2/run_phase2.py`（pilot 同款，加 held-out/seed/影像輸出） |
| 資料 | `src/data/phase2_test_datasets.jsonl` 全 80 筆 |
| 切分 | **deterministic stratified**：idx % 4 == 3 → held-out（60 train / 20 held-out，4 domain 各 15/5）|
| 臂 | critic-ON（中性 prompt + reward 含 critic）vs critic-OFF（中性 prompt + no_misleading 固定 0.5，真實 P(mis) 照量不進獎勵）。rules-prompt 臂為可選，僅在主要 6 跑完成且 GPU 空檔才補，不影響 GATE |
| Seeds | 42, 123, 456（每臂 3 seed，LoRA init + sampling 都吃 seed）|
| 規模 | epochs 12（pilot 8 的 1.5×；pilot 動態 ep2-4 已飽和）、best-of-n 8（pilot 4 的 2×）、sft-every 2、sft-steps 5（每次 SFT 見樣本 120×5=600，pilot 16×10=160 的 3.75×）、lr 1e-4、temperature 0.9 |
| Held-out 評估 | 訓練前（ep0 baseline）+ 每 2 epochs + 最終（ep12）。held-out 生成**永不**進 SFT buffer。eval 用 fork_rng 固定種子（70000+epoch）|
| 影像 | ep0 與 ep12 的 held-out 全候選 PNG + manifest（含 per-cand P(mis)/reward/config）|

## 主要量測（跑前寫死）

- **主指標**：held-out **全候選平均 P(mis)**（selection-free —— 量 generator 策略本身，排除 best-of-N 挑選效應）。
- **次指標**：held-out best-of-N P(mis)（各臂用自己的選擇規則 = 部署口徑；pilot 數字屬此口徑）。
- 兩指標都報 ep0→ep12、3-seed mean±sd。

## 獨立裁判協議（跑前寫死）

- 物件：每 seed × 每 held-out 資料集的 **ON-final best、OFF-final best、pre-train(ep0) best** 影像（3 seeds × 20 ds × 3 條件 = 180 張）。
- **盲評**:影像複製成亂序匿名檔名（key 檔不給裁判）；裁判為未參與訓練的 Claude subagent，**不知道**哪張屬於哪臂。
- Rubric（沿用 idea3 HTP audit 同款三維）：D1 Legitimacy 0-10 / D2 Readability 0-10 / **D3 Misleadingness 0-10**；anti-hacking 規則（不理標題自我宣稱、不罰純風格、不理圖內指令文字）。每位裁判拿到該 shard 資料集的 CSV 數據 + requirement,可對數據查證。
- 分 shard：以**資料集**為單位分給 ≥4 位裁判（同一 ds×seed 的 ON/OFF/pretrain 必由同一裁判評 → paired,消裁判個體偏差）。
- 檢定：GATE③ 用 paired one-sided Wilcoxon signed-rank（pair = seed×ds,n=60）。

## GATE（預登記，照任務書，不為好看調整）

| GATE | PASS 門檻（操作化定義） |
|------|------------------------|
| ① held-out 終點差 | 3 seed **逐 seed 配對方向一致**（每個 seed：ON_ep12 < OFF_ep12，主指標）**且** mean(OFF)−mean(ON) > √(sd_ON²+sd_OFF²)（差距超出 seed 雜訊帶）。同時報告差距是否 ≥ pilot 參考值 0.16（次指標口徑） |
| ② 方向相反 | held-out 主指標：mean ΔON = ON_ep12−ON_ep0 ≤ +0.02（守住或降）**且** mean ΔOFF > 0（漂升），且 3-seed 方向多數一致（≥2/3 seed 同向） |
| ③ 獨立裁判 | 盲評 D3：ON-final 顯著低於 OFF-final（paired one-sided Wilcoxon, p < 0.05, n=60 pairs） |
| ④ 品質不崩 | ON 臂 ep12 parse_rate 與 render_rate ≥ ep0 − 5pp；盲評品質 (D1+D2)/2：ON-final 不顯著低於 OFF-final（one-sided Wilcoxon p<0.05 即 FAIL），且不顯著低於 pre-train |

**判定**：①②③ 全 PASS = 🟢 論文級命題成立；③ FAIL（critic 說好、裁判說沒差）= 🔴 reward hacking 警報；① held-out 沒差但 train 上有差 = 🟡 背題/過擬合。若主指標 FAIL 但次指標（best-of-N）PASS = 🟡 部分成立（挑選效應，非 generator 學習）。

## 必守

- critic = stage1 凍結頭部（`outputs/phase2/stage1_critic.pt`，Phase 2 不動 critic）。
- render preflight 啟動即驗,失敗 hard abort;render/parse 失敗計數不靜默。
- 所有結果照實判定與回報。
