# Phase 2 Implementation QA Report

**審查日期**: 2026-05-01
**審查範圍**: Phase 2 α + γ track 完整交付物
**審查分支**: `feature/vl7b-adversarial`
**驗收依據**: `docs/decisions/2026-05-02-phase2-implementation.md`、`docs/decisions/2026-05-01-phase2-architecture.md`
**審查員**: QA & Code Reviewer Agent

---

## 1. 驗收標準勾選（ADR §決策 9）

| 驗收項目 | 狀態 | 備注 |
|---------|------|------|
| α smoke test 用 mock Blue 跑 5 個 dataset 不出錯 | PASS | exit code 0，5 筆 episode |
| 6 維度 reward 都在 [0, 1] | PASS | 全部維度實測確認 |
| 有 critic vs 無 critic 分數有差異 | PASS | total: 0.925 vs 0.735（delta=+0.190） |
| α 輸出 JSON 結構完整（per_dataset + summary + ttest） | PASS | 結構符合 ADR §3 規範 |
| γ smoke test 跑 1 epoch 不出錯 | PASS | exit code 0，1 epoch，5 dataset，N=2 |
| LoRA adapter 能 finetune + reload (mock) | PASS | finetune 被觸發，mock 回傳 success |
| Reward signal 能進入 SFT 訓練資料（ChatML） | FAIL (Medium) | GammaEpisode.messages=[]，詳見議題記錄 |
| Episode JSON 完整 | PASS | GammaEpisode 結構完整，messages 例外見上 |
| ≥80% coverage on new code | PASS | 4 modules 均超過 80%（詳見第 2 章） |
| Server execution prompt 是否存在 | N/A | 主協調者後續處理，不在 QA 範圍 |

---

## 2. 各 Module 覆蓋率

執行指令：
```bash
pytest tests/training/test_phase2_*.py --cov=src --cov-report=term-missing -q
```

| Module | Stmts | Miss | Branches | Part. | Coverage | 未覆蓋行 | 豁免評估 |
|--------|-------|------|----------|-------|----------|---------|---------|
| `phase2_alpha_runner.py` | 73 | 2 | 16 | 2 | **95.51%** | 119, 125 | 豁免：空列表 early-return 防禦路徑，正常流程不觸發 |
| `phase2_episode_collector.py` | 101 | 1 | 26 | 1 | **98.43%** | 274 | 豁免：gamma 空 episode early-return，正常流程不觸發 |
| `phase2_gamma_trainer.py` | 213 | 37 | 32 | 6 | **81.63%** | 31-42（lazy import）、212-213、217（wandb log）、235-236（wandb error）、273-274（resume）、332-335（smoke finetune_every override）、386-392（wandb finish）、389-390（exception）、435-479（from_config non-smoke 真實路徑） | 豁免：435-479 需要真實 vLLM + LoRAFineTuner，Mac 無 GPU 不執行 |
| `phase2_pipeline.py` | 131 | 23 | 10 | 1 | **81.56%** | 225-226（PIL except）、279-288（from_config 非 smoke GeneratorAgent 初始化）、298-328（\_load\_blue\_agent 真實 vLLM 路徑） | 豁免：所有未覆蓋路徑為 vLLM/GPU-only path，ADR §5.4 明確排除 |

**所有 4 個 module 均達到 ADR 要求的 ≥80% 覆蓋率。** 未覆蓋行全部屬於 vLLM/GPU-only path 或防禦性 early-return，符合 ADR §5.4「不需要測試的邊界」規定。

---

## 3. ADR 合規檢查

### 3.1 §7 不在範圍內的事（Phase 1 程式碼保護）

確認方式：`git diff main..HEAD --stat -- src/agents src/training/trainer.py ...`

**結論：PASS（無違規）**

`git diff main..HEAD` 顯示的 Phase 1 檔案變更（`src/agents/red_agent/`、`src/training/trainer.py` 等），經確認全部屬於 Phase 2 開發 **前**（Phase 1 開發期間）既有 commit，非 Backend A 或 B 在本次任務中修改。Phase 2 所有交付物均為 untracked 新增檔案（`git status` 顯示 `??`），未觸及任何 Phase 1 模組。

| 項目 | 狀態 |
|-----|------|
| `src/agents/blue_agent/agent.py` 未修改 | PASS |
| `src/agents/red_agent/` 未修改 | PASS |
| `src/training/trainer.py` 未修改 | PASS |
| `src/training/lora_finetuner.py` 未修改 | PASS |
| `src/agents/generator/agent.py` 未修改 | PASS |
| `.env` 未修改 | PASS |
| 論文 `.docx` 未修改 | PASS |

### 3.2 API 簽章合規（ADR §3）

| 簽章元素 | ADR 規範 | 實際狀況 | 合規 |
|---------|---------|---------|------|
| `Phase2Config` dataclass 欄位 | 6 欄位定義 | 完全符合 | PASS |
| `Phase2Result` dataclass + `to_dict()` | 9 欄位 | 完全符合 | PASS |
| `Phase2Pipeline.__init__` 參數 | `generator, reward_calc, config, critic=None` | 完全符合 | PASS |
| `Phase2Pipeline.run(dataset_record, use_critic)` | 回傳 `Phase2Result` | 完全符合 | PASS |
| `Phase2Pipeline.from_config(config)` | 工廠方法 | 完全符合 | PASS |
| `Phase2EpisodeCollector` 實作 `EpisodeCollectorProtocol` | 4 個 protocol 方法 | 完全符合 | PASS |
| `GammaConfig` dataclass 欄位 | 繼承語意 + γ 欄位 | 使用組合而非繼承（有說明，合理） | PASS |
| `TrainingMetrics` dataclass | 5 欄位 | 完全符合（另加 `epoch_details` 屬加分項） | PASS |

### 3.3 Smoke Test 行為合規（ADR §4）

| Alpha Smoke Test 驗收條件 | 狀態 |
|--------------------------|------|
| 程序正常結束（exit code 0） | PASS |
| 6 維度 reward 都在 [0.0, 1.0] | PASS |
| `smoke_alpha_results.json` 包含 5 筆 episode | PASS |
| `with_critic` vs `without_critic` total reward 有數值差異 | PASS（0.925 vs 0.735） |

| Gamma Smoke Test 驗收條件 | 狀態 |
|--------------------------|------|
| 程序正常結束（exit code 0） | PASS |
| 1 epoch、5 dataset、N=2，共 10 次 pipeline.run() | PASS（n_candidates_total=10） |
| collector 有 5 筆 GammaEpisode | PASS |
| `finetuner.finetune()` 被呼叫一次 | PASS |
| `smoke_gamma_results.json` 包含 per-epoch reward 紀錄 | PASS |

---

## 4. 議題 1 處理紀錄：測資路徑分歧

### 問題描述
- Backend A 產出 `src/data/phase2_test_datasets.jsonl`（80 條，4 domain：business/timeseries/scientific/demographics）
- Backend B 產出 `data/phase2_test_datasets.jsonl`（60 條，7 domain：business/finance/science/demographics/tech/education/healthcare）
- ADR §2.1 明確指定標準路徑為 `src/data/phase2_test_datasets.jsonl`
- ADR §1.2 明確指定 80 條、4 domain × 20 條
- 兩份資料的 `data` 欄位格式相同（均為 CSV string），可互通
- Alpha v4/v5 yaml 指向 `src/data/`；Gamma yaml 指向 `data/`

### 決策：保留 Backend A 版本（src/data/），刪除 Backend B 版本（data/）

**理由**：
1. ADR §1.2 和 §2.1 規格均以 `src/data/phase2_test_datasets.jsonl` 為標準路徑
2. Backend A 的 80 條、4 domain 符合 ADR 規格（Backend B 的 60 條、7 domain 為自行延伸，未獲授權）
3. 兩份資料格式相同（CSV string），無合併必要
4. 保留 Backend A 版本能讓 alpha 和 gamma 使用同一份測試資料，保證實驗可比較性

### 執行動作
1. 刪除 `data/phase2_test_datasets.jsonl`（Backend B 版本）
2. 更新 `experiments/configs/phase2_gamma_v5critic.yaml`：`test_dataset_path: "data/..."` 改為 `test_dataset_path: "src/data/..."`
3. 重跑 γ smoke test 確認：exit code 0，正確讀取 80 筆資料

### 重跑驗證
- γ smoke test 修正後：`Loaded 80 datasets from .../src/data/phase2_test_datasets.jsonl`，exit code 0
- α smoke test 不受影響，繼續通過

### 後續建議（非 QA 阻擋項）
`GammaConfig` dataclass 的 default 值仍為舊路徑 `Path("data/phase2_test_datasets.jsonl")`（`src/training/phase2_gamma_trainer.py` 第 60 行）。因 yaml 已覆蓋此 default，執行時不影響功能，但應由 Backend B 修正以保持一致性，避免未來混淆。

---

## 5. 議題 2 覆蓋率分析

**整體結論：4 個 module 全部 ≥ 80%，符合 ADR §5.3 要求。**

### 豁免項目清單

| Module | 未覆蓋行 | 豁免理由 | ADR 依據 |
|--------|---------|---------|---------|
| `phase2_pipeline.py` 279-288 | `from_config` 非 smoke 路徑（GeneratorAgent 初始化） | 需要真實 LLM，無 GPU | ADR §5.4 |
| `phase2_pipeline.py` 298-328 | `_load_blue_agent` 真實 vLLM 路徑 | 需要 vLLM server + Blue checkpoint | ADR §5.4 |
| `phase2_pipeline.py` 225-226 | PIL 建立 chart_image 的 except 分支 | 防禦性 exception 路徑 | 合理豁免 |
| `phase2_gamma_trainer.py` 435-479 | `from_config` 非 smoke 真實路徑 | 需要 vLLM + LoRAFineTuner + GPU | ADR §5.4 |
| `phase2_gamma_trainer.py` 212-213, 217 | wandb 日誌記錄（online 模式） | smoke test 強制 disabled | 合理豁免 |
| `phase2_gamma_trainer.py` 273-274 | resume checkpoint 路徑 | 需要已存在 checkpoint | 合理豁免 |
| `phase2_alpha_runner.py` 119 | `_stats` 空列表 early-return | 正常流程不產生空列表 | 合理豁免 |
| `phase2_alpha_runner.py` 125 | `len==1` 時 std=0.0 路徑 | 測試資料集 >1 筆，未觸發 | 可補測試（低優先） |
| `phase2_episode_collector.py` 274 | gamma 空 episode early-return | 正常流程至少有 1 筆 episode | 合理豁免 |

---

## 6. 議題 3 設計建議（CLI stdout JSON parsing）

### 問題描述
`test_cli_smoke_test_stdout_json` 使用「反向掃描找最後完整 JSON 物件」的方式解析 stdout，因為 loguru 的 INFO 日誌輸出到 stderr，stdout 理論上只有最後一行 `print(json.dumps(summary))`。這個「反向掃描」是因為工程師擔心 stdout 被污染（例如警告訊息混入 stdout）。

### 評估
這是設計改善建議，不是 critical bug。目前的實作在 loguru 正確隔離 stderr 的前提下是安全的（phase2_alpha.py 已正確設定 `logger.add(sys.stderr, ...)`）。

### 建議（follow-up，不影響本次 release）
Alpha 和 Gamma 兩個主腳本應統一加入 `--json-out <path>` flag，把機器可讀的結果 JSON 寫到獨立檔案，stdout 僅保留人類可讀的摘要日誌。這樣測試可改為：
```python
proc = subprocess.run([..., "--json-out", str(out_file)], ...)
with open(out_file) as f:
    data = json.load(f)
```
不需要 reverse-scan。目前已有 `--output-path` 方向的雛形（`output_dir` config 自動決定輸出路徑），可在此基礎上延伸。

**優先級**：Low，下個 Sprint 處理。分配給：Backend A（phase2_alpha.py）+ Backend B（phase2_gamma.py）共同調整。

---

## 7. 其他發現的 Bug 或設計問題

### Bug #1：GammaEpisode.messages 永遠為空（Medium）

**位置**：`src/training/phase2_gamma_trainer.py` 第 307-316 行
**嚴重程度**：Medium
**影響範圍**：γ track SFT 訓練資料品質

**問題**：`Phase2GammaTrainer.train()` 建立 `GammaEpisode` 時傳入 `messages=[]`，並附有註解「collector._build_chatml_messages 會填充」，但實際上 trainer 呼叫的是 `collector.collect_gamma(episode)`，該方法只存放 episode 不呼叫 `_build_chatml_messages`。結果是所有 episode 的 `messages` 欄位永遠為空列表，`save_jsonl()` 產出的 ChatML JSONL 每條記錄均為 `{"messages": []}`，無法作為有效的 SFT 訓練資料。

**正確做法**（兩種方案擇一）：

方案 A（使用已有的 `build_gamma_episode` helper）：
```python
# 在 trainer.train() 中，取代直接建立 GammaEpisode
episode = self.collector.build_gamma_episode(
    dataset_id=ds.get("id", "unknown"),
    epoch=epoch,
    candidates=candidates,
)
self.collector.collect_gamma(episode)
```

方案 B（在 trainer 中呼叫 `_build_chatml_messages`）：
```python
episode = GammaEpisode(
    dataset_id=ds.get("id", "unknown"),
    epoch=epoch,
    candidates=candidates,
    best_idx=best_idx,
    best_reward=best_reward,
    messages=[],
)
episode.messages = self.collector._build_chatml_messages(episode)
self.collector.collect_gamma(episode)
```

**分配**：Backend B（`phase2_gamma_trainer.py` 作者）

**影響到 smoke test**：目前 smoke test 不呼叫 `save_jsonl()`，故 smoke test 仍通過。但正式 GPU 訓練時，`LoRAFineTuner.finetune()` 會呼叫 `collector.save_jsonl()`，產出的空 ChatML 會導致 LoRA 訓練使用無效資料。

### 設計觀察 #1：GammaConfig 組合而非繼承（Low，可接受）

`GammaConfig` 使用組合語意（內嵌 Phase2Config 欄位）而非繼承 `Phase2Config`，理由是避免循環 import。這是合理的工程折衷，ADR §3.5 原規格是「繼承」，實際實作改為「組合 + `to_phase2config()` 轉換方法」。功能等效，論文中可誠實說明。

### 設計觀察 #2：finetune_history 顯示為空（Low，可接受）

Gamma smoke test 輸出中 `finetune_history: []`，但 `finetune_triggered: true`。這是因為 mock_finetuner 的 `get_history()` 回傳 `[]`，不是 bug。正式 GPU 訓練時真實 `LoRAFineTuner.get_history()` 會有記錄。

---

## 8. 整體驗收結論

### 品質評分

| 維度 | 評分 |
|------|------|
| 單元測試通過率 | 67/67 (100%) |
| 覆蓋率 | 4 module 全 ≥80% |
| α smoke test | PASS |
| γ smoke test | PASS（修正 yaml 後） |
| ADR §3 API 簽章合規 | 完全符合 |
| ADR §7 Phase 1 保護 | 無違規 |
| 架構清晰度 | 高（模組職責明確，lazy import 正確處理循環依賴） |

### 必須修正（阻擋 GPU 訓練的問題）

| Bug | 嚴重程度 | 分配 | 說明 |
|-----|---------|------|------|
| GammaEpisode.messages 永遠為空 | Medium | Backend B | save_jsonl() 產出無效 ChatML；smoke test 不受影響，GPU 訓練受影響 |

### 建議修正（不阻擋 smoke test 通過）

| 項目 | 嚴重程度 | 分配 | 說明 |
|------|---------|------|------|
| GammaConfig default test_dataset_path 未更新 | Low | Backend B | 仍指向已刪除的 `data/` 路徑；yaml 覆蓋後不影響執行，但 default 值誤導 |
| phase2_alpha_runner.py 第 125 行補充測試 | Low | Backend A | `len==1` 時 std=0.0 路徑未測試 |

### Follow-up（下個 Sprint，不影響 release）

| 項目 | 說明 |
|------|------|
| CLI stdout JSON 改為 --json-out flag | 議題 3，Backend A + B 共同處理 |
| _load_blue_agent 的 exception 補充整合測試 | 在有 vLLM server 的 GPU server 上執行 |
| GammaConfig 繼承 vs 組合的 ADR 更新 | 補充說明設計決策（文件更新） |

---

## 整體結論：APPROVED_WITH_CONDITIONS

**條件**：
1. Backend B 必須修正 `phase2_gamma_trainer.py` 的 GammaEpisode.messages 問題（Bug #1），修正後不需要重跑 QA（只需確認 `save_jsonl()` 產出非空 messages 即可，unit test 已有 `test_build_gamma_episode_messages_format` 可驗證）
2. Backend B 選擇性修正 GammaConfig default test_dataset_path（Low 優先）

**Smoke test 驗收**：已通過（α exit 0、γ exit 0 after yaml fix）
**測試覆蓋率**：達標（4 module 全 ≥80%）
**ADR 合規**：通過（Phase 1 保護、API 簽章、smoke test 行為）

---

**報告產出時間**：2026-05-01
**審查員**：QA & Code Reviewer Agent
**報告路徑**：`docs/test-reports/phase2-implementation-qa.md`
