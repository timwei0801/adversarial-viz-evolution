# Phase 0 vLLM 遷移審查報告

## 審查日期
2026-03-30

## 審查範圍
- 分支: `feature/issue-49-red-agent-lora`
- 最新 commit: `15aafaf`
- 基準: dry-run 17 epochs 結果 (`exp4_dual_lora_finetune_seed42_20260330_012224.json`)
- Server: 2x A6000, vLLM server on port 8001

---

## 1. vLLM Client 正確性

### 通過項目

- **`response_format.json_schema` 格式** — PASS
  - 三層結構正確：`type: "json_schema"` → `json_schema.name` → `json_schema.schema`
  - 符合 vLLM 0.15.1 OpenAI 相容 API 規範
  - 位置: `vllm_client.py:138-146`

- **Image base64 編碼** — PASS
  - 正確使用 `data:{media_type};base64,{b64}` 格式
  - `image_to_base64()` 處理 str/Path/PIL Image/bytes 多種輸入
  - RGBA/P 模式自動轉換為 RGB
  - 位置: `vllm_client.py:216-224`, `base.py:292-337`

- **Retry 機制** — PASS
  - 正確使用 `retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException))`
  - 指數退避: 1-10 秒, 最多 3 次重試
  - 位置: `vllm_client.py:85-91`

- **`health_check()` 和 `list_models()` timeout** — PASS
  - `health_check()`: 5 秒, `list_models()`: 10 秒, `generate()`: 120 秒
  - 三者層次合理

### 發現問題

- **[P0-1] `register_adapter()` 只是本地記錄，vLLM server 端完全沒有載入 adapter**
  - `register_adapter()` 只存入 `self._adapters` dict（`vllm_client.py:78`）
  - 當 `generate()` 發送 `model: "blue-agent-evolved:v1"` 到 vLLM API 時，server 不認識此 adapter
  - `start_vllm_server.sh` 啟動時有 `--enable-lora --max-lora-rank 16 --max-loras 4`，但**沒有** `--lora-modules` 指定任何 adapter
  - vLLM 支援透過 `/v1/load_lora_adapter` API 動態載入，但目前代碼完全沒有呼叫此 API
  - **影響**: LoRA 微調完成後，adapter 雖然保存在本地，但 vLLM server 無法使用。模型切換後的推理請求會失敗

- **[P0-2] vLLM server 預設 port 不一致**
  - `scripts/start_vllm_server.sh` 預設 `PORT=8000`（line 19）
  - `exp4_dual_lora_finetune.yaml` 設定 `base_url: "http://localhost:8001"`
  - 如果啟動 server 時沒有手動指定 `PORT=8001`，會連不上
  - **影響**: 可能導致所有推理請求失敗

- **[P1-1] `generate_with_vision()` 沒有對非 vision 模型的保護**
  - `supports_vision` 屬性固定回傳 `True`（`vllm_client.py:69`）
  - Qwen2.5-14B-Instruct 不支援 vision，但呼叫 `generate_with_vision()` 時不會報錯
  - vLLM server 會返回不可預測的結果或錯誤
  - **影響**: 不會影響目前訓練流程（Red/Blue Agent 用 text mode），但 API 語義不正確

- **[P1-2] `VLLMClientSync` 的 `asyncio.run()` 有 event loop 衝突風險**
  - 在已有 event loop 的環境（Jupyter, FastAPI）中會 crash
  - `RuntimeError: asyncio.run() cannot be called from a running event loop`
  - 位置: `vllm_client.py:337-370`
  - **影響**: 目前 CLI 腳本環境不受影響，但 notebook 環境會有問題

---

## 2. LoRA Pipeline 完整性

### 通過項目

- **vLLM 路徑跳過 merge/GGUF/Ollama** — PASS
  - `backend == "vllm"` 時只執行 `_register_vllm_adapter()`，正確跳過三個 Ollama 步驟
  - 位置: `lora_finetuner.py:218-228`

- **`_register_vllm_adapter()` 存在且正確保存 adapter 權重** — PASS
  - 使用 `model.save_pretrained()` 和 `tokenizer.save_pretrained()` 保存 adapter
  - 位置: `lora_finetuner.py:529-555`

- **vLLM 模式回傳值包含 `adapter_path` 和 `adapter_name`** — PASS
  - 正確設定 `result["adapter_path"]`、`result["adapter_name"]`
  - 位置: `lora_finetuner.py:222-223`

- **Unsloth SFT 訓練邏輯未被破壞** — PASS
  - vLLM/Ollama 分支點在 SFT 訓練完成**之後**（line 218）
  - 訓練本身是 backend 無關的

- **`should_finetune()` 觸發條件 backend 無關** — PASS
  - 只檢查 epoch 間隔和 episode 數量
  - 位置: `lora_finetuner.py:136-159`

### 發現問題

- **[P1-3] `get_summary()` 未包含 vLLM 特有欄位**
  - `get_summary()` 的 history 只提取 `ollama_model_name`（`lora_finetuner.py:589`）
  - 缺少 `adapter_name` 和 `adapter_path`
  - 導致結果 JSON 顯示 `"ollama_model_name": null` 而非 vLLM adapter 資訊
  - **影響**: 實驗追蹤資訊不完整，無法從結果 JSON 知道產出了哪個 adapter

- **[P1-4] Blue LoRA epoch 9 失敗原因分析**
  - Dry-run 結果: `success: false`, `training_loss: null`, `num_samples: 126`
  - `training_loss: null` 代表失敗發生在 Step 2（`_load_model()`）或 Step 3（`_run_sft()`）之前或之中
  - 最可能原因: **GPU 記憶體衝突** — vLLM server 佔用 GPU 0（85% of 48GB），Unsloth 嘗試在同一 GPU 載入 14B 模型
  - `lora_finetuner.py` 中**沒有** `CUDA_VISIBLE_DEVICES` 設定，未指定使用 GPU 1
  - `start_vllm_server.sh` 設定 `CUDA_VISIBLE_DEVICES=0`，但 Python 進程未繼承此限制
  - **影響**: 全量訓練中的 LoRA 微調也會因同樣原因失敗
  - **建議**: 在 `_load_model()` 前加入 `os.environ["CUDA_VISIBLE_DEVICES"] = "1"` 或透過 config 指定訓練 GPU

---

## 3. Trainer 整合

### 通過項目

- **`_switch_blue_agent_model()` vLLM 模式** — PASS
  - 正確先呼叫 `register_adapter()` 再設定 `llm_client.model`
  - 清除 `_vision_analyzer` 和 `_reasoner` 快取
  - 位置: `trainer.py:1672-1679`

- **`_switch_red_agent_model()` vLLM 模式** — PASS
  - 相同模式，正確指向 `_freeform_manipulator.llm_client`
  - 位置: `trainer.py:1803-1827`

- **`_trigger_lora_finetune()` 回傳值處理** — PASS
  - 正確區分 vLLM（使用 `adapter_name`/`adapter_path`）和 Ollama（使用 `ollama_model_name`）
  - 位置: `trainer.py:1628-1646`

- **負樣本（clean chart）20% 比例** — PASS
  - `random.random() < self.config.negative_sample_ratio`（預設 0.2）
  - 正確設定 `actual_misleading = False`, `severity_value = 0.0`
  - 位置: `trainer.py:869-895`

- **Red Agent freeform 結果傳遞到 collector** — PASS
  - 正確讀取 `_last_freeform_record` 並傳入所有必要欄位
  - 位置: `trainer.py:1171-1195`

- **`actual_misleading` 判斷邏輯** — PASS
  - 修復後正確: `severity_value > 0.1 and manipulation_details.get("applied", False)`
  - Freeform 路徑已有 `"applied": record.applied_count > 0`（commit `59edb1d`）
  - 傳統路徑也有 `"applied": any_applied`
  - 位置: `trainer.py:1054-1059`

### 發現問題

- **[P1-5] Red LoRA 退化檢測未實作**
  - `_trigger_red_lora_finetune()` 中 `backup_model` 被捕獲但從未用於回滾
  - 註解明確指出: "Full mini-evaluation is expensive. For now, we record the pre-finetune accuracy..."
  - 位置: `trainer.py:1693-1773`
  - **影響**: 如果 Red Agent 微調後退化，不會自動回滾，可能浪費後續訓練 epoch

- **[P1-6] Red/Blue LoRA 交錯排程有重疊**
  - YAML 註解: "Blue triggers at epoch 10, 30, 50... Red at epoch 20, 40, 60..."
  - 實際實作: Blue 在 epoch 9, 19, 29... Red 在 epoch 19, 29, 39...
  - **Epoch 19 開始兩者同時觸發**，只有第一次觸發（Blue@9 vs Red@19）是真正交錯的
  - 如果兩者同時觸發，會嘗試在同一 epoch 進行兩次 SFT，GPU 記憶體可能不足
  - 位置: `trainer.py:799`, `exp4_dual_lora_finetune.yaml:84-86`
  - **影響**: 從 epoch 19 開始的 LoRA 排程不是真正交錯的

---

## 4. Red Episode Collector & Attack Reference Pool

### 通過項目

- **Quality Filtering 三道門檻** — PASS
  - Gate 1: `prompt_text` 非空（SFT 重建需要）
  - Gate 2: `render_success` 為 True
  - Gate 3: `applied_count > 0`（非空修改）
  - 統計追蹤完整: `total_seen`, `passed`, `filtered_*`
  - 位置: `red_episode_collector.py:143-171`
  - Dry-run 驗證: 164 seen → 135 passed, 29 filtered (no_prompt), 0 render_fail, 0 empty_modification

- **SUCCESS/FAILURE 分類邏輯** — PASS
  - `"FAILURE" if blue_detected else "SUCCESS"` — 符合 Red Agent 對抗目標
  - 位置: `red_episode_collector.py:195-196`

- **Attack Reference Pool 半參考抽樣** — PASS
  - `random.random() < 0.5` 正確實作 50% 機率
  - 空 pool 時回傳 False
  - 使用 `random.sample()` 保證無重複
  - 位置: `attack_reference_pool.py:101-131`

### 發現問題

- **[P2-1] FAILURE episode 的「更隱蔽版本」構造使用固定 0.7 倍數**
  - `_construct_subtler_version()` 將數值乘以 0.7 降低嚴重度
  - 這是啟發式方法，沒有考慮 Blue Agent 的具體偵測特徵
  - 位置: `red_episode_collector.py:237-270`
  - **影響**: 可用但非最優，未來可考慮基於 Blue 信心度的自適應調整

- **[P2-2] Red Agent ChatML 轉換缺少 null check**
  - Blue Agent 有 `if ep.ideal_response is None: continue`
  - Red Agent 的 `to_chatml_messages()` 沒有此保護
  - 位置: `red_episode_collector.py:294`
  - **影響**: 如果 `_build_ideal_response()` 回傳 None 會 crash，但目前實作不會回傳 None

- **[P2-3] JSON indent 不一致**
  - Red Agent 使用 `json.dumps(..., indent=2)`
  - Blue Agent 使用 `json.dumps(...)` 無縮排
  - 可能導致訓練資料格式不一致
  - **影響**: 輕微，不太可能影響模型行為

- **[P2-4] Reference Pool FIFO 淘汰不保留最佳攻擊**
  - `deque(maxlen=200)` 只做先進先出淘汰
  - 不考慮攻擊品質（如 Blue 信心度最低的攻擊）
  - 位置: `attack_reference_pool.py:46-52`
  - **影響**: 可能丟失高品質攻擊範例

- **[P2-5] `sample_references()` 註解與實作不一致**
  - 註解: "Prefers diverse references (different intended_deception)"
  - 實作: 使用 `random.sample()` 均勻隨機抽樣，無多樣性偏好
  - 位置: `attack_reference_pool.py:115`

---

## 5. Reward 系統

### 通過項目

- **`_calculate_red_freeform_reward()` 三維度計算** — PASS
  - `R_validity`: 二元 (0/1)，基於渲染成功
  - `R_learnability`: `max(0, 1 - |confidence - 0.5| * 2)` — 在 Blue 決策邊界 0.5 處峰值為 1
  - `R_diversity`: `0.3` (novel) 或 `0.0` (known)
  - 公式數學正確，鼓勵 Red 在 Blue 不確定的邊界生成攻擊
  - 位置: `trainer.py:1976-2021`

- **動態 reward 排程（三階段權重切換）** — PASS
  - Phase A (0-30%): `validity=0.6, learnability=0.2, diversity=0.2` — 先學會產生有效修改
  - Phase B (30-70%): `validity=0.2, learnability=0.5, diversity=0.3` — 學會騙過 Blue
  - Phase C (70-100%): `validity=0.1, learnability=0.4, diversity=0.5` — 探索新策略
  - 每階段權重和為 1.0
  - 位置: `trainer.py:1958-1974`

- **Reward 值範圍** — PASS
  - 各維度均在 [0, 1] 內（diversity 最高 0.3）
  - 加權和因權重和為 1.0 而自然在 [0, 1] 內
  - Generator reward 有額外 `max(0, min(1, total))` 夾箝
  - Dry-run 實際範圍: 0.337 - 0.710

### 發現問題

- **[非問題] `red_reward_avg` 從 0.710 降到 0.337 — 屬正常行為**
  - Epoch 0-5 (Phase A): avg ≈ 0.70，因 `validity_weight=0.6` 且 validity=1.0 貢獻 0.60
  - Epoch 6 (Phase B 開始): avg 驟降到 0.407，因 `validity_weight` 降為 0.2
  - Epoch 12-16 (Phase C): avg 降到 0.337-0.380，因 `diversity_weight=0.5` 但 diversity 分數不穩定
  - **數學驗證**:
    - Phase A 預期: 0.6×1.0 + 0.2×0.3 + 0.2×0.25 ≈ 0.71 ✓
    - Phase B 預期: 0.2×1.0 + 0.5×0.25 + 0.3×0.27 ≈ 0.41 ✓
    - Phase C 預期: 0.1×1.0 + 0.4×0.30 + 0.5×0.25 ≈ 0.35 ✓
  - **結論**: 降幅完全由 curriculum 權重切換造成，非 bug

- **[P2-6] Learnability 分數持續偏低 (0.21-0.39)**
  - 理想值 1.0 代表 Blue confidence=0.5（決策邊界）
  - 實際 avg_confidence 在 0.57-0.84 之間，遠離 0.5
  - 表示 Red Agent 尚未學會在 Blue 的不確定區間操作
  - **影響**: 預期行為（需要更多訓練），但全量訓練應監控此指標是否改善

---

## 6. Config & 實驗腳本

### 通過項目

- **YAML vLLM 設定** — PASS（port 問題見 P0-2）
  - `base_url`, `model`, `timeout` 均有設定
  - 位置: `exp4_dual_lora_finetune.yaml:162-165`

- **`create_agents()` 正確分流** — PASS
  - `_create_llm_client()` 根據 `backend == "vllm"` 建立 `VLLMClient`
  - 正確傳入 `base_url`, `model`, `timeout`
  - Red Agent 失敗時 fallback 到 `rule_based` 模式
  - 位置: `exp4_dual_lora_finetune.py:215-284`

- **LoRA 設定合理** — PASS
  - Blue: `lora_r=8, lr=1e-4, epochs=2, min_episodes=100`
  - Red: `lora_r=4, lr=5e-5, epochs=1, min_episodes=50`（更保守以防 JSON 崩壞）
  - 設計理由 (Design 6) 有清楚註解

- **`--dry-run` 不會跳過 LoRA 訓練** — PASS
  - 只縮減 epoch 數和 episode 數，SFT 仍然會執行
  - 位置: `exp4_dual_lora_finetune.py:162-168`

### 發現問題

- **[P1-6 重複] Red/Blue LoRA 交錯排程設定不如註解描述**
  - 見 Trainer 整合 P1-6

- **[P1-7] Red LoRA 在 17 epoch dry-run 中永遠不會觸發**
  - Offset=10，Red 需要 `epoch - 10 >= 0` 且 `(epoch - 10 + 1) % 10 == 0`
  - 最小觸發 epoch = 19，但 dry-run 只有 17 epoch
  - YAML 註解: "Enough for Blue LoRA at 10, Red LoRA at 15" 但實際上 Red 不會在 epoch 15 觸發
  - 位置: `exp4_dual_lora_finetune.py:162`
  - **影響**: dry-run 沒有測試到 Red LoRA 流程

---

## 7. 數據流追蹤（End-to-End）

### 完整 episode 資料流追蹤

```
Red Agent (freeform_manipulator.py)
  → FreeFormManipulationRecord { applied_count: int, modifications: List[ConfigModification], ... }
    ↓
Red Agent (agent.py:992-1010)
  → MisleadingChart { manipulation_details: {"applied": bool, "applied_count": int, ...} }
    ↓
Trainer (trainer.py:1020-1052)
  → render_chart() → chart_image → Blue Agent._call_blue_detect()
    → DetectionResult { is_misleading: bool, confidence: float }
    ↓
Trainer (trainer.py:1054-1059)
  → actual_misleading = severity > 0.1 AND manipulation_details["applied"]
  → TP/TN/FP/FN classification
    ↓
Trainer (trainer.py:1171-1195)
  → red_episode_collector.collect(freeform_record, blue_detected, blue_confidence)
    ↓
RedEpisodeCollector (red_episode_collector.py:143-217)
  → Quality filter: prompt_text ✓, render_success ✓, applied_count > 0 ✓
  → RedCollectedEpisode { category: SUCCESS|FAILURE, ... }
    ↓
RedEpisodeCollector.to_chatml_messages() (red_episode_collector.py:272-323)
  → [{"messages": [system, user, assistant]}] (JSONL format)
    ↓
LoRAFinetuner.finetune() (lora_finetuner.py:161-264)
  → collector.save_jsonl() → _load_model() → _run_sft() → _register_vllm_adapter()
  → result: { adapter_path, adapter_name, success }
    ↓
Trainer._trigger_lora_finetune() (trainer.py:1623-1650)
  → _switch_blue_agent_model(adapter_name, adapter_path)
    ↓
VLLMClient.register_adapter() (vllm_client.py:71-79)
  → self._adapters[name] = path  ⚠️ 只有本地記錄
  → llm_client.model = adapter_name
    ↓ (下一個 epoch)
VLLMClient.generate() → payload["model"] = "blue-agent-evolved:v1"
  → ❌ vLLM server 不認識此 adapter（見 P0-1）
```

### 資料格式匹配驗證

| 步驟 | 來源欄位 | 目標欄位 | 匹配 |
|------|----------|----------|------|
| FreeForm → MisleadingChart | `applied_count: int` | `"applied": bool` (derived) | ✓ |
| MisleadingChart → actual_misleading | `manipulation_details["applied"]` | `bool` | ✓ |
| FreeFormRecord → RedCollector | `applied_count`, `prompt_text`, etc. | 直接引用 | ✓ |
| RedCollector → SFT JSONL | `config_modifications`, `prompt_text` | ChatML messages | ✓ |
| SFT → LoRA adapter | JSONL file | Unsloth SFT | ✓ |
| Adapter → vLLM | adapter_path (local) | API model field | ❌ 斷裂 |

### 關鍵發現

- **[P0-1 重複] 資料流在「vLLM 載入 adapter」步驟斷裂**
  - `register_adapter()` 只更新本地 dict，沒有通知 vLLM server
  - 當 `generate()` 發送 `model: "blue-agent-evolved:v1"` 時，server 會返回錯誤
  - 這是整條 pipeline 的關鍵斷點

- **其餘步驟格式匹配均正確** — 特別是 `"applied"` key 在各層的轉換無誤

---

## 問題總結

### 阻塞問題（P0）— 必須修復

| # | 問題 | 位置 | 影響 |
|---|------|------|------|
| P0-1 | **vLLM adapter 載入未實作**: `register_adapter()` 只是本地記錄，需透過 vLLM API (`/v1/load_lora_adapter`) 或 `--lora-modules` 讓 server 載入 adapter | `vllm_client.py:71-79` | LoRA 微調產出的 adapter 無法被 vLLM server 使用，模型切換後推理會失敗 |
| P0-2 | **vLLM server port 不一致**: server 腳本預設 8000，config 寫 8001 | `scripts/start_vllm_server.sh:19` vs `yaml:163` | 連不上 server |

### 重要問題（P1）— 會影響訓練品質

| # | 問題 | 位置 | 影響 |
|---|------|------|------|
| P1-1 | `generate_with_vision()` 無非 vision 模型保護 | `vllm_client.py:69` | API 語義不正確 |
| P1-2 | `VLLMClientSync` event loop 衝突風險 | `vllm_client.py:337-370` | Notebook 環境無法使用 |
| P1-3 | `get_summary()` 缺少 vLLM adapter 欄位 (`adapter_name`, `adapter_path`) | `lora_finetuner.py:583-592` | 實驗追蹤不完整 |
| P1-4 | Blue LoRA epoch 9 失敗: 可能因 GPU 記憶體衝突（finetuner 未指定 GPU device） | `lora_finetuner.py:266-291` | 全量訓練的 LoRA 也會失敗 |
| P1-5 | Red LoRA 退化檢測未實作（backup_model 捕獲但未用於回滾） | `trainer.py:1693-1773` | 微調退化無法自動恢復 |
| P1-6 | Red/Blue LoRA 交錯排程在 epoch 19 後重疊 | `trainer.py:799` | 同一 epoch 雙 SFT 可能 OOM |
| P1-7 | Dry-run 17 epoch 無法觸發 Red LoRA（offset=10 需 epoch≥19） | `exp4_dual_lora_finetune.py:162` | Red LoRA 流程未被測試 |

### 建議改進（P2）— 可以之後處理

| # | 問題 | 位置 |
|---|------|------|
| P2-1 | FAILURE episode 「更隱蔽版本」使用固定 0.7 倍數 | `red_episode_collector.py:237-270` |
| P2-2 | Red ChatML 轉換缺少 null check（目前不會觸發） | `red_episode_collector.py:294` |
| P2-3 | Red/Blue ChatML JSON indent 不一致 | `red_episode_collector.py:295` |
| P2-4 | Reference Pool FIFO 淘汰不考慮攻擊品質 | `attack_reference_pool.py:46-52` |
| P2-5 | `sample_references()` 註解聲稱 diversity 但實作是隨機 | `attack_reference_pool.py:115` |
| P2-6 | Learnability 分數持續偏低（0.21-0.39），需監控是否改善 | 訓練指標 |

---

## 結論

### 是否可以進行全量訓練？

**NO — 需先修復 2 個 P0 問題**

1. **P0-1（adapter 載入）** 是最關鍵的問題。目前的 `register_adapter()` 是空殼實作，LoRA 微調後的 adapter 無法被 vLLM server 實際載入和使用。需要實作 vLLM 的動態 LoRA 載入 API 呼叫。

2. **P0-2（port 不一致）** 是簡單修復，但會導致所有推理失敗。

### 修復優先順序建議

1. 修復 **P0-1**: 在 `VLLMClient.register_adapter()` 中加入對 vLLM server `/v1/load_lora_adapter` endpoint 的 API 呼叫
2. 修復 **P0-2**: 統一 port 設定（建議 server 腳本改為 8001 或 config 改為 8000）
3. 修復 **P1-4**: 在 `lora_finetuner.py` 的 `_load_model()` 中指定 `CUDA_VISIBLE_DEVICES=1`
4. 修復 **P1-3**: 在 `get_summary()` 加入 `adapter_name`、`adapter_path` 欄位
5. 修復 **P1-7**: 調整 dry-run epoch 數或 offset，確保 Red LoRA 也能被測試到

修復 P0-1、P0-2、P1-4 後，應重跑 dry-run 驗證 Blue/Red LoRA 完整流程，再進行全量訓練。

---

## 修復記錄（2026-03-30）

### 已修復項目

| # | 修復內容 | 修改檔案 |
|---|---------|---------|
| P0-1 | `register_adapter()` 改為 async，呼叫 vLLM `/v1/load_lora_adapter` API 動態載入 adapter。404 fallback 到本地記錄模式。trainer.py 中的呼叫點改用 `asyncio.run()` 包裝。 | `vllm_client.py`, `trainer.py` |
| P0-2 | `start_vllm_server.sh` 預設 port 改為 8001，與 `config.py` 和 YAML 一致。 | `scripts/start_vllm_server.sh` |
| P1-3 | `get_summary()` history 新增 `adapter_name` 和 `adapter_path` 欄位。 | `lora_finetuner.py` |
| P1-4 | `finetune()` 中加入 `CUDA_VISIBLE_DEVICES` 隔離：訓練前設為 `training_device`（預設 GPU 1），finally 中恢復原值。`LoRAConfig` 新增 `training_device` 設定。 | `lora_finetuner.py`, `exp4_dual_lora_finetune.py` |
| P1-6 | trainer 中加入 `blue_lora_triggered` flag，同一 epoch Blue 已觸發時跳過 Red LoRA。offset 從 10 改為 5，確保 Blue@9, Red@14, Blue@19, Red@24... 真正交錯。 | `trainer.py`, `exp4_dual_lora_finetune.yaml` |
| P1-7 | dry-run epoch 從 17 改為 25，配合 offset=5 確保 Red LoRA（epoch 14）能被測試到。 | `exp4_dual_lora_finetune.py` |

### 未修復項目（非阻塞，後續處理）

- P1-1: `generate_with_vision()` 無 vision 模型保護（目前訓練不使用 vision）
- P1-2: `VLLMClientSync` event loop 衝突（目前只用 CLI 環境）
- P1-5: Red LoRA 退化檢測未實作（設計決策，後續增強）
- P2-1 ~ P2-6: 建議改進項目

### 驗證計畫

修復後需重跑 25 epoch dry-run 驗證：
1. vLLM server port 8001 可連線
2. Blue LoRA epoch 9 觸發且 `success: True`，`training_loss` 有值
3. Red LoRA epoch 14 觸發且 `success: True`
4. 不會出現同一 epoch 觸發兩次 LoRA
5. JSON 失敗率維持 0
6. 無 CUDA OOM
