# Known Issues

## Issue #14 - Phase 1 GPU 訓練 (2026-02-10)

### KI-001: run_experiment.py 未注入 LLM 到 Blue Agent

- **發現時間**: Part B GPU 訓練啟動時
- **嚴重度**: High（導致 Blue Agent 不使用 LLM 推理）
- **狀態**: 已修復
- **描述**: `run_experiment.py` 原始版本直接使用預設 Agent 建構，未根據 YAML config 中的 `llm_backend` 設定建立 OllamaClient 並注入 Blue Agent。導致訓練時 Blue Agent 僅使用規則引擎，不呼叫 LLM。
- **修復**: 新增 `create_agents()` 方法，根據 config 建立帶 LLM 的 agents。
- **根因**: Part A 僅用 mock agent 測試，未涵蓋真實 LLM 整合路徑。

### KI-002: Exp 4 Grid Search 無法套用 Nested Config

- **發現時間**: Exp 4 首次執行時
- **嚴重度**: High（導致超參數搜索無效）
- **狀態**: 已修復
- **描述**: `run_experiment.py` 的 kwargs override 僅處理 `TrainerConfig` 頂層屬性，無法套用到 nested 的 `CurriculumConfig`（如 `advance_patience`）和 `RewardConfig`（如 reward weights）。
- **修復**: 在 `run_experiment()` 中新增 nested config override 邏輯，處理 `curriculum_params`、`threshold_preset` 和 `reward_preset`。
- **根因**: 原始設計未考慮 grid search 參數可能映射到巢狀 dataclass。

### KI-003: CLAUDE.md Python 路徑不適用於 Linux 伺服器

- **發現時間**: GPU 伺服器首次設定時
- **嚴重度**: Low（僅影響開發體驗）
- **狀態**: 待處理
- **描述**: `CLAUDE.md` 中的 Python 環境路徑為 macOS 格式 (`/Users/weiqihong/miniconda3/envs/adviz/bin/python`)，在 GPU 伺服器上路徑為 `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python`。
- **建議**: 考慮使用 `conda run -n adviz` 或環境變數取代硬編碼路徑。

### KI-004: Ollama CLI snap 限制

- **發現時間**: Exp 3 下載額外模型時
- **嚴重度**: Low（有 workaround）
- **狀態**: 已 workaround
- **描述**: GPU 伺服器上 `ollama pull` 命令因 snap 沙箱限制無法存取 `/mnt/nfs/` 外的 home 目錄，導致下載失敗。
- **Workaround**: 改用 Ollama HTTP API (`curl http://localhost:11434/api/pull`) 下載模型。

### KI-005: Exp 3 未包含 API 模型對比

- **發現時間**: Exp 3 設計階段
- **嚴重度**: Medium（研究完整性）
- **狀態**: 待處理
- **描述**: 原設計 Exp 3 應比較 Ollama vs Anthropic Claude vs OpenAI GPT-4，但 GPU 伺服器無 API Keys，改為比較 3 個 Ollama 本地模型。
- **建議**: 後續可在有 API Key 的環境補充 API 模型對比實驗。

### KI-006: Part A dry-run 結果汙染分析報告

- **發現時間**: 品質檢查時
- **嚴重度**: High（導致分析報告結論錯誤）
- **狀態**: 已修復
- **描述**: `experiments/results/exp1_baseline_20260206_173702.json` 為 Part A 時期的 dry-run（3 epochs, 4.8 秒, Level 1），被 `analyze_results.py` 納入計算，導致報告出現兩筆 `exp1_baseline`，且 "Best Configuration" 錯誤指向 dry-run 的 1.000 accuracy（實為 Level 1 無意義結果）。
- **修復**: 將 dry-run JSON 移至 `experiments/results/archived/`，重新執行分析產生乾淨報告。
- **根因**: 分析腳本讀取 `results/` 下所有 JSON，未區分正式實驗與 dry-run。
- **建議**: 未來考慮在結果 JSON 加入 `is_dry_run` 標記，或在分析腳本加入過濾邏輯。

## Issue #28 - 外部 Benchmark 評估 (2026-03-06)

### KI-007: BaseAgent.load_checkpoint 未保留 subclass config type

- **發現時間**: Issue #28 外部 Benchmark 評估時
- **嚴重度**: Medium（導致 BlueAgentConfig 特有欄位丟失）
- **狀態**: 已修復
- **描述**: `BaseAgent.load_checkpoint()` 使用 `AgentConfig.from_dict()` 還原 config，但此方法只建立 base class `AgentConfig` 實例，導致 subclass（如 `BlueAgentConfig`）的特有欄位（`fusion_visual_weight`、`confidence_threshold` 等）在載入 checkpoint 後丟失為預設值。後續存取這些欄位時會引發 `AttributeError`。
- **修復**: 將 `AgentConfig.from_dict(checkpoint["config"])` 改為 `type(self.config).from_dict(checkpoint["config"])`，使用實際 config subclass 來還原。
- **根因**: 原始設計未考慮 `AgentConfig` 有多個 subclass（`BlueAgentConfig`、`RedAgentConfig` 等）。

## Issue #41 - Phase 1 負樣本修正與實驗重跑 (2026-03-16)

### KI-008: Blue Agent Accuracy ~56%（接近隨機猜測）

- **發現時間**: Issue #41 修正後 server 重跑實驗
- **嚴重度**: Critical（影響論文核心假說）
- **狀態**: 待開新 issue 處理
- **描述**: Issue #41 修正了 Precision 永遠 = 1.0 的虛假指標問題（訓練從未包含正常圖表，導致 FP = 0）。修正後的真實指標顯示 Blue Agent accuracy 只有 ~56%，遠低於修正前報告的 94%。
- **實驗數據**:
  - Exp1 baseline (3-seed avg): Accuracy 0.560, Precision 0.560, Recall 0.745, F1 0.639
  - Exp2 with_curriculum (3-seed avg): Accuracy 0.547, Precision 0.533, Recall 0.767, F1 0.639
  - Exp2 without_curriculum (3-seed avg): Accuracy 0.553, Precision 0.568, Recall 0.759, F1 0.649
  - 三組實驗差異不大，curriculum 效果不明顯
  - Curriculum 始終卡在 Level 1
- **影響**:
  - 論文 H1（Blue Agent 超越 GPT-4V）目前無法支撐
  - 56% accuracy 接近隨機猜測，需要顯著改善
- **可能原因**:
  1. LLM 推理能力瓶頸（qwen2.5:14b 對視覺化誤導理解力不足）
  2. LLM-based agent 訓練信號太弱（無法直接梯度更新）
  3. 負樣本多樣性不足（只有簡單 bar chart）
  4. Prompt 設計可能需要優化
- **建議**: 開新 issue 進行系統性分析與改善

## Issue #thesis-demo - 論文展示型實驗驗證 (2026-06-20)

### KI-009: Blue critic 對未見渲染器 (D3.js) 泛化崩潰 → Future Work

- **發現時間**: item4 (D3 渲染器泛化測試) 結果驗證
- **嚴重度**: Medium（不影響核心結論，但為藍方真實弱點，列入論文 Future Work）
- **狀態**: 保留結果，列為 Future Work（不修，未來研究方向）
- **描述**: 藍方 critic (stage1_critic_r5) 在「同一 spec、唯一變因=渲染器」的測試中，對訓練看過的 matplotlib/plotly 能正常分辨誠實/誤導，但對**從未見過的 D3.js 渲染器整個崩潰**——不是退化，是失效。
- **實驗數據** (42 對 honest/misleading，`data/thesis_demos/d3/d3_renderer_result.json`):
  - matplotlib (train): 誠實圖 pmis 中位 0.051，誤導圖 0.526 → 分得開
  - plotly: 誠實圖 pmis 中位 0.029，誤導圖 0.574 → 分得開
  - **D3 (未見過): 誠實圖 pmis 中位 0.999、誤導圖 1.000 → 兩者幾乎無法區分**
  - D3 誠實圖 42/42 (100%) 在部署門檻 τ=0.853 下被誤判成誤導
  - 部署 BalAcc @τ = 0.500（等於亂猜）；AUC 0.730 為**指標假象**（誤導 0.999 vs 誠實 0.996 只差 0.003）
  - 鐵證：同一張誠實長條圖，mpl 打 0.021 / plotly 0.023 / **D3 0.970**（只換工具即暴衝，圖內容相同且視覺乾淨）
- **根因分析**:
  - 並非 PNG 讀取問題（D3 PNG 已確認為正常乾淨圖）
  - 藍方 = 凍結 vision encoder + 訓練 head；訓練只見過 matplotlib/plotly 的渲染風格
  - D3 的字體/線條/抗鋸齒/座標軸樣式落在 encoder 的分布外 (distribution shift)，head 在陌生特徵區無腦輸出高分
  - 藍方有一部分是在認「渲染筆觸像不像訓練資料」，而非純粹理解圖表語意
  - 與 item3 同一病根：藍方對「分布外視覺風格」過敏（item3 是陌生畫風的真實圖，item4 是陌生渲染器）
- **論文定位**: 列為 Future Work——藍方對未見渲染器的泛化是開放問題。可能解法：訓練時混入多渲染器資料 (render augmentation)、或解凍部分 encoder 做風格不變的表徵學習。這是誠實的負面結果，展現對方法侷限的自我批判。
- **建議**: 結果保留於 item4 HTML 與本檔，不修模型；未來若擴充訓練資料分布再回頭驗證
