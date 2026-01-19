# 決策：Blue Agent LLM 推理模組設計

**日期**：2026-01-19
**Issue**：#25
**狀態**：已採用

## 背景

Blue Agent 需要整合多種分析結果（視覺、配置、數據）進行最終推理判斷，並生成人類可讀的解釋。這是讓 Blue Agent 從「偵測器」升級為「智慧評論者」的關鍵功能。

## 決策

採用**獨立的 LLMReasoner 模組**架構：

### 1. 模組設計

```python
class LLMReasoner:
    async def reason(
        self,
        visual_findings: Optional[VisualAnalysisResult],
        config_findings: Optional[List[DetectionIssue]],
        data_findings: Optional[List[DetectionIssue]],
    ) -> ReasoningResult:
        """整合多來源分析結果，進行最終推理"""
```

### 2. 資料結構

```python
@dataclass
class ReasoningResult:
    is_misleading: bool        # 最終判斷
    confidence: float          # 信心度 (0-1)
    explanation: str           # 人類可讀解釋
    detected_issues: List[str] # 問題類型列表
    recommended_action: str    # 建議行動
    reasoning_trace: str       # 推理過程追蹤
```

### 3. Prompt 設計

- **System Prompt**: 定義 LLM 角色為視覺化分析專家
- **Reasoning Prompt**:
  - 列出所有來源的發現
  - 要求評估嚴重程度和關聯性
  - 生成結構化 JSON 輸出

### 4. 雙層 Fallback 機制

```
LLM 推理
    ↓ (成功)
JSON 解析
    ↓ (失敗)
Fallback 規則推理 ← 基於實際 issues 計算
```

## 原因

### 為什麼需要 LLM 推理？

1. **綜合判斷**：規則引擎只能處理個別問題，LLM 可以理解問題之間的關聯
2. **可解釋性**：LLM 可以生成人類可讀的解釋，不只是問題列表
3. **靈活性**：可以處理模糊的邊界案例

### 為什麼採用獨立模組？

1. **關注點分離**：推理邏輯與偵測邏輯分開
2. **可測試性**：可以獨立測試推理模組
3. **可替換性**：未來可以替換不同的推理策略

### 為什麼需要 Fallback？

1. **穩健性**：LLM 可能返回非預期格式或失敗
2. **成本考量**：可在不使用 LLM 時仍能運作
3. **一致性**：確保總是有合理的輸出

## 影響

### 程式碼變更

1. **新增檔案**
   - `src/agents/blue_agent/reasoner.py` (~350 行)
   - `tests/agents/test_blue_agent_reasoning.py` (~540 行)

2. **修改檔案**
   - `src/agents/blue_agent/__init__.py` - 匯出新模組
   - `src/agents/blue_agent/agent.py` - 整合推理器

### API 變更

- `BlueAgent` 新增 `reasoner` 屬性
- `BlueAgentConfig.enable_llm_reasoning` 控制是否啟用
- `_aggregate_results()` 支援 LLM 推理

### 測試覆蓋

新增 22 個測試用例：
- LLMReasoner 核心功能：10 個
- Fallback 機制：2 個
- ReasoningResult 資料結構：1 個
- BlueAgent 整合：6 個
- 邊界案例：3 個

## 與其他模組的關係

```
視覺分析 (Issue #8) ────┐
                       │
配置分析 (Issue #9) ────┼──→ LLM 推理 (Issue #25) ──→ 最終結果
                       │
數據分析 (Issue #10) ───┘
                       ↓
              多模態融合 (Issue #11)
```

LLM 推理模組整合三層偵測結果，為 Issue #11 的多模態融合奠定基礎。

## 使用範例

```python
from src.agents.blue_agent import BlueAgent, BlueAgentConfig
from src.llm import OllamaClient

# 建立 LLM 客戶端
llm = OllamaClient()

# 啟用 LLM 推理
config = BlueAgentConfig(enable_llm_reasoning=True)
agent = BlueAgent(config=config, llm_client=llm)

# 偵測 - 會自動使用 LLM 推理
result = agent.detect(chart_image, chart_config, data)

# 結果包含人類可讀解釋
print(result.explanation)
```

## 效能考量

- **執行時間**：LLM 推理約 1-5 秒（取決於模型）
- **Fallback 時間**：< 10ms（純 Python 運算）
- **可停用**：`enable_llm_reasoning=False` 完全跳過 LLM

## 參考資料

- Issue #25: [M2] 實作 Blue Agent LLM 推理模組
- `CLAUDE.md`: 專案開發指南
- `src/agents/blue_agent/reasoner.py`: 實作檔案
- `tests/agents/test_blue_agent_reasoning.py`: 測試案例
