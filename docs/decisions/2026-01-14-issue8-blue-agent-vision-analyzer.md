# 決策：Blue Agent 視覺分析模組架構

**日期**：2026-01-14
**Issue**：#8
**狀態**：已採用

## 背景

Blue Agent 需要能從圖表圖片中偵測誤導性設計，實現「黑盒」模式的偵測能力（僅有圖片，無配置資訊）。

## 決策

採用 **LLM Vision（Claude Vision）驅動的視覺分析架構**：

1. **新增獨立的 `vision_analyzer.py` 模組**
   - 專門處理視覺分析邏輯
   - 包含結構化的 Prompt 模板
   - 支援整體分析和針對性分析（軸、3D、顏色）

2. **採用 JSON 結構化輸出**
   - LLM 回傳 JSON 格式的分析結果
   - 便於解析和整合到偵測流程

3. **設計多層分析策略**
   - `analyze()`: 全面分析
   - `analyze_axis()`: 針對軸相關問題
   - `analyze_3d_effects()`: 針對 3D 效果
   - `analyze_colors()`: 針對顏色使用
   - `comprehensive_analysis()`: 結合多層分析

4. **支援同步和非同步呼叫**
   - `LLMVisionAnalyzer`: 非同步版本
   - `LLMVisionAnalyzerSync`: 同步包裝器

## 原因

- **與 Red Agent 架構一致**：Red Agent 的 `llm_strategy.py` 採用相似架構，保持專案一致性
- **利用現有 LLM 基礎設施**：直接使用 `src/llm/` 的 `generate_with_vision` 方法
- **模組化設計**：視覺分析邏輯獨立，便於測試和維護
- **Fallback 機制**：當 LLM 不可用時，退回到基本啟發式分析

## 影響

1. **API 變更**：`BlueAgent` 初始化時可選擇傳入 `llm_client`
2. **新增檔案**：
   - `src/agents/blue_agent/vision_analyzer.py`
   - `tests/agents/test_blue_agent_vision.py`
3. **依賴**：需要 LLM client 支援 vision 功能（`supports_vision = True`）

## 類型映射

LLM 可能回傳的類型別名與 `MisleaderType` 的對應：

| LLM 回傳 | MisleaderType |
|---------|---------------|
| INAPPROPRIATE_COLOR | COLOR_MANIPULATION |
| MISSING_LEGEND | LEGEND_MANIPULATION |
| 3D_DISTORTION | THREE_D_DISTORTION |
