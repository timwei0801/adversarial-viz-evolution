# docs/ 導覽

📖 **Language / 語言:** [English](README.md) · **繁體中文**

本資料夾收錄研究過程的所有文檔。想快速了解本專案，建議的閱讀順序：

1. **論文本體** → [thesis-latex/main.pdf](../thesis-latex/main.pdf)（最完整的成果呈現）
2. **研究企劃書** → [thesis/新研究方向企劃書_對抗式自進化視覺化系統.md](thesis/新研究方向企劃書_對抗式自進化視覺化系統.md)（研究最初的構想）
3. **實驗分析報告** → [analysis/](analysis/)（依日期排序，記錄每個實驗的假設 → 結果 → 結論）
4. **技術決策記錄** → [decisions/](decisions/)（為什麼採用某個設計）

## 子資料夾說明

| 資料夾 | 內容 |
|--------|------|
| [analysis/](analysis/) | 90+ 篇實驗結果分析與階段性綜合報告（檔名 `YYYY-MM-DD-主題.md`），研究歷程的主線記錄 |
| [decisions/](decisions/) | 技術決策記錄（ADR）：函式庫選擇、資料結構設計、方案取捨的理由 |
| [dev-logs/](dev-logs/) | 開發日誌：各版本（v10~v14 等）的變更集與重構記錄 |
| [handoff/](handoff/) | 工作交接文件：GPU server 執行 prompt、口試簡報、進度報告、圖表生成 prompt（**檔案很多，請先看該資料夾的 [README 索引](handoff/README.zh-TW.md)**） |
| [research/](research/) | 文獻調查筆記：benchmark 資料集、GRPO 相關文獻、投稿場所調查 |
| [reviews/](reviews/) | Code review 與 QA 審查記錄 |
| [test-reports/](test-reports/) | 各 GitHub issue 的測試驗收報告 |
| [bug_reports/](bug_reports/) | 重大 bug 的深入分析（如 TRL GRPO 靜默 greedy sampling 問題） |
| [audit/](audit/) | 系統稽核報告 |
| [thesis/](thesis/) | 論文中文草稿各章、研究企劃書、待修清單、致謝 |

## 根層檔案

- [SETUP_GPU_SERVER.md](SETUP_GPU_SERVER.md) — GPU 訓練伺服器環境設置指南
- [known-issues.md](known-issues.md) — 已知問題追蹤清單
- [prompts_template.md](prompts_template.md) — Claude Code 開發角色 prompt 範本
