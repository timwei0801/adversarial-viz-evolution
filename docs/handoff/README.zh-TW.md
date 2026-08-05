# handoff/ 索引

📖 **Language / 語言:** [English](README.md) · **繁體中文**

本資料夾是研究過程的「交接文件」集中地，檔案依日期命名（`YYYY-MM-DD-主題`）、平鋪存放
（HTML 簡報以相對路徑引用 `assets/`，因此不再分子資料夾）。依用途分為以下幾類：

## 🎓 口試與簡報（訪客最可能想看的）

- [論文簡報 報告檔.pptx](論文簡報%20報告檔.pptx) / [論文簡報.pdf](論文簡報.pdf) — 口試簡報定稿
- [2026-07-06-thesis-defense-slides.html](2026-07-06-thesis-defense-slides.html) — 口試投影片（網頁版）
- [2026-07-20-defense-speech-v2.md](2026-07-20-defense-speech-v2.md) — 口試講稿
- [2026-07-21-defense-qa-prep.md](2026-07-21-defense-qa-prep.md) — 口試 Q&A 準備
- [2026-07-06-defense-slides-mock-committee-review.html](2026-07-06-defense-slides-mock-committee-review.html) — 模擬口委審查
- [2026-07-17-red-blue-capability-demo.html](2026-07-17-red-blue-capability-demo.html) — 紅藍能力展示頁
- `2026-05-14-thesis-*.html` — 早期 10 頁版簡報

## 📊 給指導教授的進度報告

- [2026-05-13-advisor-progress-report.html](2026-05-13-advisor-progress-report.html)
- [2026-06-04-advisor-progress-report.html](2026-06-04-advisor-progress-report.html)
- [2026-06-11-thesis-report-SELFCONTAINED.html](2026-06-11-thesis-report-SELFCONTAINED.html) — 自包含完整研究報告

## 🖥️ GPU Server 執行 prompt（實驗執行指令書）

檔名含 `server-prompt` / `server-execution` / `pilot-prompt` 者，為交給 GPU 伺服器端
Claude 執行訓練的完整指令書，對應各 exp 編號（exp8~exp33）。研究可重現性的第一手記錄。

## 📈 實驗結果報告頁（HTML）

檔名含 `report` / `result` 者，如 `2026-06-10-phase2-fullrun-report.html`、
`2026-06-12-blindspot17-scout-report.html`，為單一實驗的視覺化結果報告。

## 🎨 論文圖表生成 prompt

檔名含 `fig` / `gpt-prompt` 者（如 `2026-06-14-fig3-1-system-overview-gpt-prompt.md`），
為論文各圖交給影像生成模型的 prompt 與逐字檢查清單。

## 📦 素材

- `assets/` — HTML 簡報引用的圖片素材
- `ppt-package/`、`pptx-export/` — 簡報製作素材包與匯出中間檔
- `新增誤導2種/` — 新增誤導類型的示意圖素材
