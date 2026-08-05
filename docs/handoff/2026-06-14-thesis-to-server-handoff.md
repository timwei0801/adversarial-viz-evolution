# 論文撰寫工作搬到 Server 端 Claude Code — 交接文件

**日期：** 2026-06-14
**目的：** 把碩士論文 LaTeX 撰寫工作從本機搬到 server，並建立「實驗跑完 → 自動產生論文待改清單 → 人工確認後改 .tex」的半自動連動流程。
**決策（使用者拍板）：** Git 同步 ／ 半自動（產生待改清單，不自動改論文）／ 實驗腳本跑完 hook 觸發 ／ 盯全部（主結果數字＋實驗設定次數＋機制描述）。

---

## 一、現況（本機已完成、已 push）

- LaTeX 論文專案在 `thesis-latex/`，本次 commit 首度進版控並 push 到
  `origin/feature/stage1-blue-complex`（與實驗 code 同分支、同 repo）。
- 已搬好並可編譯（**62 頁、0 錯誤**）：封面、誌謝、中英摘要、第一章、第二章、第三章、參考文獻（50 筆）。
- `main.pdf` 也進 git（讓 server 端免重編就能直接看最新 PDF）。
- 編譯產物（.aux/.log/.toc…）已加進 `.gitignore`。

### LaTeX 環境（本機規格，server 端需照裝）
- 引擎：**XeLaTeX**（中文必用）。本機用 BasicTeX（134MB，比 MacTeX 5-7GB 穩）。
- 編譯指令（**跑兩次**更新目錄/交叉引用）：
  ```bash
  cd thesis-latex
  xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex
  ```
- 需補的套件（本機用 tlmgr 裝）：xecjk ctex zhnumber enumitem titlesec multirow setspace。
- 字體：中文標楷體（本機 macOS 是 STKaiti）、英文 Times New Roman。
  **⚠️ server 若是 Linux 大概沒有 STKaiti** → 見下方「Server 字體」一節。

---

## 二、Server 端首次設定步驟

1. **拉取論文**
   ```bash
   cd <repo>
   git pull origin feature/stage1-blue-complex
   # thesis-latex/ 應出現，含 .tex/.png/.sty/main.pdf
   ```

2. **裝 LaTeX（若 server 還沒有）**
   - Linux 建議：`apt install texlive-xetex texlive-lang-chinese texlive-latex-extra`
     （含 xelatex + xecjk + ctex 等）。
   - 或裝 TinyTeX/BasicTeX 再 `tlmgr install xecjk ctex zhnumber enumitem titlesec multirow setspace`。

3. **Server 字體（關鍵坑）**
   - `tku-thesis.sty` 第 21-23 行寫死 `\setCJKmainfont{STKaiti}`，Linux 通常沒這字體 → 編譯會 fallback 或報錯。
   - 解法二選一：
     a. 在 server 裝一個標楷體（如 `fonts-moe-standard-kai` 或把 macOS 的 STKaiti.ttc 拷過去），保持 STKaiti。
     b. 改 `tku-thesis.sty` 用 server 有的中文字體（如 `Noto Serif CJK TC` 或 `AR PL UKai TW`）——但**口試交件版面要回 STKaiti**，所以建議走 (a)，或在 sty 用條件式：本機 STKaiti、server fallback。
   - **先試編一次**，看 log 有沒有 `Font ... not found`，再決定。

4. **記憶/脈絡**
   - 本機的論文進度記憶在 `~/.claude/.../memory/project_thesis_latex_setup.md`（不在 repo 裡，不會跟著 git 過去）。
   - server 端 Claude Code 首次接手前，**請先讀完這份交接文件 + 下列三份**重建脈絡：
     - `docs/handoff/2026-06-12-thesis-stale-mechanisms-audit.md`（哪些舊機制已從論文移除）
     - `docs/handoff/2026-06-04-thesis-revision-checklist.md`（內容修訂方向）
     - `thesis-latex/chapters/06*.tex`（第三章＝最新架構：combo-GRPO＋classifier head＋dual-GRPO）

---

## 三、核心機制：實驗跑完 → 論文待改清單（半自動）

### 流程
```
實驗/訓練腳本跑完
  ↓ (腳本結尾呼叫 or git post-commit hook)
scripts/thesis_diff_check.py  ← 待建（見下）
  ↓ 比對「最新實驗結果」vs「論文現有數字/設定/機制」
產出 docs/handoff/thesis-update-todo-<YYYY-MM-DD>.md
  ↓
使用者開 server 端 Claude Code，說「看這份 todo 改論文」
  ↓
Claude Code 逐項確認 → 改對應 .tex → 重編 → 回報
```

### 盯三類東西（使用者要全盯）
1. **主結果數字**：BalAcc（model-only 0.70 / fused 0.83 / 生成式 0.57）、F1、外部基準（MisViz/ChartQA）分數。
   - 一改，連動：中英摘要、1.4 貢獻、（未來的）結果章、相關表格。
2. **實驗設定/次數**：「九至十次實驗/六干預維度」、seed 數、epoch、group size、curriculum 比例（L1/L2/L3=30/50/20）。
3. **機制描述**：哪些機制「用了/棄用」（如 UCB1/Freeform/generative 融合已棄、combo-GRPO/classifier head/Dual-GRPO 為現用）。最易出錯，務必對 config 實查。

### thesis_diff_check.py 要做什麼（server 端 Claude Code 待建）
> ⚠️ 結果檔的實際格式**本機這邊看不到**，使用者請 server 端 Claude Code 先實際 `ls experiments/results/`、看 JSON 結構，再決定抓哪些欄位。可能來源：
> `experiments/results/exp*/seed*/fulltest_ep*.json`、或某個彙總 `final_metrics.json` / `summary.md`。

建議邏輯：
1. 從最新實驗結果檔抓出關鍵數值（BalAcc/F1/各 seed/epoch…）。
2. 從 `thesis-latex/chapters/*.tex` grep 出論文裡寫死的數字（如 `0.70`、`0.83`、`九至十次`、`30/50/20`）。
3. 對不上的列成 diff 表：`論文位置 | 論文現值 | 實驗新值 | 建議動作`。
4. 機制類：比對 config（如 `strategy_mode`、`red_action_space`、`blue_critique_backend`）vs 論文敘述，列出矛盾。
5. 全部寫進 `docs/handoff/thesis-update-todo-<date>.md`，**不改任何 .tex**。

### Hook 接法（兩種，server 端視情況選）
- **A. 腳本結尾呼叫**（最直接）：在訓練/測試主腳本最後加一行
  `python scripts/thesis_diff_check.py --results <最新結果路徑>`。
- **B. git hook**：`.git/hooks/post-commit` 裡偵測 `experiments/results/` 有新檔就跑 diff_check。
- 兩種都只「產出清單」，不自動改論文、不自動 commit 論文。

---

## 四、本機剩餘待辦（搬過去後在 server 繼續）

- **第四、五、六章**全新撰寫（Phase 2 須誠實處理「phase2_epochs=0、未串聯、獨立實驗」）。
- **圖 3-2**（紅藍對抗訓練示意圖）仍缺檔，需重繪（可用 GPT 生圖，prompt 比照
  `docs/handoff/2026-06-12-fig2-1-selfplay-timeline-gpt-prompt.md` 的格式）。
- 圖 2-3 右半仍畫舊的 vLLM 適配器載入流程（實際已改 head-server）；當技術背景圖可接受，要重繪再說。

## 五、版面規格速查（改 .tex 時務必遵守）
- A4；邊界上下右 2.5cm、左 3.0cm（裝訂邊）。
- 全文中文標楷體＋英文 Times New Roman；內文 12pt、行距固定 24pt（`\linespread{1.667}`）、首行縮排 1cm、段距 12pt（parskip）。
- **不用 enter 當空行**分段；不可用 `\hspace{2em}` 手動縮排。
- 引用格式：內文「作者 [編號]」（`\cite`）、參考文獻 APA 字母序自動編號（`thebibliography`）。
- 圖表編號自動 = 章-序（圖 X-Y）。大表防超寬：`\setlength{\tabcolsep}{3.5pt}` + `\setstretch{1.0~1.1}`。
- 詳見 `tku-thesis.sty`。
