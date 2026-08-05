# Handoff：碩論中英文摘要「官方論文提要表單」跨頁外框 — 交接 Claude Code

> 建立：2026-07-01。用途：把「淡江大學官方論文提要表單」的可跨頁四邊外框做到完全正確。
> 前一個 Claude Code 已做到 90%，卡在最後的分頁留白細節反覆，使用者要求換手。
> **請先完整讀完本文件再動手，尤其「失敗過的路（別重踩）」一節。**

---

## 0. 環境（務必先確認，別假設）

- 專案根目錄：`/Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution`
- 論文在 `thesis-latex/`，主檔 `main.tex`，**用 `xelatex` 編譯**（XeLaTeX + xeCJK + 標楷體 STKaiti，A4）。
- 編譯（要跑兩次更新交叉引用與跨頁框切片）：
  ```bash
  cd thesis-latex
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  ```
- **這是 BasicTeX，沒有 tcolorbox / mdframed / 原生 framed，且 tlmgr 無安裝權限（sudo 也不行）**。這就是為什麼要自帶 `framed.sty`（見下）。看圖用 `pdftoppm -png -r 110 -f <頁> -l <頁> main.pdf /tmp/x`。
- Python 環境（若需）：`/Users/weiqihong/miniconda3/envs/adviz/bin/python`
- Git：目前在分支 `feature/stage1-blue-complex`。**以下改動全部尚未 commit**，請做完一起 commit（訊息結尾加 `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`）。

---

## 1. 使用者到底要什麼（核心，一句話）

中英文摘要要做成**淡江大學官方論文提要表單**的樣子（範例見官方 FM030-03 中文 / FM031-03 英文），且因內容超過一頁，外框必須**正確跨頁**：

- **第一頁**：上框線 + 左右框線；內容**排滿到版心底部**（像正常內文那樣排到接近頁底才斷，頁碼下方正常顯示）；**底部不畫框線**（開口朝下，ㄇ 字形）。
- **續頁**：左右框線 + 下框線；**頂部不畫框線**（開口朝上，ㄩ 字形）；內容排完後下框線閉合。
- **絕對不可以**：框在頁面中途就開口結束、下面留一大片空白（使用者最在意這點，反覆被這個問題卡住）。
- **絕對不可以**：內容溢出版心下邊界、把頁碼壓掉/蓋掉。
- 上框橫線兩端要和左右直線**直角相接**（不能有缺口）。

使用者原話（很清楚）：「內容排到頁面底部，如果字還沒結束就不要有下框，換到下一頁繼續。沒有很難也沒有很複雜。」

---

## 2. 現在的狀態（已完成 + 卡在哪）

### 已完成、確認正確的部分
- `thesis-latex/framed.sty`（**新檔，204 行，自寫**）：自帶的可跨頁框引擎，提供標準 framed 介面（`\FrameCommand`/`\FirstFrameCommand`/`\MidFrameCommand`/`\LastFrameCommand`/`\MakeFramed`/`\endMakeFramed`），用 `\vsplit` 切片：把整個框內容收集成一個高 vbox，量測當前頁剩餘高度，切一片、用對應 painter 畫框、`\clearpage`、再切下一片。
  - painter `\fb@paint`（約第 47 行）：左右恆畫 `\vrule`，上/下依 flag 選畫 `\hrule`。**上下橫線寬度已修成 `\wd\fb@midbox`（整框寬），直角相接正確。**
- `thesis-latex/tku-thesis.sty`：
  - 加了 `\RequirePackage{framed}` + `\FrameRule=0.4pt` + `\FrameSep=10pt`（約在便利指令區）。
  - `\@makeschapterhead` 的字級由 18pt 改成 **24pt**（使用者要求：誌謝/目錄/圖目錄/表目錄標題放大到 24pt；摘要因改表單不再用 chapter 標題，不受影響）。
- `thesis-latex/chapters/02-abstract-zh.tex`（中文摘要）：整個表單包在 `\begin{framed}...\end{framed}`，含「論文名稱＋頁數：109」「校系（所）組別」「畢業時間及提要別＋碩士學位論文提要」「研究生＋指導教授」「論文提要內容」「關鍵字」，框下方有紅字個資聲明 + 表單編號 `ATRX-Q03-001-FM030-03`。行距 `\setstretch{1.5}`。
- `thesis-latex/chapters/03-abstract-en.tex`（英文摘要）：同結構，FM031-03，`Total pages: 109`，`Degree conferred: Master`，紅字英文版 + 編號 `ATRX-Q03-001-FM031-03`。行距 `\setstretch{1.3}`。
- 中英摘要都能編譯、跨頁、上框直角相接、續頁有下框、頁碼正常——**在「前一個 Claude Code 的截圖」上看是對的**。

### ⚠️ 卡在哪（使用者實際 PDF 上仍不滿意）
使用者在自己的 PDF（非我的縮圖截圖）上看到：**第一頁的框在頁面中途（約 2/3 高度）就開口結束、下面留一大片空白，才換頁**。也就是「沒排到底就斷」。使用者非常在意這個留白，這是換手的直接原因。

最後一次嘗試：在 `framed.sty` 收集內容的 vbox 裡加了
```
\interlinepenalty\z@ \clubpenalty\z@ \widowpenalty\z@
\brokenpenalty\z@ \predisplaypenalty\z@ \postdisplaypenalty\z@
```
（約第 127 行附近），目的是允許 `\vsplit` 在段落**任意行**切開（而不是整段浮到下一頁造成留白）。前一個 Claude Code 的截圖顯示這樣「第一頁排到底了」，**但使用者尚未確認他 PDF 上是否真的好了就喊換手**。

另外 `\fb@measuregoal`（切片保留的頁底 safety margin，約第 150-166 行）目前是 `\advance\fb@goal -1.5\baselineskip`。歷史：1（太小、頁碼被壓）→ 3（太大、留白嚴重）→ 1.5（目前）。這個值要跟「允許段落內斷行」配合調到剛好。

---

## 3. 你要做的事（明確）

1. **實機驗證當前狀態**：編譯兩次，用 pdftoppm 把中文摘要（PDF 第 5、6 頁）與英文摘要（第 7、8 頁）轉圖，自己 Read 看圖。判斷第一頁是否真的「排滿到版心底」還是「中途留白」。
2. 若仍中途留白 → 調整 `framed.sty` 讓第一頁切片高度 = 版心可用高度（`\vsplit` 要能在段落內斷行、`\fb@measuregoal` 的 margin 只留頁碼所需 ~1 行）。目標：第一頁內容排到接近頁底、頁碼正常、開口朝下、無大片空白。
3. 確認續頁：ㄩ 形、下框閉合、紅字+編號在框下、頁碼正常。
4. 確認上框橫線與左右直線直角相接（這點應已對，順手複查）。
5. 中英兩份都要對（中文 1.5 行距、英文 1.3 行距，長度不同）。
6. **每一步都要 pdftoppm 看圖確認，不要憑編譯成功就宣稱好了**——使用者明確說「不懂可以問，不要亂做」，看圖是底線。
7. 全部正確後 commit（含 framed.sty、tku-thesis.sty、02/03 摘要、封面 00-cover.tex、main.pdf）。

---

## 4. 失敗過的路（別重踩，省你時間）

1. **`\fbox{\begin{minipage}...}` 硬塞一頁**：minipage 不可跨頁，內容超一頁就溢出版心、框底邊消失、頁碼被壓掉。→ 死路，別用。
2. **longtable 單欄框**：能有左右直線，但「每段是一列、列不可跨頁」，長段落整段浮到下一頁 → 第一頁中途留白。→ 死路。
3. **手刻 `\vrule`/`\hrule` trivlist**：容易 Missing number / Undefined control sequence，且左右線難跨頁。→ 別自己從零刻。
4. **裝 tcolorbox / framed 套件**：BasicTeX 沒有，`tlmgr install` 無權限（sudo 也不行）。→ 只能自帶 framed.sty。
5. **safety margin 設太大（3\baselineskip）**：切片太保守，第一頁沒排滿就斷、留白。→ margin 要小（~1.5 行），配合允許段落內斷行。
6. **縮小字級硬塞一頁**：使用者要的是「超一頁就跨頁」，不是塞一頁。別把英文字級縮到很小。

**正解方向**：自帶 framed.sty（已在，別重寫，只微調）+ 允許 `\vsplit` 段落內斷行 + margin 只留頁碼空間。這就是標準 framed 套件本來的行為，把它調對即可。

---

## 5. 相關檔案清單

| 檔案 | 角色 | 狀態 |
|---|---|---|
| `thesis-latex/framed.sty` | 自帶可跨頁框引擎（核心） | 新檔，需微調分頁參數 |
| `thesis-latex/tku-thesis.sty` | 載入 framed + 章標題 24pt | 已改 |
| `thesis-latex/chapters/02-abstract-zh.tex` | 中文表單（FM030-03） | 已改，包在 framed |
| `thesis-latex/chapters/03-abstract-en.tex` | 英文表單（FM031-03） | 已改，包在 framed |
| `thesis-latex/chapters/00-cover.tex` | 封面（字級/間距，已定稿） | 已改，勿動 |

---

## 6. 使用者可能還會提的（順帶）

- **英文系所名**：目前用 `Master's Program in Data Science, Department of Statistics, Tamkang University`。使用者尚未確認這是不是學校正式英文全名，可主動問一句。
- 中文系所名：`淡江大學統計與資料科學學系數據科學碩士班`（封面與摘要一致）。
- 頁數目前寫 109（=真實編譯頁數）。若之後補第六章結論，頁數會變，定稿前要回填。
- 使用者風格：非常仔細看 PDF 每個框線/頁碼/間距；喜歡你「看圖確認」而非空口說好了；做錯會直接指出，希望你不懂就問、別瞎試。

---

## 7. 驗收標準（達到才算完成）

- [ ] 中文摘要第一頁：框排滿到版心底、開口朝下、頁碼 v 正常、無中途留白
- [ ] 中文摘要續頁：ㄩ 形、下框閉合、紅字+FM030-03 編號、頁碼 vi 正常
- [ ] 英文摘要第一頁：同上、頁碼 vii、無留白
- [ ] 英文摘要續頁：ㄩ 形、下框閉合、紅字+FM031-03 編號、頁碼 viii
- [ ] 上框橫線與左右直線直角相接（無缺口）
- [ ] 編譯兩次 exit 0、無 undefined、無溢出頁面的 Overfull
- [ ] 每項都用 pdftoppm 看圖確認過
