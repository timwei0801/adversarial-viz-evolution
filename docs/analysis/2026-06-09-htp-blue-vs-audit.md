# 藍方判斷 vs AI 判讀 — 30 張 HTP 四格交叉

- **分支**: `feature/v25-oracle-input-relative-severity`
- **日期**: 2026-06-09
- **性質**: 純評估，不訓練、不改權重、**不呼叫 Claude API**（藍方分數＝既有 head forward）
- **承接**: 5190ef1（HTP audit，AI verdict）
- **一句話**: 使用者問「這 30 張丟給藍方，它都認為是誤導嗎？」→ **是，幾乎全部，而且不分好壞。**

---

## TL;DR

把「藍方 Blue（idea3 B head）對這 30 張的 FLAG/PASS」join 上「5190ef1 audit 的 AI verdict」，
門檻沿用 idea3 L3 的 **Misviz-real best-Youden**（換門檻就不可比）。**錨點自我驗證**：重建 head 在
full-500 HTP 的 FPR = **A 0.773 / B 0.934**，與 idea3 報的數字 **byte-identical** → 門檻/管線沒漂移。

**四格（B head，idea3 報 0.934 的那個；raw count）**：

| | AI NORMAL 好圖（23） | AI JUNK 爛圖（7） |
|---|---|---|
| **Blue FLAG 喊誤導** | 🔴 **23** 真 over-flag | 🟢 **7** flag 到爛圖 |
| **Blue PASS 說正常** | 🟢 **0** | 🟡 **0** |

- Blue FLAG 率 = **30/30**（在這 30 張上，藍方喊**全部**是誤導）
- 真 over-flag 率 = **23/23**（**每一張**好圖都被冤枉）
- flag 到爛圖 = 7/7（但這 7 張全是 LOW_QUALITY/BROKEN，**MISLEADING=0** —— 是讀不懂的破圖，不是真誤導）

**標籤雜訊幾乎不打折：** 這 30 張的 flag-mass FPR **0.944**，限縮到 23 張 AI 確認乾淨圖只降到 **0.937**
（打折僅 **−0.007**；此 0.937 恰好落在 idea3 full-500 的 0.934 附近，純屬巧合對齊，非直接相等）。
→ **23% 的 HTP 標籤雜訊無法解釋 B 的過度警報；過度警報是真的。**

**「不分好壞」是操作點現象，不是分數全盲：** 在借來的低門檻（B mean 0.232）下幾乎全飽和（好圖 flag 0.94 ≈ 爛圖 0.97，Δ+0.03），
但 B 的**原始分數**對「好 vs 爛」仍有 **AUC 0.73** 的分離（A 僅 0.58）—— 只是這只靠 **7 張**爛圖（n_junk=7），脆弱、僅作方向。

---

## 方法

- 藍方分數＝idea3 A/B head（run_ablation 同 recipe + GATE-3 plan-seeds {1000,2000,3000} ×
  head-seeds {42,43,44}＝9 head）`_scores` max-prob，**9 head 平均**；門檻＝各 head 在 Misviz-real 的
  best-Youden（沿用 idea3 L3）。binary flag＝9 head 過半（flag_frac ≥ 0.5）。
- 對齊：audit filename `default_x:0.png` → sid `htp_default_x:0`，**30/30 全對上，0 missing**。
- A head（mpl-only，idea3 報 0.773）一併報為對照。另附「HTP 自身門檻」補充欄（n=30 過擬合，僅示意）。
- 純 forward，無訓練、無權重變更、無 API。

---

## 結果

### B head（primary，idea3 FPR 0.934）
- 喊誤導 30/30；真 over-flag **23/23**、flag 到爛圖 7/7。
- flag 率（借來門檻 0.232）：好圖 **0.94** vs 爛圖 **0.97**（Δ +0.03，**操作點下無鑑別 = 全飽和**）。
- 分數可分性：好圖 mean 0.608 vs 爛圖 0.741（Δscore +0.133），**AUC(好 vs 爛) = 0.73**（中等，但 n_junk=7 脆弱）
  → 分數本身**有**訊號，只是低門檻把好壞一起 flag。
- **within-30 打折**：flag-mass FPR 0.944 → 限縮到 AI 確認乾淨圖 **0.937**（−0.007）；此 0.937 與全 HTP 0.934 接近屬巧合。
- 連續 flag-mass：76% 落在好圖、24% 落在爛圖 — 但這 24% **≈ 爛圖占比（7/30=23%）**，是 base rate（操作點全 flag 的結果），
  **非**鑑別出爛圖（鑑別力要看上面 AUC，不是這個 mass 比例）。

### A head（對照，idea3 FPR 0.773）
- 喊誤導 24/30；真 over-flag **17/23**、flag 到爛圖 7/7、正確放行好圖 6/23。
- flag 率：好圖 **0.71** vs 爛圖 **0.89**（Δ **+0.18**，**有輕微鑑別** — 爛圖較常被 flag）。
- **FPR 限縮到 AI 確認乾淨圖 = 0.71**（vs 全 HTP 0.773）→ 小幅打折。

### 補充：HTP 自身門檻（B，n=30 audit 標籤過擬合，僅示意）
- 把門檻拉高到這 30 張的 best-Youden（爛圖=正樣本）thr=0.688：B 只 flag 14/30，真 over-flag 降到
  8/23、flag 到爛圖 6/7、正確放行好圖 15/23。→ B 的**分數本身**對「好 vs 爛」有**部分**可分性
  （在較高門檻下能把多數好圖放行、抓到 6/7 爛圖），但 idea3 L3 用的是**借來的低 Misviz 門檻 0.232**，
  在那個操作點下幾乎全部都被 flag。**過度警報一部分是「借來的門檻太低」的操作點問題，不純是 capacity。**

---

## 對 idea3 FPR 0.93 的修正

| | within-30 全 FPR | 限縮到 AI 確認乾淨圖 | within-30 打折 | 分數可分性 AUC(好vs爛, n_junk=7) |
|---|---|---|---|---|
| **B**（idea3 主引用 0.934） | 0.944 | **0.937** | **−0.007（≈ 0）** | 0.73（中等但脆弱） |
| A（0.773） | 0.748 | 0.705 | −0.043（小） | 0.58（近隨機） |

（補：full-500 anchor A 0.773 / B 0.934 與 idea3 報告 byte-identical；上表為 within-30 計算，與打折同尺度可比。）

**結論**：idea3 的 HTP FPR 0.93（B head）**不是**標籤雜訊造成的假象 —— 限縮到 **AI 確認為乾淨**的圖上
within-30 仍是 0.937（打折僅 −0.007）。5190ef1 audit 量到的 ~23% 標籤雜訊（**全是低品質/破圖，真誤導 0**）
**無法**把它折下來，因為藍方對那乾淨的 77% 一樣狂 flag。**而且這個結論對 audit 標籤的雜訊本身穩健**：
正因為 B 對好圖（0.94）與爛圖（0.97）flag 率幾乎一樣，就算 audit 把某些好圖誤標成爛圖，B 的 flag 率也幾乎不動。
→ idea3 的「Blue 過度警報乾淨 Plotly」結論被**強化**，不是被推翻。

但要分清兩件事：**(a) 操作點**——在借用的低 Misviz 門檻下 B 幾乎全飽和（好壞都 flag）；
**(b) 分數**——B 的原始分數對好 vs 爛仍有 AUC 0.73（中等）的分離，只是靠 7 張爛圖、脆弱。
所以「不分好壞」是 **(a) 操作點**現象、不是 **(b) 分數全盲**；緩解方向是 per-dataset 門檻校準（見補充），但那不改 idea3 0.93 的 L3 解讀。

唯一的緩解線索在補充欄：B 的**原始分數**對「好 vs 爛」有 **AUC 0.73（中等，但只靠 7 張爛圖、脆弱）** 的可分性，把門檻調高可救回
部分（放行 15/23 好圖、仍抓 6/7 爛圖）—— 暗示問題**部分**在「借用 Misviz 門檻太低」，而非藍方完全沒訊號。
但這是 n=30 過擬合門檻、且非 idea3 L3 的操作點，只能當未來「per-dataset 門檻校準」的方向，不改 idea3 0.93 的解讀。

---

## 誠實邊界
- **n=30 很小**，四格每格個位數；全程報 **raw count**，不做強統計宣稱，方向性質性結論。
- 門檻沿用 idea3 L3 的 **Misviz-real best-Youden**（借來的、不夠乾淨）——目的就是解釋 idea3 那個 0.93 怎麼來的，
  換門檻不可比；HTP 自身門檻另列補充且標記過擬合。
- AI verdict 來自 5190ef1 audit＝**Claude Code 判 + 待使用者複核**，可被推翻；本表會隨複核更新。
- 30/30 對齊成功、0 missing（無靜默丟棄）。

## 產出
| 類別 | 路徑 |
|------|------|
| 30 行 join 表 + 四格 + 三率 + 鑑別力 | `data/idea3/htp_blue_vs_audit_30.json` |
| 自包含 HTML（30 張按四格分區） | `docs/handoff/2026-06-09-htp-blue-vs-audit.html` |
| scoring/join/HTML 腳本 | `experiments/idea3/htp_blue_vs_audit.py` |
| 本 memo | 本檔 |
