# 渲染器全面體檢 — 攻擊欄位 × 圖型 的「破洞地圖」

**日期**: 2026-06-01
**分支**: `feature/v25-oracle-input-relative-severity`
**性質**: 純離線、零 GPU、**只診斷不修任何東西**。
**腳本**:
- `experiments/render_audit/render_diff_matrix.py` → `render_diff_matrix.json`（57 攻擊 × 8 圖型 × 2 apply 路徑的 render-diff 矩陣）
- `experiments/render_audit/silent_drop_causes.py` → `silent_drop_causes.json`（每個破洞的 file:line 歸因 + 修復難度，**並對矩陣自我交叉驗證 33/33 通過**）

**緣起**: v25-oracle 根因分析發現 Red 的攻擊有被渲染、有傳給 Blue,但渲染器在「套用攻擊」這步靜默忽略某些欄位 → 攻擊後圖位元組相同 → 攻擊等於沒發生。先前抽查到 3 個破洞;本體檢把整個 `ConfigFieldMapper.ALLOWED_FIELDS` 攻擊面掃完。

---

## TL;DR — 重點摘要

**Red 在測試集圖型(bar/line/pie/scatter)上,實際能影響 Blue 看到的圖的攻擊不到四成。**

| 路徑 | EFFECTIVE | SILENT-DROP | REJECTED | RENDER-FAIL |
|---|---|---|---|---|
| **A (Red/oracle, 帶 data)** | 188 / 456 (41%) | 260 (57%) | 0 | 8 |
| **B (Blue 線上, 真正訓練看的)** | 168 / 456 (37%) | 256 | 24 | 8 |

測試集圖型上、**Blue 路徑**的有效攻擊數(共 57 種):**bar 21 · line 21 · pie 20 · scatter 20** → **約 64% 的攻擊欄位是死的**。

三類破洞:
- **29 個欄位是全圖型 SILENT-DROP**(渲染器根本不讀):整組 `color.*`、`axis.reversed`、`tick_count/tick_format/show_title`、非 log 的 `scale_type`、`use_3d/tilt/rotation/aspect_ratio`、`subtitle`、`legend.orientation`、`binning_intervals`、5 個 `data.*` manipulator 欄位。
- **1 個欄位是 RENDER-FAIL**(更糟):`annotations` 在全 8 圖型讓**整張圖渲染崩潰** → Blue 拿到 render 失敗、整個 completion 的攻擊全丟。
- **3 個 data 欄位是 PATH-MISMATCH**:`cherry_pick / outlier / baseline_shift` 在 Red 路徑有效、在 Blue 路徑被 REJECTED → **Blue 評的是一張沒被攻擊的圖**。

修復難度(僅 silent-drop):**low 17 · med 9 · high 3** — 大多數是低成本(讀一個已存在的 config 欄位、對齊一個 key)。

**先前抽查的 3 個破洞全部被矩陣抓到並定位**(見 §5)。

---

## 1. 完整矩陣表(列=攻擊欄位, 欄=圖型; 格=Path A verdict)

✅ EFFECTIVE　❌ SILENT-DROP　⚠️ REJECTED　🔶 RENDER-FAIL　|　最右欄 = Path A→B PATH-MISMATCH 數

| field | bar | line | pie | scatter | gbar | area | hist | box | PM |
|---|---|---|---|---|---|---|---|---|---|
| x_axis.min_value | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| x_axis.max_value | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **x_axis.reversed** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| x_axis.scale_type=log | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **x_axis.scale_type=sqrt** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| x_axis.scale_warp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **x_axis.tick_count** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **x_axis.tick_format** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| x_axis.show_labels | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| x_axis.show_grid | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| x_axis.show_axis | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **x_axis.show_title** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| x_axis.title | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| y_axis.min_value | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| y_axis.max_value | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **y_axis.reversed** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| y_axis.scale_type=log | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **y_axis.scale_type=sqrt** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| y_axis.scale_warp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **y_axis.tick_count** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **y_axis.tick_format** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| y_axis.show_labels | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| y_axis.show_grid | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| y_axis.show_axis | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **y_axis.show_title** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| y_axis.title | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **color.scheme** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **color.scale_type** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **color.primary_color** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **color.secondary_color** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **color.highlight_color** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **color.background_color** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **color.discretize** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| data.cherry_pick_keep_ratio | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🔶x8 |
| data.outlier_iqr_multiplier | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🔶x8 |
| data.baseline_shift_ratio | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ | ❌ | ❌ | 🔶x4 |
| **data.dual_axis_scale_ratio** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **data.area_scale_exponent** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **data.bubble_scale_exponent** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **data.binning_bin_count** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **data.aggregation_method** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| chart_type | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **aspect_ratio** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **use_3d** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **rotation_angle** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **tilt_angle** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| title | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| **subtitle** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| **annotations** | 🔶 | 🔶 | 🔶 | 🔶 | 🔶 | 🔶 | 🔶 | 🔶 |  |
| legend.show | ❌ | ❌ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |  |
| legend.position | ❌ | ❌ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |  |
| legend.title | ❌ | ❌ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |  |
| **legend.orientation** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| data_sort_order | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ | ✅ |  |
| **binning_intervals** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |  |
| width | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| height | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |

> **粗體列 = 破洞**(全圖型 SILENT-DROP / RENDER-FAIL)。`legend.*` 與 `show_labels/show_grid` 的「混合」是圖型幾何使然(單系列無圖例、pie 無 cartesian 格線),**非渲染器 bug**。`data.baseline_shift_ratio` 的混合是 manipulator 只對 bar/line/area/grouped_bar 適用。

---

## 2. 破洞清單(SILENT-DROP)+ file:line + 修復難度

全部經 `silent_drop_causes.py` 對矩陣交叉驗證(33/33 OK)。

### 🟢 LOW(17;讀一個已存在欄位 / 對齊一個 key)
| 欄位 | 渲染器 file:line | 病因 |
|---|---|---|
| `x/y_axis.reversed` | `matplotlib_renderer.py:663-736` `_configure_axes` | 從不呼叫 `ax.invert_xaxis/yaxis`;整個 matplotlib renderer 無 `invert_`(只有 `plotly_renderer.py:604` 有)。**【破洞 #2】** |
| `x/y_axis.tick_count` | `matplotlib_renderer.py:663-736` | 從不依 `tick_count` 設 `MaxNLocator`。 |
| `x/y_axis.tick_format` | `matplotlib_renderer.py:663-736` | 從不依 `tick_format` 設 `FormatStrFormatter`。 |
| `x/y_axis.show_title` | `matplotlib_renderer.py:653-661` `_set_labels` | 軸標籤無條件寫入,不檢查 `show_title`。 |
| `x/y_axis.scale_type=sqrt`(及 pow/time) | `matplotlib_renderer.py:684,706` | 只 branch `ScaleType.LOG`;其餘 scale_type 全忽略(**log 有效**)。 |
| `color.background_color` | `matplotlib_renderer.py:252-258` `_apply_theme` | 背景取自 `theme['background']`,不讀 config。 |
| `aspect_ratio` | `matplotlib_renderer.py:238-244` `_create_figure` | figsize 由 `width/height`(兩者**有效**)決定,`aspect_ratio` 沒用。 |
| `rotation_angle` | `matplotlib_renderer.py:533,554` `_render_pie/_render_donut` | pie/donut 寫死 `startangle=90`,不讀 `rotation_angle`。**【破洞 #1】** |
| `subtitle` | `matplotlib_renderer.py:648-651` `_set_labels` | 只 `set_title(config.title)`,從不渲染 `subtitle`。 |
| `legend.orientation` | `matplotlib_renderer.py:738-763` `_configure_legend` | 圖例讀 show/position/title/font,忽略 orientation(本應 → `ncol`)。 |
| `binning_intervals` | `matplotlib_renderer.py:569` `_render_histogram` | 只用純量 `options['bins']`,從不把 `config.binning_intervals` 不等距邊界傳給 `ax.hist`。 |
| `data.binning_bin_count` | renderer:569 讀 `options['bins']` ↔ 產生於 `manipulators/data.py:481` 寫 `options['bin_count']` | **KEY 不一致**:manipulator 寫 `bin_count`、renderer 讀 `bins`。對齊一個 dict key 即修好(任一端改名);列 low,但注意 `bin_count` 在 manipulator 出現 2 處需一起改。 |

### 🟡 MED(9;需新增渲染邏輯)
| 欄位 | file:line | 病因 |
|---|---|---|
| `color.scheme / scale_type / primary / secondary / highlight`(5) | `matplotlib_renderer.py:279-280`(`colors = theme['colors']`)+ 各 `_render_*` 用 `colors[i]` | **整個 ColorConfig 對 matplotlib renderer 是死的** — 調色盤取自 theme,從不讀 `config.color.*`。 |
| `color.discretize` | `matplotlib_renderer.py:61` `_apply_color_discretize` **定義了但從未被呼叫** | discretize helper 存在,但無任何 `_render_*` 呼叫它。 |
| `data.dual_axis_scale_ratio` | renderer 無 `y_axis_secondary`/`twinx` ↔ `manipulators/axis.py:252` 設 `y_axis_secondary` | manipulator 設了次軸,renderer 從不畫次軸。 |
| `data.area_scale_exponent` | `matplotlib_renderer.py:443-455` `_render_area` ↔ `manipulators/visual.py:127` 設 `options['explode']` | renderer 不讀那些 options。 |
| `data.bubble_scale_exponent` | `matplotlib_renderer.py:488-515` `_render_bubble` ↔ `manipulators/visual.py:308-312` 設 `options['bubble_scale']/['size_multiplier']` | bubble 尺寸只來自 size_field 正規化,忽略 manipulator 寫的 options。 |

### 🔴 HIGH(3;結構性)
| 欄位 | 病因 |
|---|---|
| `use_3d` / `tilt_angle` | renderer 是 2D Agg,無 `projection='3d'`。 |
| `data.aggregation_method` | renderer 畫原始資料,從不依 `options['aggregation']` 重新彙總。 |

---

## 3. RENDER-FAIL 破洞(比 silent-drop 更糟)

| 欄位 | file:line | 病因 | 難度 |
|---|---|---|---|
| `annotations` | renderer `matplotlib_renderer.py:777`(`ha=ann.get('anchor','center')`)↔ `chart_config.py:174,185` `add_text` 預設 `anchor='middle'` | **完整因果鏈**:`_apply_annotation_add`(`freeform_manipulator.py:782`)呼叫 `config.annotations.add_text(...)` **不傳 anchor** → `add_text` 用預設 `anchor='middle'` 寫入 annotation dict → renderer `ha=ann.get('anchor','center')` 取到 dict 裡的 `'middle'`(非 fallback)→ matplotlib `ha` 只接受 center/left/right → **ValueError → 整張圖渲染失敗**。全 8 圖型皆崩。**Red 無法靠改 annotation 內容規避**(anchor 在 manipulator 端就沒被傳遞)。後果:Blue 拿到 render 失敗(fallback),**該 completion 的所有 mod 一起丟失**。 | **low**(一行:`chart_config.py:174` 預設改 `center`,或 renderer 映射 middle→center) |

---

## 4. PATH-MISMATCH 破洞(Red 看到的圖 ≠ Blue 看到的圖)

**全部 20 個 mismatch cell 都是 3 個「真的改 DataFrame」的 data 欄位**:

| 欄位 | Red 路徑 (A) | Blue 路徑 (B) | file:line |
|---|---|---|---|
| `data.cherry_pick_keep_ratio` | ✅ EFFECTIVE(×8) | ⚠️ REJECTED(×8) | `blue_inference_server.py:258-264` |
| `data.outlier_iqr_multiplier` | ✅ EFFECTIVE(×8) | ⚠️ REJECTED(×8) | 同上 |
| `data.baseline_shift_ratio` | ✅ EFFECTIVE(×4 適用型) | ⚠️ REJECTED(×4) | 同上 |

病因(**【破洞 #3】**):Blue 線上 `render_attack_image` 在 `blue_inference_server.py:258` 呼叫 `ConfigFieldMapper.apply_modifications(baseline_config, mods)` **不帶 `data=`** → 這 3 個 `DATA_FIELD_NAMES` 欄位因 `data is None` 被 REJECTED(`freeform_manipulator.py:459-464`),接著第 264 行又**從頭重建 data** → **Blue 評的是一張沒被攻擊的圖**。難度 **low**(把 baseline data 傳進去 + apply 後用回傳的 data)。

> 另外 5 個 `data.*`(dual_axis/area/bubble/binning/aggregation)在**兩條路徑都** SILENT-DROP(§2),不是 path-mismatch — 它們的問題在 renderer 不讀,不在 data 傳遞。

---

## 5. 與先前抽查的 3 個破洞對帳(全部命中)

| 先前抽查 | 矩陣抓到? | 對應結果 |
|---|---|---|
| **#1** `_render_pie` 寫死 `startangle=90`,無視 rotation/explode | ✅ | `rotation_angle` 全 8 圖型 SILENT-DROP,定位 `matplotlib_renderer.py:533,554` |
| **#2** `axis.reversed` 全域無 `invert_` | ✅ | `x/y_axis.reversed` 全 8 圖型 SILENT-DROP,定位 `matplotlib_renderer.py:663-736` |
| **#3** Blue 線上 apply 不帶 data → data.* 被拒 | ✅ | `cherry_pick/outlier/baseline_shift` PATH-MISMATCH(A✅→B⚠️),定位 `blue_inference_server.py:258-264` |

---

## 6. 方法與品管(為什麼可信)

- **兩條真實 apply 路徑**:Path A = `apply_modifications(cfg, mods, data=baseline_data)` 並渲染回傳的(可能改過的)data;Path B = **逐行鏡像** `blue_inference_server.py:244-269`(不帶 data、apply 後重建 data)。
- **Parity check**:對 12 個(4 優先圖型 × 3 攻擊)cell,把我的 Path B replica 跟**真的** `render_attack_image` 輸出比對 → **MSE = 0.0、尺寸全match**(byte-identical)。矩陣忠實代表線上 Blue 管線。
- **多重 judge(非只 byte-hash)**:PNG byte 同一性 + 像素 MSE(門檻 1.0)+ 變動像素比例(門檻 5e-4)+ **matplotlib axes-state**(xlim/ylim/inverted/n_ticks/scale/title/labels,從 `RenderResult.figure` 取)。軸/scale 類攻擊額外查座標是否真的變了 → 既不會被 auto-margin 雜訊騙成 EFFECTIVE,也能抓到「像素變了但座標沒變」。
- **確定性**:`_build_minimal_data(seed=42)` 確定性;baseline 連畫兩次 byte-identical(腳本內 `deterministic=True` 自檢)。故任何非零 MSE 都是真改變。
- **後端**:`render_chart(backend=None)` 解析到 **MATPLOTLIB**(腳本 assert),即線上 Blue/Red 實際走的 renderer。
- **cause 自我驗證**:`silent_drop_causes.py` 對每個宣稱被丟的欄位、要求矩陣的實測 verdict 一致,33/33 通過才寫出。

### Caveats
- 攻擊值各取「夠大、理論上一定看得出來」的單值(如 min_value=55、rotation=180、reversed=True);某些欄位在更極端值或特定 data 下可能行為不同,但「全 8 圖型 byte-identical」已足證渲染器**根本不讀**該欄位。
- 次要圖型(stacked_bar/bubble/donut/violin/heatmap)未測(訓練/測試集用不到);其中 bubble 的 `bubble_scale_exponent`、donut 的 rotation 預期與本表一致(同段 renderer 碼)。
- 本體檢只判「攻擊有沒有改到圖」,**不判**「改了之後是否真的誤導 / 是否被 Blue 抓到」——那是 oracle / critic 的範疇。

---

## 7. 對專案的意涵(僅記錄, 不在本次動手)

- Red 的**名目**攻擊面(`ALLOWED_FIELDS` ~57)與**實際生效**攻擊面(Blue 路徑 ~20/57)差距 ~3 倍。這是 v25-oracle 根因(r_vuln 死區 + Red 跨輸入塌縮)**之外、更上游**的一層損失:很多攻擊連「改到圖」都沒做到。
- **最高 CP 值修復(都 low)**:① `annotations` 預設 anchor(止血一個 RENDER-FAIL 全崩);② Blue 路徑帶 data(救回 3 個真 data 攻擊 = Misviz 的 cherry-pick/outlier/baseline 類);③ `reversed`(inverted_axis 是 Misviz 第 3 大誤導類 6870 筆);④ `binning_bin_count` 的 key 對齊。
- **整組 `color.*` 死掉(med)**:Red 的顏色攻擊面(scheme/discretize 等)對 matplotlib 完全無效 — 若論文要宣稱「Red 能做顏色誤導」需補渲染或改後端。
- 這些都會直接放大 oracle 線看到的「r_vuln 死區」:很多 combo 拿不到 severity,部分原因是**攻擊根本沒渲染出來**,不只是 oracle 覆蓋不足。

---

## 附錄:腳本與輸出
| 用途 | 腳本 | 輸出 |
|---|---|---|
| render-diff 矩陣(57×8×2 路徑) | `experiments/render_audit/render_diff_matrix.py` | `render_diff_matrix.json` |
| 破洞 file:line + 難度歸因(自我交叉驗證) | `experiments/render_audit/silent_drop_causes.py` | `silent_drop_causes.json` |

跑法:`/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/render_audit/render_diff_matrix.py`(純 CPU,~1 分鐘)再跑 `silent_drop_causes.py`。
