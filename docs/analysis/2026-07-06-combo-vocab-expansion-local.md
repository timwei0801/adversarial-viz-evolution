# Combo Vocabulary Expansion — 渲染器缺口修復 + 本機合成資料驗證矩陣

**Date:** 2026-07-06
**Branch:** `feature/expand-combo-vocab`
**Scope:** 修復 Step C（2026-06-02）triage 表中 EASY–MED(-HARD) 的渲染器缺口，把被排除在 Red 對抗訓練動作空間外的操縱器變為可用；以本機合成資料重跑驗證矩陣證明。**未 commit、未改 combo_pipeline.py**（動作空間清單只建議，由主 agent 決定）。

## TL;DR

- **8 個被 silent-drop 排除的操縱器全部修通**（EASY–MED 7 個 + MED-HARD 的 misrepresentation）：usable 操縱器 **12 → 20**，usable 格子 41 → 57，CONFIG-ONLY 格子 23 → 7。
- **零回歸**：原 12 usable 的所有 41 個 usable 格子修復後全部仍 usable，一格未失。
- **乾淨 config 輸出不變**：bar/line/scatter/pie/histogram 5 張 clean 基準圖修復前後 **PNG byte-identical**（sha256 全同）。
- **pytest**：1893 passed；8 failed 全部為 pre-existing（已逐一在未修復 tree 上重現，見 §5）。
- chart_type_mismatch → pie/donut 的負值 render crash 已加 guard（跳過轉換，不取 abs），4 個情境直接驗證通過。
- 3d_distortion / perspective_distortion（HARD）依指示**不修**，維持排除。

---

## 1. 本機合成資料後備（任務 2）

`experiments/red_combo/manipulator_validation_matrix.py` 新增：

- `--synthetic`：以 `SyntheticDataPool`（同檔內，deterministic）取代 `MisvizDataPool`。28 張程式生成的乾淨表，覆蓋 bar(8)/line(8)/scatter(6)/pie(6)，含多種量級（range 4 ～ 80,000）、點數（5 ～ 120 rows）、偏態表（skew>1，餵 aggregation_deception）、**含負值表**（bar/line/scatter 各一，測 crash guard）。表序刻意讓「全適用型操縱器」的 median-primary 為正值表，對齊 server 跑法（server 上 median 表恰為正值，crash 不在矩陣內浮現——見 Step C 文件 render-crash 註記）。
- `--out`：輸出路徑覆寫（PRE/POST 對照用）。
- **四項檢驗（render-effective / label-correct / no-op / crash）完全沿用原 `evaluate()`/`get_cases()` 碼路徑**，只換資料來源物件——本機 verdict 與 server 真實資料池 verdict 可比。

**基線重現（修復前，`red_combo_stepC_matrix_local_synth_PREFIX.json`）**：70 cells、**usable 12 / problem 10**，且兩份清單與 server 版（2026-06-02）**逐一相同**；0 no-op、0 render-fail。合成後備忠實重現原結論。

## 2. 修了什麼（任務 1）— 每個操縱器一行

| # | 操縱器 | 難度 | 修復內容（檔案:行號） | 修復前 → 後 verdict | 修復後通過圖表類型 |
|---|---|---|---|---|---|
| 1 | `missing_axis_labels` | EASY | 渲染器 `_set_labels` 尊重 `show_title`（`src/rendering/matplotlib_renderer.py:952-978`）。**門檻矛盾解法**：選「渲染器尊重既有欄位」而非調 threshold/max_severity——manipulator 在 0.2–0.5 全區間本來就寫 `show_title=False`，讓渲染器讀它即可見效；動 taxonomy 上限會波及 curriculum/oracle（較大破壞面） | CONFIG-ONLY → **OK(4/4)** | bar, line, scatter |
| 2 | `legend_manipulation` | EASY-MED | (a) pie/donut 路徑尊重 `legend.show/position` + `options.swap_legend_labels`/`similar_legend_colors`（`matplotlib_renderer.py:657-790` `_pie_attack_params`/`_pie_legend`）；(b) manipulator 分支門檻 rescale 到 taxonomy 實際範圍 [0.2,0.6]（`src/agents/red_agent/manipulators/design.py:343-374`）——原 >0.8 hide / >0.6 reposition 在 max_severity=0.6 下是**永遠踩不到的死碼**（與 missing_axis_labels 同類矛盾） | CONFIG-ONLY → **OK(4/4)** | pie |
| 3 | `color_manipulation` | MED | `_resolve_colors`（`matplotlib_renderer.py:331-368`）：`color.range`（自訂色列表）> `color.scheme`（對映 matplotlib cmap，如 rainbow）> theme 預設；接進 `_render_chart` 調色盤（:305） | CONFIG-ONLY → **usable**（sev-weak：低/高 severity 換的是「哪組顏色」，變動像素量近似，正常） | bar, line, scatter, pie |
| 4 | `inconsistent_intervals` | MED | (a) 渲染器尊重 `x/y_axis.tick_values`（`matplotlib_renderer.py:989-996, 1024-1031`）；(b) manipulator 改輸出**軸資料空間**的 tick 值——數值 x 軸（年份等）給實際 x 值、類別軸給位置索引（`src/agents/red_agent/manipulators/axis.py:398-410`；原本一律給 row index，在數值軸上落在範圍外＝只是把刻度擦掉） | CONFIG-ONLY → **OK(4/4)** bar/area、usable line | bar, line, area |
| 5 | `dual_axis_manipulation` | MED | `_render_secondary_axis`（`matplotlib_renderer.py:897-950`，於 render() :213 呼叫）：讀 `y_axis_secondary`，twinx 畫次軸虛線序列，套用被操縱的 min/max scale | CONFIG-ONLY → **usable** | bar, line（area 無適用 case：合成 fallback 表僅單一數值欄，與修復前相同） |
| 6 | `area_size_manipulation` | MED | scatter：`_distorted_point_sizes` 消費 `options.size_scale`（radius/sqrt_radius/linear_radius → 指數 2.0/1.5/1.2）（`matplotlib_renderer.py:537-580`）；pie：wedge 角度 ∝ value^exponent（`_pie_attack_params` :690-696） | CONFIG-ONLY → **OK(4/4)** scatter | scatter（pie 見 §4 caveat） |
| 7 | `bubble_size_scaling` | MED | 同上 helper 消費 `options.bubble_scale` + `options.size_multiplier`；`_render_scatter`(:588-618) 與 `_render_bubble`(:626-634) 都接 | CONFIG-ONLY → **OK(4/4)** | scatter |
| 8 | `misrepresentation` | MED-HARD | **有做**：bar 在 `options.label_mismatch_enabled` 時畫「與視覺不符的數值標籤」（`label_distortion` 比例、`exaggerate_largest` 只誇大最大值）（`matplotlib_renderer.py:387-409`）；pie 的 autopct 依 distortion 說謊（`_pie_attack_params` :707-712）。無需大改架構 | CONFIG-ONLY → **usable** bar | bar（pie 見 §4 caveat） |
| 9 | `3d_distortion` / `perspective_distortion` | HARD | **依指示不修**，維持排除 | CONFIG-ONLY → CONFIG-ONLY | —— |
| 10 | 附帶：`chart_type_mismatch` 負值 pie crash | — | Guard 在 manipulator（`design.py:250-283`）：轉 pie/donut 且值欄含負值時**跳過該轉換**——映射表有非 pie 選項就 fallback（scatter→bar）、沒有就誠實回報 failure（line→pie/donut 皆 pie 家族）。**選「跳過」不選 abs**：abs 會偷改資料語意，渲染圖將呈現超出宣稱 label 的操縱 | （crash 風險）→ guard 驗證 4/4 通過 | 不變：bar, line, scatter, pie |

**修復原則遵守**：所有渲染器新路徑都 default-off（欄位為 None/False/缺 key 時走原碼路徑）→ 乾淨 config byte-identical（§3 gate 4）。

## 3. 門檻（任務 4）——全部通過

| Gate | 結果 |
|---|---|
| 原 12 種修復後仍 usable、usable 格子不減少 | ✅ **零回歸**：41 個 pre-usable 格子在 POST 全部仍 usable（程式化比對 PRE/POST JSON）。註：`chart_type_mismatch/scatter` 的 flag 從 OK(4/4) 變 usable(sev-weak)——修復前該格的「severity 有差」其實是**低 severity 轉 pie 時 render crash（diff=0）造成的 artifact**；guard 後低 severity fallback 成 bar 正常渲染，格子仍 usable 且更誠實 |
| 新增可用 ≥ 4 種 | ✅ **+8**（EASY+MED 7 個候選全過 + misrepresentation） |
| pytest 全套 | ✅ 1893 passed / 22 skipped；8 failed **全 pre-existing**（§5） |
| 乾淨 config 輸出不變（≥4 張基準圖） | ✅ 5 張（bar/line/scatter/pie/histogram，走 `build_baseline_chart` + `render_chart(matplotlib)`）修復前後 **sha256 byte-identical** |

**矩陣總量對照**（70 cells、同一合成資料、同一碼路徑）：

| 指標 | PRE（修復前） | POST（修復後） |
|---|---|---|
| usable 操縱器 | 12 | **20** |
| usable 格子（effective+label_ok） | 41 | 57 |
| full-pass 4/4 格子 | 10 | 12 |
| CONFIG-ONLY（renderer gap） | 23 | 7 |
| render-fail / no-op | 0 / 0 | 0 / 0 |

殘留 CONFIG-ONLY 7 格 = 3d_distortion(2) + perspective_distortion(2)（HARD，不修）+ area_size/pie、misrepresentation/pie、outlier_hiding/scatter（後三者見 §4）。

結果檔：`experiments/results/red_combo_stepC_matrix_local_synth_PREFIX.json` / `..._POSTFIX.json`。

## 4. Server 真實資料池重跑時的注意事項

1. **pie 基線圖有一個 pre-existing 的上游 quirk（本次未修，因會改變乾淨圖輸出）**：`build_baseline_chart` 對 pie 也寫 `y_axis.min/max`，渲染器對 pie axes 套 `set_ylim` + `axis('equal')` → **圓餅本體被壓出視野外**（畫面只剩擠壓的 % 文字與 auto-legend；即 log 裡大量 "Ignoring fixed y limits..."）。後果：所有「改 wedge 角度/顏色」的攻擊在 pie 格子的像素差被壓到極小——`area_size/pie`（frac 0.0022）與 `misrepresentation/pie`（0.0011）就是這樣卡在 0.003 門檻下，**不是**新渲染路徑沒生效（值已驗證有變換）。server 上同一 builder 同一現象。若之後決定修（builder 對 pie 不寫 y bounds、或渲染器對 pie 跳過 cartesian axis config），這兩格預期翻正——但這會改變 pie 乾淨圖，**需主 agent 決策**（影響 Blue 的訓練分布）。
2. **outlier_hiding/scatter 仍 CONFIG-ONLY 是資料面現象**：primary scatter 表的 IQR 內距太寬，高 severity 也沒移除任何點（config/data 有變、像素沒變）。server 真實池上該格原本就不在 usable 清單（server usable = bar/line/pie），非本次範圍。
3. **legend_manipulation 只在 pie 有適用 case**：非 pie 圖需要 `color_field` 才有 legend，`build_baseline_chart` 不設 color_field —— server 上同樣只有 pie 格。若未來 baseline 加多系列圖，`_configure_legend`（cartesian 路徑）本來就尊重 show/position，應可直接受益。
4. **severity 語意變更（兩處，會影響帶 severity 的重放/oracle 對照）**：(a) legend_manipulation 門檻 rescale（hide 從 >0.8 → ≥0.5 等）；(b) inconsistent_intervals 的 `tick_values` 從 row index 改為軸資料空間值。舊 log 若存了 config diff，重放渲染結果會不同（修復前反正是 silent-drop，實務影響：無）。
5. **chart_type_mismatch 對負值資料的成功率會降**：line+負值 → 誠實 failure（映射表只有 pie/donut）。Misviz 池 6.6% 表含負值 → Red 在這些表上該型攻擊會被 gate 掉，屬預期行為（原本是 render crash 整張丟失）。
6. 一個既有測試更新：`tests/agents/test_red_agent_manipulators.py::test_medium_severity_swaps_labels` 原本把「hide/reposition 不可達」寫死成預期行為（docstring 自己註明是 clamp 造成）；已改為驗證新門檻映射並**新增** `test_high_severity_hides_legend`。
7. `tests/training/test_trainer.py::test_create_baseline_chart` 是**未播種的 flaky test**（trainer `_create_baseline_chart` 用全域 `random.choice` 選 chart type，測試斷言 == "bar"；在未修復 tree 上 8 跑 7 敗）。與本次改動無關，建議另開 issue。

## 5. pytest 失敗清單（全 pre-existing，已在未修復 tree 重現）

`test_unknown_pattern_detector.py::test_mixed_known_unknown`（已知）、`::test_magnitude_factor_numeric`、`test_multi_seed_runner.py::test_create_trainer_config_updated_epochs`、`test_v14_real_blue.py`×2（環境缺 `datasets` 模組類）、`test_v15_phase2.py`×2（同）、`test_trainer.py::test_create_baseline_chart`（§4.7 flaky）。以 `git stash` 還原後逐一重跑確認同樣失敗（或 flaky），非本次引入。

## 6. 建議的新 USABLE_COMBO_TYPES（只建議，不動 combo_pipeline.py）

現行 12 種（`src/agents/red_agent/combo_pipeline.py:54-67`）之外，**建議加入 8 種**：

```python
USABLE_COMBO_TYPES = [
    # —— 原 12（不變）——
    "truncated_axis", "inverted_axis", "non_linear_scale",
    "aspect_ratio_distortion", "chart_type_mismatch", "cherry_picking",
    "outlier_hiding", "baseline_manipulation", "binning_manipulation",
    "aggregation_deception", "framing_bias", "misleading_annotation",
    # —— 本次新增可用 8 ——
    "missing_axis_labels",      # bar, line, scatter — 4/4
    "inconsistent_intervals",   # bar, line, area — bar/area 4/4
    "color_manipulation",       # bar, line, scatter, pie
    "dual_axis_manipulation",   # bar, line
    "area_size_manipulation",   # scatter — 4/4
    "bubble_size_scaling",      # scatter — 4/4
    "legend_manipulation",      # pie
    "misrepresentation",        # bar
]
```

`USABLE_MANIPULATORS_BY_CHART_TYPE`（:75-102）建議增量：
- **bar** += `missing_axis_labels, inconsistent_intervals, color_manipulation, dual_axis_manipulation, misrepresentation`
- **line** += `missing_axis_labels, inconsistent_intervals, color_manipulation, dual_axis_manipulation`
- **scatter** += `missing_axis_labels, color_manipulation, area_size_manipulation, bubble_size_scaling`
- **pie** += `color_manipulation, legend_manipulation`
- **area** += `inconsistent_intervals`（4/4；dual_axis 理論適用但本機無 2-數值欄 area case，建議 server 池確認後再加）
- **histogram** 不變

採納前建議先在 server 真實池重跑 `manipulator_validation_matrix.py`（不帶 `--synthetic`）覆核，特別是 §4.1-4.2 的格子。

## 7. 檔案清單

| 檔案 | 變更 |
|---|---|
| `src/rendering/matplotlib_renderer.py` | 7 個渲染缺口修復（show_title / tick_values / color / twinx / point sizes / pie 攻擊參數 / bar 標籤謊報），全部 default-off |
| `src/agents/red_agent/manipulators/axis.py` | inconsistent_intervals：tick_values 改軸資料空間 |
| `src/agents/red_agent/manipulators/design.py` | chart_type_mismatch 負值 pie guard；legend_manipulation 門檻 rescale |
| `experiments/red_combo/manipulator_validation_matrix.py` | `--synthetic`（SyntheticDataPool）+ `--out` |
| `tests/agents/test_red_agent_manipulators.py` | legend 門檻測試更新 + 新增 hide 測試 |
| `experiments/results/red_combo_stepC_matrix_local_synth_{PREFIX,POSTFIX}.json` | 修復前/後矩陣 |
