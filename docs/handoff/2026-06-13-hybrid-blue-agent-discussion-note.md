# Hybrid Blue Agent 討論整理

日期：2026-06-13

## 核心結論

目前的問題不是紅方生不出 17 類攻擊，而是原本的 Blue 只是一顆「看圖模型」，它主要看畫面上有沒有奇怪或複雜的東西。因此：

- 畫面上多東西、變怪、變複雜的攻擊，Blue 比較容易抓到。
- 把東西拿掉的攻擊，Blue 反而可能更放心。
- 只靠文字或語意騙人的攻擊，Blue 幾乎看不到。

所以如果目標是讓同一顆 visual-only Blue 自己學會全部 17 類，風險很高；但如果目標是讓整個系統能防住 17 類，方向是可行的：把 Blue 升級成多模組的 **Hybrid Blue Agent**。

## Hybrid Blue Agent 是什麼

原本設計：

```text
Red 生成圖 → 單一 Blue 看圖片 → Blue 打分 → Red 根據分數更新
```

升級後：

```text
Red 生成圖 + config + 原始資料 + 標題/軸名/圖例
  ↓
Hybrid Blue Agent 檢查
  1. 看圖 Blue 模型
  2. 規則檢查器
  3. 文字語意檢查器
  4. 分數融合器
  ↓
Blue agent 給總分
  ↓
Red 根據總分更新
```

也就是說，Blue 不再只是「一顆眼睛」，而是一個完整評審系統。

## 三個主要模組

### 1. 看圖 Blue 模型

負責抓畫面上真的有視覺痕跡的攻擊，例如：

- 雙軸操弄
- 不等距刻度
- binning 操弄
- 面積大小操弄
- 泡泡大小縮放
- 顏色操弄
- 累積濫用

這部分仍然可以補資料、重訓、凍結後當 Phase 2 評審的一部分。

### 2. 規則檢查器

負責抓「把東西拿掉」的攻擊。這類不適合只靠圖片模型，因為畫面變乾淨後 Blue 可能反而降低懷疑。

例子：

- 有 x/y 軸但沒有軸標籤 → 可疑
- 有 color/category encoding 但沒有圖例 → 可疑
- 原始資料有 uncertainty/error/CI 欄位，但圖沒有畫誤差線或信賴區間 → 可疑

這種模組通常不是神經網路，而是我們寫好的 deterministic rule。它一開始不會自己進化，但可以在每輪對抗後根據 Red 找到的新洞被人工更新。

### 3. 文字語意檢查器

負責抓「文字騙人」或「語意不一致」的攻擊。

例子：

- 標題說「平均收入」，但實際畫的是「使用者數」
- 標題說「A 導致 B」，但圖只顯示相關
- 圖說「風險比例」，但實際畫的是絕對人數
- 圖例標籤和實際 series 對不起來

這個模組可以一開始用 prompt / rule / LLM verifier 做。之後如果累積足夠資料，也可以再訓練成一個模型。

## 這樣還算原本的對抗嗎？

算，但定位要改清楚。

原本是：

```text
Red generator vs 單一 Blue model
```

升級後是：

```text
Red generator vs Blue evaluator system
```

也就是說，對抗還在，只是防守方從一顆神經模型，升級成一個多模組評審系統。

這在安全與對抗設定裡是合理的，因為防守方本來就可以包含模型、規則、工具、檢查器和融合機制。只要 Red 的 reward 是根據整個 Blue agent 的總分來算，Red 仍然是在對抗 Blue。

## 其他模組會不會自己進化？

一開始不會。

比較準確的說法是：

```text
單次 Phase 2 實驗中：
Red 進化，Blue agent 固定

多輪實驗之間：
我們根據 Red 找到的漏洞升級 Blue agent
```

例如：

- 看圖模型漏掉 → 補資料、重訓 visual Blue
- 規則檢查器漏掉 → 加新規則
- 文字語意檢查器漏掉 → 改 prompt、加語意規則、或訓練 verifier
- 融合分數太鬆 → 調 threshold 或改融合公式

因此它仍然可以形成軍備競賽：

```text
R4：Red 攻固定 Blue agent
R4 結束：分析 Red 鑽到哪裡
R5：升級 Blue agent
R5：Red 再攻新版 Blue agent
```

## 它可以像原本設計一樣凍結後當 Phase 2 評審嗎？

可以。

只是凍結的對象不再是一顆單一模型，而是整個 Blue agent。

凍結代表：

- 看圖 Blue 模型權重不動
- 規則檢查器規則不改
- 文字語意檢查器 prompt / model / threshold 不改
- 分數融合公式不改

然後 Phase 2 中 Red 每次產生圖，就用這個固定的 Blue agent 打分。

## Phase 2 分數怎麼合併

保守做法：

```text
blue_score = max(
  visual_blue_score,
  linter_score,
  semantic_score
)
```

意思是只要其中一個模組覺得可疑，Blue 就算抓到了。

如果要比較平滑，也可以：

```text
blue_score = weighted_sum(
  visual_blue_score,
  linter_score,
  semantic_score
)
```

但如果目標是防守，`max(...)` 比較不容易讓某個強訊號被平均掉。

## 對 17 類攻擊的處理方式

```text
視覺型攻擊 → 看圖 Blue 抓
刪除型攻擊 → 規則檢查器抓
文字/語意型攻擊 → 文字語意檢查器抓
```

因此升級後不是保證一做完就 17 類全部滿分，但 17 類都會有對應偵測路線，不再全部壓在同一顆 visual Blue 身上。

最重要的差別：

```text
只看圖片 → 很多語意騙術抓不到
看圖片 + config + 原始資料 + 標題/軸名/圖例 → 可以查出圖有沒有說謊
```

## 最白話的一句話

原本的 Blue 只有眼睛，所以只能抓畫面怪不怪。

新版 Blue agent 會有：

- 眼睛：看圖形有沒有怪
- 規則腦：查有沒有少必要資訊
- 語意腦：查文字和資料有沒有對起來

考試期間這個 Blue agent 是固定的，所以仍然可以當 Phase 2 的 frozen judge。Red 還是會去攻它；如果 Red 又找到洞，就代表下一輪要升級 Blue agent 的某一個模組。
