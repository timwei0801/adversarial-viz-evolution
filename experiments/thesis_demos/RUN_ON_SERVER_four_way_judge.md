# Server 端任務書：四方判定者比較（藍方 / Opus / Sonnet / llava）

> **給 server 上的 Claude Code 讀**。在 server 開 Claude Code（用同一個 Max 帳號登入），
> 把這份檔丟給它：「請讀 `experiments/thesis_demos/RUN_ON_SERVER_four_way_judge.md` 並照做」。
> 走 Max 額度（子 agent），不碰 API key。

## 目標

對同一批 140 張圖（`data/thesis_demos/external/manifest.json`），用四個判定者各自判斷
「這張圖有沒有誤導」，最後出一張 BalAcc / AUC / FPR / recall 的比較表。

四方：
- **blue** — 我們的藍方 critic（`outputs/phase2/stage1_critic_r5.pt`，要 GPU）
- **opus** — Claude Opus 4.8（子 agent 看圖判定，走 Max）
- **claude** — Claude Sonnet 4.6（子 agent 看圖判定，走 Max）
- **llava** — 本地 Ollama `llava:13b`（API 腳本，本地免費）

**鐵則（論文公平性）**：opus / claude / llava 三方必須拿到**相同輸入**——一張圖 +
下面那段固定 prompt，**單輪、只看圖、不上網、不用其他工具**。模型是唯一變因。

---

## 前置檢查

```bash
# 圖在不在（應 = 140）
python - <<'PY'
import json; from pathlib import Path
m=json.load(open('data/thesis_demos/external/manifest.json'))['items']
ok=sum(Path(it['image']).exists() for it in m)
print(f'manifest {len(m)} 張，存在 {ok} 張')
PY
```
若不是 140，先處理圖路徑再繼續。

---

## 步驟 1：藍方（GPU，最快也最穩，先跑）

```bash
CUDA_VISIBLE_DEVICES=1 python experiments/thesis_demos/demo_external_baseline.py --part blue
```
產出 `data/thesis_demos/external/judge_blue.json`（含 verdict + 28-type 規則 reason）。

> 想要藍方更自然的白話理由（可選，論文展示用）：
> `CUDA_VISIBLE_DEVICES=1 python experiments/thesis_demos/demo_blue_explain.py --part explain --llm opus`
> 這顆 LLM 只當翻譯員，不改判定。

## 步驟 2：llava（本地 Ollama，API 腳本，免費）

```bash
python experiments/thesis_demos/demo_external_baseline.py --part judge --judge llava --workers 2
```
產出 `judge_llava.json`。（需 Ollama 起著且有 `llava:13b`。）

## 步驟 3：Opus + Sonnet（子 agent 走 Max，**不要用 API 腳本**）

這兩個用 **Claude Code 子 agent** 跑，才是走 Max 額度。做法：

### 3a. 切批
讀 manifest，把 140 張切成數批（建議每批 10～14 張，fan-out 多個子 agent 並行）：

```bash
python - <<'PY'
import json
m=json.load(open('data/thesis_demos/external/manifest.json'))['items']
B=12
batches=[m[i:i+B] for i in range(0,len(m),B)]
print(f'{len(m)} 張 -> {len(batches)} 批（每批 {B}）')
for bi,b in enumerate(batches):
    json.dump([{ "sid":x["sid"], "image":x["image"] } for x in b],
              open(f'data/thesis_demos/external/_batch_{bi:02d}.json','w'))
print('已寫 _batch_*.json')
PY
```

### 3b. 對每個模型（先 opus 再 claude），fan-out 子 agent

對 **每一批**，派一個子 agent，**逐字**用下面的指令（把 `<MODEL>` 換成 `Opus 4.8`
或 `Sonnet 4.6`，`<BATCH_FILE>` 換成該批檔名）：

> 你是資料視覺化誤導偵測器。讀 `<BATCH_FILE>`（一個 JSON 陣列，每筆有 sid 和 image
> 路徑）。對**每一張圖**，只看圖片本身，套用下面這段判準，輸出判定。
> **不要上網、不要用任何工具、不要看其他檔案，只看圖。**
>
> 判準（與其他判定者完全相同）：
> ```
> A chart is 'misleading' if it uses a deceptive technique that distorts the
> reader's takeaway — e.g. a truncated / non-zero y-axis on bars, an inverted axis,
> a log scale hiding growth, a distorted aspect ratio, cherry-picked points, a
> hidden baseline, or dropped outliers. A chart is 'not misleading' if it
> represents the data faithfully, even if it is busy or complex.
> ```
>
> 你的最終回覆**只能是**一個 JSON 陣列，每張圖一筆，格式：
> ```json
> [{"sid":"...","pred_misleading":true,"confidence":0.0,"reason":"one short sentence"}]
> ```
> confidence = 0~1 的「這張圖有多誤導」。把這個陣列**寫到檔案**
> `data/thesis_demos/external/_verdict_<MODEL_TAG>_<同批號>.json`（MODEL_TAG=opus 或 claude）。

> **重要**：要讓子 agent 真的用 Opus／Sonnet，spawn 時用 `model: 'opus'` /
> `model: 'sonnet'` 參數（Agent 工具 / Workflow 的 `model` 欄位）。這樣才是「模型是
> 唯一變因」——同 prompt、同圖、只有模型不同。

### 3c. 收集成標準 JSON

```bash
# opus
python experiments/thesis_demos/agent_judge_collect.py \
    --judge opus --model claude-opus-4-8 \
    --verdicts data/thesis_demos/external/_verdict_opus_*.json
# sonnet
python experiments/thesis_demos/agent_judge_collect.py \
    --judge claude --model claude-sonnet-4-6 \
    --verdicts data/thesis_demos/external/_verdict_claude_*.json
```
工具會檢查 140 張**有沒有漏**——若有 missing，補跑那幾批的子 agent 再 collect 一次。

## 步驟 4：出表

```bash
python experiments/thesis_demos/demo_external_baseline.py --part report
```
讀全部 `judge_*.json`，印四方表（順序：blue → opus → claude → llava），寫
`external_baseline_result.json`。

---

## 完成後給回主線的東西
- `judge_blue.json` / `judge_opus.json` / `judge_claude.json` / `judge_llava.json`
- `external_baseline_result.json`（四方 BalAcc/AUC/FPR/recall）
- 把這四個 json 拷回本機，主 agent 就能更新 item3 的 HTML 報告。

## 公平性備註（寫進論文）
- 三個外部判定者（opus/claude/llava）**同 prompt、同圖、單輪、只看圖、無工具**。
- 藍方是**訓練過的可微分本地 critic**——這是**設計上的自變數**（有訓練 vs 沒訓練），
  不是 bug；本實驗的研究問題就是「訓練過的專科 critic vs 基礎/主流模型」。
- 「真實圖」那一組有**來源混淆**（誤導圖來自 MisleadingChartQA、誠實圖來自 HTP，
  畫風天生不同），高分可能來自分辨來源而非偵測誤導——**乾淨的比較看合成那一欄**。
- 子 agent 比裸 llava 多了「agent 外殼」，但因為我們**禁用工具/上網/多輪**，實質仍是
  單次看圖判定；若要更嚴格，可註明此點為 limitation。
```
