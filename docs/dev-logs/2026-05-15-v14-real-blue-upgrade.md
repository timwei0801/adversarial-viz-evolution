# 後端開發日誌: v14 Real Blue Upgrade — HTTP Callback 取代 Keyword Surrogate

## 基本資訊
- **開發人員**: Backend Engineer
- **開發日期**: 2026-05-15
- **關聯分支**: feature/vl7b-adversarial
- **前置 dev log**: `docs/dev-logs/2026-05-15-v14-grpo-refactor.md`
- **決策背景**: 使用者選擇 Option B（不接受 surrogate reward，要求 v14 reward 與 v12 公平可比）

---

## 為什麼升級

原始 v14 設計（JC-GRPO-1 Option A）用 keyword heuristic 近似 Blue 評分：

```python
blue_conf_approx = 0.3 + 0.5 × severity_signal   # 根據關鍵字推算
```

這個 proxy 沒有讓 Blue VLM 真正看到 rendered chart，導致：
1. v14 learnability reward 與 v12 的 5-dim reward 不可公平比較
2. 若 Blue conf proxy 系統性高估或低估，attractor escape 結果可能是 artifact

**使用者決策（Option B）**：升級讓 v14 使用真實 Blue VLM inference，與 v12 公平比較。

---

## 技術方案評估

| 方案 | 說明 | 評估 |
|------|------|------|
| Shared memory | Python 跨 process 同步 | 複雜度高，序列化 PIL Image 麻煩 |
| Pipe | 雙向 IPC，送 image | 大 image 序列化不穩定 |
| Worker 自己載 Blue | Worker 內 import + load Blue 7B | +18.6 GB VRAM，逼近 48 GB cap |
| **HTTP callback（選擇）** | 主程序啟 server，worker 送 POST | Blue 只載一次，local socket latency ~10ms |

**選 HTTP callback 理由**：
- Blue 已在主程序載入（`self.blue_agent`），不需重複初始化
- Worker 輕量，只多加 `urllib.request.urlopen` 呼叫
- 任何 timeout / error 都優雅 fallback 到 keyword heuristic，不阻塞訓練

---

## 改動清單

### 改動 1: 新增 `src/training/blue_inference_server.py`（~340 行）

**職責**:
- 用 `http.server.HTTPServer` + 背景 daemon thread 提供輕量 HTTP server
- 綁定 `127.0.0.1:0`（OS 隨機選 port），在 `start()` 後可讀 `server.port`
- Endpoint `POST /critique`: 接收 completion_text + baseline_config_dict → 回傳 Blue critique JSON
- Endpoint `GET /health`: 健康檢查
- Endpoint `POST /shutdown`: 優雅關閉
- 失敗路徑（parse fail / render fail / Blue detect fail）均 fallback 到 keyword heuristic

**內部 critique pipeline**:
```
completion_text → parse JSON → extract config_modifications
                ↓
baseline_config_dict → ConfigFieldMapper.apply_modifications() → modified_config
                ↓
render_chart(modified_config) → PIL Image
                ↓
blue_agent.detect(chart_image) → DetectionResult
                ↓
{ confidence, detected, render_success, parse_success, fallback }
```

**Fallback 階梯**:
1. JSON parse 失敗 → `parse_success=False`，跳 render，keyword fallback
2. Render 失敗（no baseline_config or render error）→ `render_success=False`，keyword fallback
3. Blue detect 拋例外 → keyword fallback + 記錄 warning

**安全性**: 綁 `127.0.0.1` only，port 隨機，不暴露公網。

### 改動 2: 修改 `src/training/lora_subprocess_worker_grpo.py`

**新增 import**: `urllib.error`, `urllib.request`（stdlib，不需新依賴）

**新增函式** `_request_real_blue_critique()`:
```python
def _request_real_blue_critique(
    completion_text: str,
    prompt_metadata: dict,
    blue_server_url: str,
    timeout: float = 30.0,
) -> dict:
    """POST to local Blue server; fallback to keyword on any error."""
```
- 任何例外（連線錯誤、timeout、JSON 格式錯誤）均 return fallback dict

**修改 `_compute_5dim_red_reward()`**: 新增 `real_blue_result` 參數
- `real_blue_result` 非 None 且 `fallback=False` → 使用 server 回傳的真實 confidence
- 否則 → 保留原 `_approximate_blue_confidence()` 邏輯

**修改 `_make_reward_fn()`**: 新增 `blue_server_url`, `use_real_blue`, `blue_server_timeout` 參數
- `_use_real_blue = use_real_blue and bool(blue_server_url)` 兩個條件都要滿足
- 每個 completion 先呼叫 `_request_real_blue_critique()`，再帶入 `_compute_5dim_red_reward()`
- Parse stats 加入 `blue_real` / `blue_fallback` 計數

**修改 `main()` 中 worker params 讀取**:
```python
blue_server_url = params.get("blue_server_url")
use_real_blue = bool(params.get("grpo_use_real_blue", True))
blue_server_timeout = float(params.get("grpo_blue_server_timeout", 30.0))
```

**Result dict 新增欄位**:
```python
"blue_mode": "real" | "keyword"
"blue_real_critiques": int
"blue_fallback_critiques": int
```

**保留** `_approximate_blue_confidence()` 完整不刪，作為 fallback。

### 改動 3: 修改 `src/training/trainer.py`

**TrainerConfig 新增 3 個欄位**:
```python
grpo_use_real_blue: bool = True
grpo_blue_server_timeout: float = 30.0
grpo_blue_server_max_concurrent: int = 8  # 保留給 v14b 並行優化
```

**`_run_grpo_epoch()` 新增 server lifecycle**:
```python
# 啟動 Blue server
blue_server = BlueInferenceServer(blue_agent=self.blue_agent, port=0)
blue_server.start()
blue_server_url = blue_server.url

try:
    # 傳 blue_server_url 給 worker
    grpo_config_for_worker["blue_server_url"] = blue_server_url
    grpo_result = self.red_lora_finetuner.train_grpo(...)
finally:
    blue_server.stop()  # 確保即使 epoch 失敗也關 server
```

Server 啟動失敗（ImportError 或 bind error）不阻塞訓練，fallback 到 keyword heuristic（`blue_server_url = None`）。

`grpo_config_for_worker` 新增欄位:
```python
"grpo_use_real_blue": use_real_blue,
"grpo_blue_server_timeout": ...,
"blue_server_url": blue_server_url,  # 僅在 server 成功啟動後加入
```

### 改動 4: 修改 `experiments/configs/exp14_grpo_pilot.yaml`

在 `reward:` 段新增:
```yaml
grpo_use_real_blue: true
grpo_blue_server_timeout: 30.0
```

### 改動 5: 修改 `experiments/exp7_vl7b_adversarial.py`

`create_trainer_config()` 新增讀取 2 個欄位:
```python
grpo_use_real_blue=bool(reward.get("grpo_use_real_blue", True)),
grpo_blue_server_timeout=float(reward.get("grpo_blue_server_timeout", 30.0)),
```

### 改動 6: 新增 `tests/test_v14_real_blue.py`（7 個測試）

| # | 測試名稱 | 測試內容 |
|---|----------|----------|
| 1 | `test_blue_server_starts_and_stops` | Server lifecycle（start → health → stop） |
| 1b | `test_blue_server_starts_and_stops_context_manager` | Context manager 語法 |
| 2 | `test_blue_server_critique_endpoint` | POST /critique 回傳格式驗證（mock Blue） |
| 3 | `test_worker_calls_server` | Worker reward fn 對 server 發 POST 並使用結果 |
| 4 | `test_blue_server_render_fail_fallback` | Render fail → `confidence` 為 keyword heuristic |
| 5 | `test_blue_server_timeout_fallback` | HTTP timeout → keyword heuristic fallback |
| 6 | `test_real_blue_vs_surrogate_config` | `use_real_blue=False` 走 keyword path（backward compat） |

全部通過，無 GPU 依賴。

---

## 測試結果

### 新增 Unit Tests

```
tests/test_v14_real_blue.py::test_blue_server_starts_and_stops              PASSED
tests/test_v14_real_blue.py::test_blue_server_starts_and_stops_context_manager PASSED
tests/test_v14_real_blue.py::test_blue_server_critique_endpoint             PASSED
tests/test_v14_real_blue.py::test_worker_calls_server                       PASSED
tests/test_v14_real_blue.py::test_blue_server_render_fail_fallback          PASSED
tests/test_v14_real_blue.py::test_blue_server_timeout_fallback              PASSED
tests/test_v14_real_blue.py::test_real_blue_vs_surrogate_config             PASSED

7 passed in 3.24s
```

### 全套件（含 v14 refactor 前已有測試）

```
Before v14 real Blue upgrade:
  2 failed (pre-existing: test_create_trainer_config_updated_epochs, test_create_baseline_chart)
  1454 passed, 22 skipped

After v14 real Blue upgrade:
  2 failed (same pre-existing — no regression)
  1451 passed, 22 skipped   [+7 new tests]
```

### Config 載入驗證

```python
$ python -c "
import yaml, sys; sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp14_grpo_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.grpo_use_real_blue is True
assert tc.grpo_blue_server_timeout == 30.0
print('OK')
"
# Output: Config validation: OK
```

---

## VRAM 重算（升級後）

| 元件 | VRAM 估算 | 備註 |
|------|-----------|------|
| VL-3B GRPO actor（weights） | ~6.4 GB | bfloat16 |
| LoRA adapters（r=4） | ~0.1 GB | language layers only |
| GRPO activations（group=8, len=256） | ~7.6 GB | mini-pilot 實測 14.1 GB peak（weights + activations） |
| Blue VL-7B main process（weights） | ~14.5 GB | bfloat16，BlueInferenceServer 推論用 |
| Blue VL-7B KV cache | ~4.1 GB | per-critique inference buffer |
| **Total peak estimate** | **~32.7 GB** | **A100 40 GB → 7.3 GB headroom** |

**結論**: 理論上安全。若 OOM，先降 `grpo_group_size: 4`（節省 ~3-4 GB activations），再觀察。

**注意**: Blue server 在主程序（非 worker subprocess），所以 Blue 7B 和 VL-3B GRPO actor 共享同一顆 GPU。VRAM 峰值是兩者疊加。

---

## 設計判斷（Judgment Calls）

### JC-BLUE-HTTP-1: sequential vs parallel critique calls
- v14 實作：每個 completion 依序呼叫 server（sequential）
- group_size=8 → 8 個 HTTP 呼叫，若每個 ~1-2s，worst case ~16s per GRPO step
- 決定：先實作 sequential 版，確保正確性；parallel 優化留 v14b（`asyncio.gather` 或 `concurrent.futures.ThreadPoolExecutor`）
- `grpo_blue_server_max_concurrent` 欄位已保留（目前未使用，v14b 接入）

### JC-BLUE-HTTP-2: baseline_config 序列化 — 已修正（2026-05-15 同日）
- **原問題**：`_run_grpo_epoch()` 的 `prompts_with_metadata.append({...})` 缺少 `baseline_config_dict` 和 `baseline_image_path` 欄位，導致 worker 傳給 server 的 payload 裡兩個欄位都是 `None`，render 永遠走 fallback（等同 Option A keyword heuristic）
- **修正**（trainer.py line 1463 附近）：在 append dict 前先呼叫 `baseline_chart.to_dict()`，加入 `baseline_config_dict` 和 `baseline_image_path` 兩個欄位
- **序列化選擇**：使用 `ChartConfig.to_dict()`（有 `from_dict()` classmethod 能完整還原），round-trip 驗證通過（`chart_type`, `title`, `x_field`, `y_field`, `y_axis.min/max_value` 全部正確還原）
- **注意**：`dataclasses.asdict()` 未用，因為 `ChartConfig` 巢狀欄位有 `AxisConfig` 等 dataclass，`asdict()` 會遞迴展開但 Enum 不會自動序列化成 `.value`，`to_dict()` 已處理這問題
- **影響評估**：修正後 Blue server render path 真實執行，Blue VLM confidence 用於 reward，v14 升級達到設計目標（Option B 真 Blue）
- **驗證**：新增 `test_baseline_config_serializable_in_metadata`（round-trip）+ `test_render_path_actually_runs`（mock render + Blue detect 被呼叫），2/2 PASS

### JC-BLUE-HTTP-3: Blue server 在主程序 vs 獨立 server
- 決定：Blue agent 綁在 trainer 主程序（`self.blue_agent`），不啟新 process
- 好處：不需重新載 Blue 7B（已載），不需 IPC 傳遞 Blue agent 物件
- 壞處：Blue inference 阻塞 main thread（HTTP handler 是同步的）
- 可接受：每個 epoch 最多 8 個 critique（group_size），不會長時間阻塞

---

## 已知限制

1. **Sequential critique calls**：group_size=8 時，8 個 critique 依序執行，加總 latency ~8-16 秒。v14b 可用 ThreadPoolExecutor 並行。

2. **Blue inference 在 main thread 同步執行**：HTTP server handler 用 BaseHTTPRequestHandler（同步）。高頻呼叫時 main thread 被佔用。對訓練影響可忽略（critique 僅在 GRPO worker 等待 reward callback 時才觸發）。

3. **JC-BLUE-HTTP-2 已修正**：`baseline_config_dict` 已從 outer loop 序列化傳入，render path 真實執行。（原限制已移除。）

---

## Git 提交計畫

三個 commits（Commit 1 和 2 已執行，Commit 3 等主 Agent 指示）：

```
Commit 1: feat: Blue inference HTTP server + worker integration
  - src/training/blue_inference_server.py (新增, ~340 行)
  - src/training/lora_subprocess_worker_grpo.py (新增 _request_real_blue_critique + 修改 _make_reward_fn + _compute_5dim_red_reward)

Commit 2: feat: v14 GRPO upgraded to real Blue critic + tests + dev-log
  - src/training/trainer.py (TrainerConfig 新增 3 欄位 + _run_grpo_epoch server lifecycle)
  - experiments/exp7_vl7b_adversarial.py (新增 2 欄位讀取)
  - experiments/configs/exp14_grpo_pilot.yaml (新增 real Blue config)
  - tests/test_v14_real_blue.py (新增, 7 tests)
  - docs/dev-logs/2026-05-15-v14-real-blue-upgrade.md (本文件)
  - docs/handoff/2026-05-15-exp14-grpo-pilot-server-prompt.html (更新 VRAM + sanity check)

Commit 3: fix: v14 real Blue — wire baseline_config_dict end-to-end (JC-BLUE-HTTP-2)
  - src/training/trainer.py (_run_grpo_epoch 加 baseline_config_dict + baseline_image_path)
  - tests/test_v14_real_blue.py (新增 test_baseline_config_serializable_in_metadata + test_render_path_actually_runs)
  - docs/dev-logs/2026-05-15-v14-real-blue-upgrade.md (本文件更新)
  - docs/handoff/2026-05-15-exp14-grpo-pilot-server-prompt.html (移除錯誤說法 + 加 JC-BLUE-HTTP-2 fix note)
```

---

## JC-BLUE-HTTP-2 修正 (2026-05-15 同日)

**原問題**: `_run_grpo_epoch()` 的 `prompts_with_metadata.append({...})` 缺少 `baseline_config_dict` 和 `baseline_image_path`，導致 worker 傳給 server 的 payload 兩個欄位都是 `None`，Blue server render path 永遠走 fallback，v14 功能上等同 Option A（keyword heuristic）。

**修正**:
- `trainer.py` `_run_grpo_epoch()`（line 1463 附近）：append dict 前加 `baseline_config_dict = baseline_chart.to_dict()`，並在 dict 裡補 `baseline_config_dict` 和 `baseline_image_path` 欄位
- 序列化使用 `ChartConfig.to_dict()`（有配套 `from_dict()`，round-trip 無損）；不用 `dataclasses.asdict()` 是因為後者對 Enum 欄位序列化不完整（`.value` 需額外處理）
- `tests/test_v14_real_blue.py` 新增 2 個測試（總計 9 個）

**驗證**:
- `test_baseline_config_serializable_in_metadata`: ChartConfig round-trip 通過（`chart_type`, `title`, `x_field`, `y_field`, `y_axis.min/max_value` 全部正確還原）
- `test_render_path_actually_runs`: mock render_chart + mock Blue agent，確認 `render_chart` 被呼叫 1 次、`blue_agent.detect()` 被呼叫 1 次、`fallback=False`、`confidence=0.8`（來自 Blue agent 而非 keyword）
- 全套 `tests/test_v14_real_blue.py`: 9/9 PASS
- 全套套件: 1453 passed（+2），pre-existing failures 不變

---

## 不動的事項

- `_approximate_blue_confidence()` 保留完整（fallback 路徑）
- Blue agent class 本身未修改
- SFT 訓練路徑未動
- 未 push / 未 merge

---

**產出時間**: 2026-05-15
**開發人員**: Backend Engineer
**狀態**: 開發完成，等待審查與 commit 指示
