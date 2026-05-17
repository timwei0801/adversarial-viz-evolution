# Server kill prompt — exp6sysopt seed 42 v2

**情境**：v2 訓練跑了 1 小時就確認 pipeline gap 沒有真的修好——根因往上一層在 LLM
JSON parse 失敗（`reason` 欄位混用未 escape 的引號）。Mac 端要寫第二輪修復，
所以先 kill v2 釋放 GPU，等下一個指令。

## 貼給 server 的 prompt

```
我跟 Mac 端的 Claude 對齊診斷：v2 的 Applied=0 不是 pipeline 沒修好，而是
LLM 的 JSON 經常 parse 失敗（你發現的那個 unescaped "false" bug）+ SFT 沒教
LLM 用 data.* 兩個上游問題。

繼續跑 30 小時也只會拿到 Applied≈0 的結果，浪費。

## 立刻做的事

### Step 1: kill 訓練
```bash
ps aux | grep "exp5_vl7b_adversarial.py" | grep -v grep
# 找到 PID 2335855 (或實際的 PID)
kill -TERM 2335855
sleep 10
ps aux | grep "exp5_vl7b" | grep -v grep
# 應該空了；如果還在跑，kill -9
```

### Step 2: kill vLLM 釋放 GPU
```bash
ps aux | grep "vllm.entrypoints" | grep -v grep
# 找到 vLLM PID（會列在 lsof -ti :8001）
lsof -ti :8001 | xargs -r kill -TERM
sleep 5
nvidia-smi  # 確認 GPU 1 釋放
```

### Step 3: 保留 v2 的 stdout log
之前的 log 路徑是 logs/exp6sysopt/seed42_v2_*.log。**不要刪**——Mac 端會用
這個 log 做更深入的 LLM JSON 失效模式分析。

```bash
ls -la logs/exp6sysopt/seed42_v2_*.log
# 確認檔案還在，記下檔名告訴 Mac 端
```

### Step 4: 順便確認 v2 outputs 也保留
```bash
ls -la outputs/exp6sysopt_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed42/
# 應該只看到 coldstart_v1（v2 還沒到 Red finetune epoch 14 就 kill 了）
```

### Step 5: 等下一輪指令
不要重啟訓練。Mac 端要寫 3 個 fix（JSON parser robustness、SFT augmentation、
freeform_json_parse_failures observability metric），預計 1-2 天完成，
完成後會再貼新的 rerun prompt。

## 完成後請回報
1. 訓練是否成功 kill（PID 2335855 已不存在）
2. vLLM 是否釋放 GPU 1（nvidia-smi 顯示 GPU 1 free）
3. v2 的 stdout log 完整檔名（給 Mac 端 rsync 拉回去分析）
4. 你目前看到的 LLM JSON 失敗 sample 是否還有其他 pattern（除了 unescaped 引號），
   可以幫忙做這個 grep:
```bash
LOG=logs/exp6sysopt/seed42_v2_*.log
grep "FreeForm LLM call failed" $LOG | head -10
grep "Failed to parse JSON response" $LOG | head -5
echo "Total parse failures: $(grep -c 'Failed to parse JSON response' $LOG)"
echo "Total LLM call failures: $(grep -c 'FreeForm LLM call failed' $LOG)"
```
回報這 4 行 grep 的結果（不要全部 paste，挑 3-5 個有代表性的失敗 sample 就好）。

## 你不要做的事
- 不要 commit / push
- 不要修任何 code
- 不要重啟訓練
- v2 log 不要刪
```
```

---

## 給原始使用者

**順序很重要**：

1. **立刻**把上面 ``` ``` 框的訊息貼給 server claude。它會在幾分鐘內 kill 訓練、釋放 GPU、回報失敗 sample 給我。
2. **同時**我會在本地寫好 3 個 fix（JSON parser、SFT augmentation、observability）。
3. Server claude 回報 + 我 fix 完成後，你再貼新的 rerun prompt（我會寫）給 server。

不要等 server claude 回完才動 — 兩邊可以平行做。
