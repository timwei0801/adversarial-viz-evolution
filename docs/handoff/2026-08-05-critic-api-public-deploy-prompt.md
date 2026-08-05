# Server 執行 prompt — Critic API 常駐公開部署（HTTPS）

> 用途：把 `scripts/critic_api.py` 在 GPU server 上以 real mode 常駐，並掛上 HTTPS 反向代理，
> 讓 GitHub Pages 前端 https://timwei0801.github.io/adversarial-viz-evolution/ 直連真 Critic。
> 完成後回報最終 HTTPS URL（見文末回報格式）。

---

## 給 server 端 Claude 的完整指令

你在 adversarial-viz-evolution 專案的 GPU server 上工作。目標：將 Critic 影像評分 API
以 real mode（載入 Qwen2.5-VL 凍結編碼器 + 28-way 分類頭）常駐公開，並提供 HTTPS 入口。

**背景（一定要先知道的事）：**
- 前端在 GitHub Pages（HTTPS），瀏覽器會擋 mixed content——後端**必須有 HTTPS**，裸 HTTP 沒用。
- `scripts/critic_api.py` 最新版已內建：CORS `*`、12MB 上傳上限、單 IP 限流
  （30 req/min，支援 `X-Forwarded-For`）。**先 `git pull` 拿最新版再開始。**
- API 程序本身只 bind `127.0.0.1`——**不要改成 0.0.0.0**，唯一對外入口是反向代理（Caddy）。

### GATE 0 — 更新程式碼與盤點環境

```bash
cd <專案目錄> && git checkout main && git pull
# 確認限流版：應該要 grep 得到 RATE_LIMIT_MAX
grep -n "RATE_LIMIT_MAX" scripts/critic_api.py

# 找 head checkpoint（優先用 exp25grpo_step2_pilot 的最新 epoch）
ls -la outputs/exp25grpo_step2_pilot/head_checkpoints/ 2>/dev/null
# 若不存在，找其他 head checkpoint 並回報你用了哪個：
find outputs -name "head_ep*.pt" 2>/dev/null | head

# 盤點：公網環境
curl -s ifconfig.me; echo            # 公網 IP
hostname -f                          # 有沒有可用網域
sudo -n true 2>/dev/null && echo "有 sudo" || echo "無 sudo"
```

**過此 GATE 條件**：拿到限流版程式碼 + 找到 head checkpoint + 確認 sudo 與網域狀況。

### GATE 1 — fake mode 煙霧測試（不動 GPU）

```bash
<python路徑> scripts/critic_api.py --fake --port 8077 &
curl -s http://127.0.0.1:8077/health          # 應回 {"status":"ok","mode":"fake",...}
# 隨便做張 PNG 測 predict-image 應回 JSON、連打 31 次第 31 次應回 429
kill %1
```

### GATE 2 — real mode 常駐（systemd；無 sudo 則 tmux fallback）

**A. 有 sudo → systemd**（開機自啟、崩潰自動重啟）：

```ini
# /etc/systemd/system/critic-api.service
[Unit]
Description=ADVIZ Critic image-scoring API
After=network.target

[Service]
User=<你的使用者>
WorkingDirectory=<專案目錄>
Environment=CUDA_VISIBLE_DEVICES=0
ExecStart=<python路徑> scripts/critic_api.py \
    --head <GATE0找到的checkpoint路徑> \
    --host 127.0.0.1 --port 8077
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now critic-api
sleep 60 && curl -s http://127.0.0.1:8077/health   # mode 應為 "real"
```

**B. 無 sudo → tmux**：`tmux new -s critic-api`，同樣指令前景跑，detach。
（缺點：重開機不會自啟，回報時註明。）

**過此 GATE 條件**：`/health` 回 `"mode":"real"`。模型載入需要一兩分鐘，等它。

### GATE 3 — HTTPS 入口（依 GATE 0 盤點結果三選一）

**A. 有網域（首選）** — Caddy 自動 Let's Encrypt：

```bash
# 安裝 Caddy（apt 或官方腳本），然後 /etc/caddy/Caddyfile：
critic.<你的網域> {
    reverse_proxy 127.0.0.1:8077
}
sudo systemctl reload caddy
# 確認防火牆 / 雲端安全群組開 80 + 443
```

**B. 只有公網 IP、沒網域** — 免費 DuckDNS 子網域 + Caddy：
1. https://www.duckdns.org 登入，建 `<名字>.duckdns.org` 指向公網 IP
2. Caddyfile 用 `<名字>.duckdns.org { reverse_proxy 127.0.0.1:8077 }`，其餘同 A

**C. 無法開 80/443（校網封鎖等）** — Cloudflare quick tunnel（網址不固定，僅急用）：
```bash
cloudflared tunnel --url http://127.0.0.1:8077
# 記下印出的 https://xxx.trycloudflare.com；正式方案請回報無法開 port，另議 named tunnel
```

### GATE 4 — 端到端驗證（全部要過）

```bash
URL=https://<最終網址>
curl -s $URL/health                                        # {"status":"ok","mode":"real",...}
curl -s -X POST -F "file=@<任一測試PNG>" $URL/predict-image  # 回 p_mis JSON
curl -s -I -X OPTIONS $URL/predict-image | grep -i access-control   # CORS 標頭存在
# 瀏覽器最終驗證：開
#   https://timwei0801.github.io/adversarial-viz-evolution/?api=https://<最終網址>
# 到「你來當 Red」出招，右上角不應顯示「規則估計」而是真分數
```

### 回報格式（貼回給本機 Claude）

```
最終 HTTPS URL: https://...
方案: A-自有網域 / B-DuckDNS / C-quick-tunnel
head checkpoint: outputs/.../head_epX.pt
/health 輸出: {...}
常駐方式: systemd / tmux
備註: （防火牆、無 sudo 等特殊狀況）
```

拿到 URL 後，本機 Claude 會把它內建為 showcase 前端的預設 API 位址並重新部署 Pages，
讓所有訪客免 `?api=` 參數直連真 Critic。
