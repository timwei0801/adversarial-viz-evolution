#!/bin/bash
# ADVIZ 展示網站 — Mac 端一鍵啟動(口試/demo 用)
#
# 雙擊這個檔(或在終端機執行)就會:
#   1. 問你 GPU server 的 IP(會記住，下次直接 Enter 沿用)
#   2. 確認那台 server 的後端有沒有開（連得到才繼續用 live；連不到也能開，網頁自動退回離線）
#   3. 在本機把展示網站跑起來
#   4. 用正確的 ?api=<server-ip>:8077 網址自動開瀏覽器 → 上傳就跑真模型
#
# 前提：你的 Mac 跟 GPU server 在同一個網路；server 端已啟動 critic_api.py
# （server 啟動方式見 docs/handoff 的口試 SOP，或貼 prompt 給 server 的 Claude Code）。

set -e
cd "$(dirname "$0")/../showcase"

PORT_LOCAL=4173        # 本機網頁 port
PORT_API=8077          # server 後端 port
CFG="$HOME/.adviz-demo-serverip"   # 記住上次輸入的 server IP

# ── 1. 取得 server IP ────────────────────────────────────────────────
LAST_IP=""
[ -f "$CFG" ] && LAST_IP=$(cat "$CFG")

echo "============================================="
echo "  ADVIZ 展示網站 — 一鍵啟動"
echo "============================================="
if [ -n "$LAST_IP" ]; then
  printf "GPU server IP（直接 Enter 沿用上次：%s）: " "$LAST_IP"
else
  printf "GPU server IP（例如 192.168.1.50；留空＝純離線展示）: "
fi
read -r INPUT_IP
SERVER_IP="${INPUT_IP:-$LAST_IP}"

API_URL=""
if [ -n "$SERVER_IP" ]; then
  echo "$SERVER_IP" > "$CFG"
  API_URL="http://${SERVER_IP}:${PORT_API}"
  # ── 2. 探測後端 ────────────────────────────────────────────────
  printf "→ 測試後端 %s/health … " "$API_URL"
  if curl -s -m 4 "${API_URL}/health" | grep -q '"status"'; then
    echo "✅ 連得到（live 模式）"
  else
    echo "⚠️  連不到（網頁會以離線模式開；請確認 server 後端已啟動、防火牆已開 ${PORT_API}）"
  fi
fi

# ── 3. 確保有 build 過 ──────────────────────────────────────────────
if [ ! -f dist/index.html ]; then
  echo "→ 第一次執行，先 build…（約 10-20 秒）"
  npm install >/dev/null 2>&1 || true
  npm run build
fi

# ── 4. 啟動本機網頁伺服器（背景）+ 開瀏覽器 ────────────────────────
# 殺掉舊的 preview（避免 port 被佔）
lsof -ti tcp:${PORT_LOCAL} 2>/dev/null | xargs kill -9 2>/dev/null || true
echo "→ 啟動本機網頁 http://localhost:${PORT_LOCAL} …"
npm run preview >/tmp/adviz-preview.log 2>&1 &
PREVIEW_PID=$!

# 等 server 起來
for i in $(seq 1 20); do
  curl -s -o /dev/null "http://localhost:${PORT_LOCAL}/" && break
  sleep 0.5
done

if [ -n "$API_URL" ]; then
  OPEN_URL="http://localhost:${PORT_LOCAL}/?api=${API_URL}#/critic-bench"
else
  OPEN_URL="http://localhost:${PORT_LOCAL}/#/overview"
fi
echo "→ 開瀏覽器：$OPEN_URL"
open "$OPEN_URL"

echo ""
echo "============================================="
echo "  ✅ 已開啟。要結束 demo：回到這個視窗按 Ctrl+C"
echo "     （或關掉視窗。網頁伺服器 PID=$PREVIEW_PID）"
echo "============================================="
# 前景等待，讓使用者用 Ctrl+C 結束時順便收掉 preview
trap 'kill $PREVIEW_PID 2>/dev/null; echo; echo "已結束。"; exit 0' INT TERM
wait $PREVIEW_PID
