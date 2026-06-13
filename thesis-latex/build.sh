#!/usr/bin/env bash
# ============================================================
#  build.sh — 論文編譯腳本（server 端）
#  用法：cd thesis-latex && ./build.sh
#
#  做的事：
#    1. 把 TinyTeX 的 bin 加進 PATH（若已在 PATH 則沿用系統的 xelatex）
#    2. 用 XeLaTeX 編譯兩遍（更新目錄/交叉引用）
#    3. -no-mktex=tfm：抑制「找不到字體就呼叫 metafont 現生 TFM」的噪音
#       （字體 fallback 由 tku-thesis.sty 的 \IfFontExistsTF 處理，見該檔註解）
#    4. 回報頁數與真實錯誤
#
#  字體：tku-thesis.sty 以 \IfFontExistsTF 做條件式 fallback——
#    有 STKaiti/Times New Roman（口試 macOS 機）→ 照用，版面不變；
#    缺（此 Linux server）→ 全字庫正楷體(TW-Kai) + Liberation Serif。
# ============================================================
set -euo pipefail

cd "$(dirname "$0")"

# --- locate xelatex ---
TINYTEX_BIN="$HOME/.TinyTeX/bin/x86_64-linux"
if [ -x "$TINYTEX_BIN/xelatex" ]; then
  export PATH="$TINYTEX_BIN:$PATH"
fi
if ! command -v xelatex >/dev/null 2>&1; then
  echo "ERROR: xelatex not found (expected TinyTeX at $TINYTEX_BIN)" >&2
  exit 1
fi

XEFLAGS=(-no-mktex=tfm -interaction=nonstopmode -halt-on-error)
LOG=/tmp/thesis_build.log

echo "[build] pass 1/2 ..."
xelatex "${XEFLAGS[@]}" main.tex > "$LOG" 2>&1 || { echo "ERROR: pass 1 failed; see $LOG"; tail -20 "$LOG"; exit 1; }
echo "[build] pass 2/2 ..."
xelatex "${XEFLAGS[@]}" main.tex > "$LOG" 2>&1 || { echo "ERROR: pass 2 failed; see $LOG"; tail -20 "$LOG"; exit 1; }

echo "[build] done."
grep -E "Output written" "$LOG" || true

# --- report any remaining real errors / undefined references ---
if grep -qE "^!|Emergency stop" "$LOG"; then
  echo "[build] WARNING: errors found in log:" >&2
  grep -nE "^!|Emergency stop" "$LOG" >&2
fi
if grep -qiE "Rerun to get|undefined references|Citation .* undefined" "$LOG"; then
  echo "[build] NOTE: cross-references may need another pass:" >&2
  grep -niE "Rerun to get|undefined references|Citation .* undefined" "$LOG" >&2
fi
