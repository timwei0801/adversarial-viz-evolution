# -*- coding: utf-8 -*-
"""圖 5-12 對抗軍備競賽時間軸（口試修訂版）
修訂重點：明確標示每一回合 = 一次完整的生成器訓練迭代（非單一訓練步），
避免讀者誤解全程只有 5 次訓練更新。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 資料 ----------
xs = [1, 2, 3, 4, 5]
pmis = [0.41, 0.28, 0.29, 0.10, 0.04]
pt_colors = ["#c0392b", "#e6a23c", "#e6a23c", "#2f7d4f", "#2f7d4f"]
pt_labels = ["P(mis)=0.41", "P(mis)=0.28", "P(mis)=0.29", "P(mis)≈0.10", "P(mis)=0.04"]
# 標籤位置微調 (dx, dy)
pt_off = [(-0.02, 0.035), (-0.04, -0.052), (0.10, 0.032), (0.06, 0.034), (0.0, 0.034)]

red_boxes = [
    "X 軸反轉\n(4/20 → 10–12/20)",
    "數值欄當\n顏色編碼",
    "語意替換\n(n_samples)",
    "(收斂誠實\n激勵反轉解除)",
    "(n_samples 0 次\n盲區 17→8)",
]
blue_boxes = [
    "head ensemble\n(尚未接 linter)",
    "+ inverted_axis 規則\n+ var-check",
    "+ color-encoding 規則\n+ cherry-pick 規則",
    "+ reward 保守化 (agg min)\n+ 6 類 head 重訓",
    "+ size-encoding head\n+ 語意 L1/L2 規則",
]
round_labels = ["R1  初訓", "R2  iter-1", "R3  iter-2", "R4  iter-3", "R5  iter-4"]

# ---------- 版面 ----------
fig, ax = plt.subplots(figsize=(14.6, 7.9), dpi=220)
ax.set_xlim(-0.14, 6.12)
ax.set_ylim(-0.415, 0.95)
ax.axis("off")

PLOT_L, PLOT_R = 0.55, 5.95   # 兩個底色區的左右邊界
ZONE_SPLIT = 3.5
ELL_X = 5.68                  # 「⋯」延續欄位（表示對抗循環可持續迭代）

# 底色區（前段 agg=mean / 後段 agg=min）
ax.fill_betweenx([-0.345, 0.78], PLOT_L, ZONE_SPLIT, color="#f4f5f7", zorder=0)
ax.fill_betweenx([-0.345, 0.78], ZONE_SPLIT, PLOT_R, color="#ecf3ed", zorder=0)
ax.plot([ZONE_SPLIT, ZONE_SPLIT], [-0.345, 0.78], ls=(0, (5, 4)), lw=1.4,
        color="#9aa0a8", zorder=3)

# 閱讀指引橫幅（口試修訂新增）
banner = FancyBboxPatch((PLOT_L, 0.815), PLOT_R - PLOT_L, 0.115,
                        boxstyle="round,pad=0.008,rounding_size=0.02",
                        fc="#fff8e6", ec="#d8bd6f", lw=1.3, zorder=4)
ax.add_patch(banner)
ax.text((PLOT_L + PLOT_R) / 2, 0.895, "閱讀指引：每一回合 R = 生成器一次完整自進化訓練（多個 Epoch）→ 人工盲評 → Critic 補洞重訓後進入下一回合",
        ha="center", va="center", fontsize=11.6, color="#6b5216", zorder=5)
ax.text((PLOT_L + PLOT_R) / 2, 0.848, "（回合內 Critic 凍結；R1–R5 為五個宏觀對抗回合，並非僅五次訓練更新）",
        ha="center", va="center", fontsize=10.6, color="#8a713a", zorder=5)

# 區段說明
ax.text(2.0, 0.470, "Blue critic head-only（agg = mean）",
        ha="center", va="center", fontsize=10.5, color="#8a8f98", zorder=4)
ax.text(4.5, 0.470, "Blue 三武器升級\n（agg = min，量測尺規改變）",
        ha="center", va="center", fontsize=10.5, color="#7d8a80", zorder=4)

# ---------- P(mis) 座標帶 ----------
for yv in [0.0, 0.1, 0.2, 0.3, 0.4]:
    ax.plot([PLOT_L, PLOT_R], [yv, yv], lw=0.8, color="#e2e4e8", zorder=1)
    ax.text(PLOT_L - 0.06, yv, f"{yv:.1f}", ha="right", va="center",
            fontsize=9.5, color="#9aa0a8", zorder=4)
ax.text(0.045, 0.215, "保留集誤導機率 P(mis)", rotation=90,
        ha="center", va="center", fontsize=11, color="#6b7078", zorder=4)

# 折線（R3→R4 跨量測尺規改變，改用虛線）
line_c = "#2e6b4f"
ax.plot(xs[0:3], pmis[0:3], color=line_c, lw=2.6, zorder=5, solid_capstyle="round")
ax.plot(xs[2:4], pmis[2:4], color=line_c, lw=2.2, ls=(0, (4, 3)), zorder=5)
ax.plot(xs[3:5], pmis[3:5], color=line_c, lw=2.6, zorder=5, solid_capstyle="round")
for x, y, c, lab, (dx, dy) in zip(xs, pmis, pt_colors, pt_labels, pt_off):
    ax.scatter([x], [y], s=95, color=c, edgecolor="white", linewidth=1.6, zorder=6)
    ax.text(x + dx, y + dy, lab, ha="center", va="center",
            fontsize=10.5, color="#274a68", zorder=6, fontweight="bold")

# 下降註解框
note = FancyBboxPatch((1.38, 0.055), 1.22, 0.09,
                      boxstyle="round,pad=0.008,rounding_size=0.02",
                      fc="#eef7ef", ec="#2f7d4f", lw=1.3, zorder=6)
ax.add_patch(note)
ax.text(1.99, 0.100, "保留集 P(mis) 隨回合下降\n0.41 → 0.04",
        ha="center", va="center", fontsize=10.2, color="#20563a", zorder=7)

# ---------- 紅框（各回合生成器主攻手法） ----------
BW, BH = 0.84, 0.125
for x, txt in zip(xs, red_boxes):
    b = FancyBboxPatch((x - BW / 2, 0.640 - BH / 2), BW, BH,
                       boxstyle="round,pad=0.006,rounding_size=0.025",
                       fc="#fdecea", ec="#c0392b", lw=1.4, zorder=4)
    ax.add_patch(b)
    ax.text(x, 0.640, txt, ha="center", va="center", fontsize=10,
            color="#8c2b20", zorder=5)
ax.text(-0.02, 0.640, "紅方\n主攻", ha="center", va="center", fontsize=11.5,
        color="#c0392b", fontweight="bold", zorder=4)

# ---------- 藍框（各回合 Blue 補洞武器） ----------
for x, txt in zip(xs, blue_boxes):
    b = FancyBboxPatch((x - BW / 2, -0.125 - BH / 2), BW, BH,
                       boxstyle="round,pad=0.006,rounding_size=0.025",
                       fc="#eaf0f8", ec="#3b5b8c", lw=1.4, zorder=4)
    ax.add_patch(b)
    ax.text(x, -0.125, txt, ha="center", va="center", fontsize=9.6,
            color="#2c4468", zorder=5)
ax.text(-0.02, -0.125, "藍方\n補洞", ha="center", va="center", fontsize=11.5,
        color="#3b5b8c", fontweight="bold", zorder=4)

# ---------- 回合標籤 + 「一次完整訓練迭代」副標 ----------
for x, lab in zip(xs, round_labels):
    ax.text(x, -0.245, lab, ha="center", va="center", fontsize=12,
            color="#3a3f47", fontweight="bold", zorder=4)
    ax.text(x, -0.292, "＝ 一次完整訓練迭代", ha="center", va="center",
            fontsize=9.2, color="#8a8f98", zorder=4)
# 回合之間的推進箭頭（補洞後進入下一回合）
for x0 in [1.5, 2.5, 3.5, 4.5]:
    ax.annotate("", xy=(x0 + 0.135, -0.245), xytext=(x0 - 0.135, -0.245),
                arrowprops=dict(arrowstyle="-|>", color="#b3b8c0", lw=1.4), zorder=4)

# ---------- 「⋯」延續欄位：對抗循環不止於此五回合 ----------
GRAY = "#9aa0a8"
for yc in [0.640, -0.125]:  # 紅框列與藍框列各放一個淡化虛線框
    b = FancyBboxPatch((ELL_X - 0.21, yc - BH / 2), 0.42, BH,
                       boxstyle="round,pad=0.006,rounding_size=0.025",
                       fc="none", ec=GRAY, lw=1.2, ls=(0, (3, 3)), zorder=4)
    ax.add_patch(b)
    ax.text(ELL_X, yc, "…", ha="center", va="center", fontsize=15,
            color=GRAY, fontweight="bold", zorder=5)
# 折線淡化延伸
ax.plot([5, 5.42], [0.04, 0.033], color=line_c, lw=2.0, ls=(0, (3, 3)),
        alpha=0.45, zorder=5)
ax.text(5.56, 0.030, "…", ha="left", va="center", fontsize=14,
        color=line_c, alpha=0.6, zorder=5)
# 回合列的延續標籤與箭頭
ax.annotate("", xy=(ELL_X - 0.24, -0.245), xytext=(5.36, -0.245),
            arrowprops=dict(arrowstyle="-|>", color="#b3b8c0", lw=1.4), zorder=4)
ax.text(ELL_X, -0.245, "R6 …", ha="center", va="center", fontsize=12,
        color=GRAY, fontweight="bold", zorder=4)
ax.text(ELL_X, -0.292, "可持續迭代", ha="center", va="center",
        fontsize=9.2, color=GRAY, zorder=4)

# 底部軸說明
ax.text((PLOT_L + PLOT_R) / 2, -0.382,
        "對抗回合（橫軸為宏觀回合序；每一回合內含多個 Epoch 的完整訓練，非單一訓練步；「…」表示循環可持續迭代）",
        ha="center", va="center", fontsize=10.8, color="#6b7078", zorder=4)

fig.tight_layout(pad=0.4)
out = "/Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/thesis-latex/figures/fig5-arms-race.png"
fig.savefig(out, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("saved", out)
