import matplotlib.pyplot as plt
import numpy as np

# 1. 全局学术图表字体设置
plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})

# 2. 数据准备
baseline_p, baseline_r = 0.9572, 0.9689
strategies = ["OnlyEff", "MoreEff", "Half", "MoreYOLOv9", "OnlyYOLOv9"]

precision = np.array([0.9361, 0.9325, 0.8597, 0.7793, 0.8683])
recall = np.array([0.9084, 0.9066, 0.8419, 0.7326, 0.7930])
f1 = np.array([0.9220, 0.9194, 0.8507, 0.7552, 0.8290])
failure_index = (baseline_p - precision + baseline_r - recall) / 2

fig, ax1 = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(strategies))
width = 0.22

# 3. 循环绘制柱状图以精简代码，并使用学术配色
metrics = [precision, recall, f1]
labels = ["Precision", "Recall", "F1-Score"]
offsets = [-width, 0, width]
colors = ['#4C72B0', '#DD8452', '#55A868'] # 经典学术论文配色

for metric, label, offset, color in zip(metrics, labels, offsets, colors):
    bars = ax1.bar(x + offset, metric, width, label=label, color=color,
                   alpha=0.85, edgecolor='black', linewidth=0.5)
    # 利用 bar_label 自动标注，替代繁杂的循环
    ax1.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)

# 4. 主坐标轴样式配置
ax1.set_xlabel("Attack Strategy")
ax1.set_ylabel("Metric Value")
ax1.set_xticks(x, strategies)
ax1.set_ylim(0.65, 1.05) # 顶部拉高，留出空白给图例
ax1.grid(axis="y", linestyle="--", alpha=0.4)

# 5. 折线图 (Failure Index) 配置
ax2 = ax1.twinx()
line_color = "#C44E52" # 柔和且醒目的哑光红

ax2.plot(x, failure_index, marker="D", linestyle="--", linewidth=2,
         markersize=6, color=line_color, label="Failure Index")

# 折线数值单独标注
for i, v in enumerate(failure_index):
    ax2.text(i, v + 0.005, f"{v:.4f}", ha="center", va="bottom",
             fontsize=9, color=line_color, fontweight='bold')

ax2.set_ylabel("Failure Index", color=line_color, fontweight='bold')
ax2.tick_params(axis="y", labelcolor=line_color)
ax2.spines["right"].set_color(line_color)
ax2.set_ylim(0, max(failure_index) * 1.35)

# 6. 合并图例
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left",
           framealpha=0.9, edgecolor='lightgray', fontsize=10)

plt.title("Performance Metrics & Failure Index at EPS=26/255", pad=15, fontweight='bold')

# 7. 添加底部计算公式图注
fig.text(0.5, -0.02,
         "Failure Index = [ (Baseline P - Attack P) + (Baseline R - Attack R) ] / 2",
         ha="center", fontsize=9, style='italic', color='dimgray')

plt.tight_layout()
plt.savefig("prf1_failure_index_eps26.png", dpi=300, bbox_inches="tight")
plt.show()