import matplotlib.pyplot as plt
import numpy as np

# 1. 数组化计算，精简数据处理
baseline = np.array([0.9572, 0.9689, 0.9630]) # [P, R, F1]
metrics_data = np.array([
    [0.9361, 0.9084, 0.9220],  # OnlyEff
    [0.9325, 0.9066, 0.9194],  # MoreEff
    [0.8597, 0.8419, 0.8507],  # Half
    [0.7793, 0.7326, 0.7552],  # MoreYOLOv9
    [0.8683, 0.7930, 0.8290]   # OnlyYOLOv9
])
# 直接通过矩阵相减得到所有 Drop 指标
data = baseline - metrics_data

strategies = ["OnlyEff", "MoreEff", "Half", "MoreYOLOv9", "OnlyYOLOv9"]
metrics = ["Precision Drop", "Recall Drop", "F1 Drop"]

# 2. 优化学术图表样式
plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})

fig, ax = plt.subplots(figsize=(8, 5.5))
im = ax.imshow(data, aspect="auto", cmap="Reds") # Reds 区分度更高

# 3. 简化坐标轴设置
ax.set_xticks(range(len(metrics)), metrics)
ax.set_yticks(range(len(strategies)), strategies)

# 4. 标注数值，并根据热力图颜色深度动态切换文字颜色 (深红底配白字)
for i in range(len(strategies)):
    for j in range(len(metrics)):
        text_color = "white" if data[i, j] > 0.15 else "black"
        ax.text(j, i, f"{data[i, j]:.4f}", ha="center", va="center", color=text_color)

# 5. 色条与标题等细节
plt.colorbar(im, ax=ax, label="Metric Drop")
ax.set_title("P/R/F1 Drop Heatmap at EPS=26/255", pad=15, fontweight='bold')
ax.set_ylabel("Attack Strategy")



plt.tight_layout()
plt.savefig("prf1_drop_heatmap_eps26.png", dpi=300, bbox_inches="tight")
plt.show()