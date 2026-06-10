import matplotlib.pyplot as plt
import numpy as np

# 数据
strategies = ["OnlyEff", "MoreEff", "Half", "MoreYOLOv9", "OnlyYOLOv9"]

map_drop_16 = [0.0128, 0.0180, 0.0600, 0.1383, 0.0712]
map_drop_26 = [0.0163, 0.0218, 0.0885, 0.1912, 0.1059]

lpips_16 = [0.2228, 0.2203, 0.2212, 0.2057, 0.1948]
lpips_26 = [0.2642, 0.2607, 0.2571, 0.2405, 0.2290]

# 图 1：低扰动区间 mAP Drop 柱状图
x = np.arange(len(strategies))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(x - width/2, map_drop_16, width, label="EPS=16/255")
plt.bar(x + width/2, map_drop_26, width, label="EPS=26/255")

plt.xticks(x, strategies, rotation=20)
plt.ylabel("mAP Drop")
plt.xlabel("Attack Strategy")
plt.title("mAP Drop Comparison in Low-Perturbation Region")
plt.legend()
plt.grid(True, axis="y", linestyle="--", alpha=0.4)

for i, v in enumerate(map_drop_16):
    plt.text(i - width/2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
for i, v in enumerate(map_drop_26):
    plt.text(i + width/2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("low_eps_mapdrop_bar.png", dpi=300)
plt.show()


# 图 2：攻击效果-隐蔽性权衡散点图
plt.figure(figsize=(8, 6))

plt.scatter(lpips_16, map_drop_16, marker="o", label="EPS=16/255")
for i, name in enumerate(strategies):
    plt.text(lpips_16[i] + 0.002, map_drop_16[i], name, fontsize=8)

plt.scatter(lpips_26, map_drop_26, marker="s", label="EPS=26/255")
for i, name in enumerate(strategies):
    plt.text(lpips_26[i] + 0.002, map_drop_26[i], name, fontsize=8)

plt.axvline(0.235, linestyle="--", linewidth=1)
plt.text(0.237, max(map_drop_26) * 0.9, "LPIPS≈0.235", fontsize=9)

plt.xlabel("SAR-LPIPS")
plt.ylabel("mAP Drop")
plt.title("Attack Effectiveness vs. Visual Perceptibility")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("lpips_mapdrop_tradeoff.png", dpi=300)
plt.show()