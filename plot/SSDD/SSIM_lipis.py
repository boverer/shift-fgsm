import matplotlib.pyplot as plt
import numpy as np
import matplotlib
import matplotlib.patches as mpatches

# 设置全局字体以符合学术规范 (Times New Roman / Arial)
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']

# ================== 1. 数据准备 ==================
# X轴刻度 (去除了 0 起点)
eps_list = [4, 8, 16, 26, 32, 51, 64]
x = np.arange(len(eps_list))
split_idx = 3  # EPS=26 对应的索引位置 (0:4, 1:8, 2:16, 3:26)

# 局部物理结构相似度 (SSIM_ROI) 数据
ssim_data = {
    'OnlyEff':    [0.9569, 0.9508, 0.9281, 0.8862, 0.8549, 0.7607, 0.6986],
    'OnlyYOLOv9': [0.9573, 0.9492, 0.9230, 0.8763, 0.8452, 0.7516, 0.6931],
    'Half':       [0.9554, 0.9439, 0.9036, 0.8388, 0.7965, 0.6786, 0.6053],
    'MoreYOLOv9': [0.9520, 0.9297, 0.8626, 0.7705, 0.7173, 0.5774, 0.4959],
    'MoreEff':    [0.9570, 0.9507, 0.9280, 0.8858, 0.8544, 0.7591, 0.6957]
}

# 全局感知隐蔽性 (SAR-LPIPS) 数据
lpips_data = {
    'OnlyEff':    [0.1291, 0.1715, 0.2228, 0.2642, 0.2824, 0.3166, 0.3318],
    'OnlyYOLOv9': [0.0994, 0.1446, 0.1948, 0.2290, 0.2425, 0.2716, 0.2859],
    'Half':       [0.1204, 0.1680, 0.2212, 0.2571, 0.2723, 0.3026, 0.3167],
    'MoreYOLOv9': [0.0993, 0.1546, 0.2057, 0.2405, 0.2548, 0.2841, 0.2980],
    'MoreEff':    [0.1275, 0.1698, 0.2203, 0.2607, 0.2783, 0.3120, 0.3271]
}

# 样式映射字典
styles = {
    'OnlyEff':    {'color': '#1f77b4', 'ls': '--', 'marker': 'o', 'label': 'OnlyEff (α=0)'},
    'OnlyYOLOv9': {'color': '#9467bd', 'ls': '--', 'marker': 'v', 'label': 'OnlyYOLOv9 (α=1)'},
    'Half':       {'color': '#2ca02c', 'ls': '-',  'marker': '^', 'label': 'Half (α=0.5)'},
    'MoreYOLOv9': {'color': '#ff7f0e', 'ls': '-',  'marker': 'D', 'label': 'MoreYOLOv9 (α=0.7)'},
    'MoreEff':    {'color': '#d62728', 'ls': '-',  'marker': 's', 'label': 'MoreEff (α=0.3)'}
}

# ================== 2. 创建双联画板 ==================
# 创建 1行2列 的宽图幅，适合论文跨栏展示
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

zone1_text = 'Covert Zone (EPS $\leq$ 26)'
zone2_text = 'Exposure Zone (EPS > 26)'

# ================== 3. 绘制子图 (a): SSIM ==================
ax1.axvspan(0, split_idx, facecolor='#d9f0d3', alpha=0.5)
ax1.axvspan(split_idx, len(eps_list)-1, facecolor='#f4e3e4', alpha=0.5)

for key, style in styles.items():
    ax1.plot(x, ssim_data[key], color=style['color'], linestyle=style['ls'],
             marker=style['marker'], linewidth=2.5, markersize=8)

ax1.axhline(y=0.75, color='gray', linestyle='-.', linewidth=1.5)
ax1.text(split_idx + 0.1, 0.71, 'Severe Structure Distortion (SSIM ≈ 0.75)', color='#4d4d4d', fontsize=11, fontweight='bold')

ax1.set_title('(a) Masked-SSIM on Target Region', fontsize=16, fontweight='bold', pad=15)
ax1.set_ylabel('Masked-SSIM (ROI)', fontsize=14, fontweight='bold')
ax1.set_ylim(0.4, 1.0)
ax1.yaxis.grid(True, linestyle='--', alpha=0.7)

# ================== 4. 绘制子图 (b): SAR-LPIPS ==================
ax2.axvspan(0, split_idx, facecolor='#d9f0d3', alpha=0.5)
ax2.axvspan(split_idx, len(eps_list)-1, facecolor='#f4e3e4', alpha=0.5)

for key, style in styles.items():
    # 注意这里添加了 label 用于提取全局图例
    ax2.plot(x, lpips_data[key], color=style['color'], linestyle=style['ls'],
             marker=style['marker'], linewidth=2.5, markersize=8, label=style['label'])

ax2.axhline(y=0.235, color='gray', linestyle='-.', linewidth=1.5)
ax2.text(split_idx + 0.1, 0.222, 'Visual Exposure Bound (LPIPS ≈ 0.235)', color='#4d4d4d', fontsize=11, fontweight='bold')

ax2.set_title('(b) Global Perceptual Distance (SAR-LPIPS)', fontsize=16, fontweight='bold', pad=15)
ax2.set_ylabel('SAR-LPIPS Distance', fontsize=14, fontweight='bold')
ax2.set_ylim(0.05, 0.4)
ax2.yaxis.grid(True, linestyle='--', alpha=0.7)

# ================== 5. X 轴通用设置 ==================
for ax in [ax1, ax2]:
    ax.set_xticks(x)
    ax.set_xticklabels(eps_list, fontsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_xlim(0, len(eps_list)-1)
    ax.set_xlabel('Perturbation Degree (EPS / 255)', fontsize=14, fontweight='bold')

# ================== 6. 提取并添加全局唯一图例 ==================
# 提取线型图例
handles, labels = ax2.get_legend_handles_labels()

# 手动添加色块图例
zone1_patch = mpatches.Patch(color='#d9f0d3', alpha=0.8, label=zone1_text)
zone2_patch = mpatches.Patch(color='#f4e3e4', alpha=0.8, label=zone2_text)
handles.extend([zone1_patch, zone2_patch])
labels.extend([zone1_text, zone2_text])

# 将图例放置在整个 Figure 的最上方居中，使用多列排版 (ncol=4) 保证紧凑
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.12),
           ncol=4, fontsize=13, frameon=True, edgecolor='black', fancybox=True)

# 调整子图间距以适应顶部图例
plt.tight_layout()
plt.subplots_adjust(top=0.90) # 顶部留白给图例

# 保存高分辨率图片
save_name = 'joint_evaluation_metrics.png'
plt.savefig(save_name, dpi=300, bbox_inches='tight')
print(f"✅ 双联图表已生成并保存至: {save_name}")
plt.show()