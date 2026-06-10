import matplotlib.pyplot as plt
import numpy as np

# =========================
# SRSDD data
# =========================

eps = np.array([4, 8, 16, 26, 32, 51, 64])
eps_labels = ["4", "8", "16", "26", "32", "51", "64"]

methods = ["OnlyEff", "OnlyYOLOv9", "Half", "MoreYOLOv9", "MoreEff"]

ssim_data = {
    "OnlyEff":     [0.8308, 0.7958, 0.7027, 0.5914, 0.5313, 0.3908, 0.3218],
    "OnlyYOLOv9":  [0.8287, 0.7991, 0.7233, 0.6266, 0.5728, 0.4400, 0.3724],
    "Half":        [0.8194, 0.7695, 0.6537, 0.5259, 0.4612, 0.3173, 0.2503],
    "MoreYOLOv9":  [0.8019, 0.7326, 0.5915, 0.4515, 0.3848, 0.2445, 0.1829],
    "MoreEff":     [0.8304, 0.7944, 0.7007, 0.5893, 0.5293, 0.3879, 0.3184],
}

lpips_data = {
    "OnlyEff":     [0.2090, 0.2506, 0.2924, 0.3217, 0.3329, 0.3533, 0.3651],
    "OnlyYOLOv9":  [0.1833, 0.2121, 0.2445, 0.2692, 0.2806, 0.3033, 0.3155],
    "Half":        [0.1994, 0.2283, 0.2584, 0.2813, 0.2918, 0.3164, 0.3303],
    "MoreYOLOv9":  [0.1885, 0.2140, 0.2410, 0.2625, 0.2725, 0.2963, 0.3100],
    "MoreEff":     [0.2076, 0.2471, 0.2866, 0.3147, 0.3257, 0.3461, 0.3582],
}

# =========================
# Style settings
# =========================

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

colors = {
    "OnlyEff": "#1f77b4",
    "OnlyYOLOv9": "#9467bd",
    "Half": "#2ca02c",
    "MoreYOLOv9": "#ff7f0e",
    "MoreEff": "#d62728",
}

markers = {
    "OnlyEff": "o",
    "OnlyYOLOv9": "v",
    "Half": "^",
    "MoreYOLOv9": "D",
    "MoreEff": "s",
}

labels = {
    "OnlyEff": "OnlyEff (α=0)",
    "OnlyYOLOv9": "OnlyYOLOv9 (α=1)",
    "Half": "Half (α=0.5)",
    "MoreYOLOv9": "MoreYOLOv9 (α=0.7)",
    "MoreEff": "MoreEff (α=0.3)",
}

# =========================
# Plot
# =========================

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

# Background zone colors
covert_color = "#dcefd7"      # light green
transition_color = "#fff3c4"  # light yellow
exposure_color = "#f3dddd"    # light pink

for ax in axes:
    # SRSDD-specific zones
    ax.axvspan(4, 4.9, color=covert_color, alpha=0.65, label="Covert Zone (EPS = 4)")
    ax.axvspan(4.9, 12, color=transition_color, alpha=0.45, label="Transition Zone (EPS ≈ 8)")
    ax.axvspan(12, 64, color=exposure_color, alpha=0.45, label="Exposure Zone (EPS ≥ 16)")

# -------- (a) Masked-SSIM --------
ax = axes[0]

for m in methods:
    ax.plot(
        eps,
        ssim_data[m],
        color=colors[m],
        marker=markers[m],
        linewidth=2.2,
        markersize=7,
        label=labels[m]
    )

ax.axhline(
    y=0.75,
    color="gray",
    linestyle="-.",
    linewidth=1.4
)

ax.text(
    27,
    0.755,
    "Severe Structure Distortion (SSIM ≈ 0.75)",
    fontsize=10,
    color="black",
    va="bottom"
)

ax.set_title("(a) Masked-SSIM on Target Region", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Perturbation Degree (EPS / 255)", fontsize=13, fontweight="bold")
ax.set_ylabel("Masked-SSIM (ROI)", fontsize=13, fontweight="bold")
ax.set_xticks(eps)
ax.set_xticklabels(eps_labels)
ax.set_xlim(4, 64)
ax.set_ylim(0.15, 0.90)
ax.grid(True, linestyle="--", alpha=0.45)

# -------- (b) SAR-LPIPS --------
ax = axes[1]

for m in methods:
    ax.plot(
        eps,
        lpips_data[m],
        color=colors[m],
        marker=markers[m],
        linewidth=2.2,
        markersize=7,
        label=labels[m]
    )

ax.axhline(
    y=0.235,
    color="gray",
    linestyle="-.",
    linewidth=1.4
)

ax.text(
    25,
    0.238,
    "Visual Exposure Bound (LPIPS ≈ 0.235)",
    fontsize=10,
    color="black",
    va="bottom"
)

ax.set_title("(b) Global Perceptual Distance (SAR-LPIPS)", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Perturbation Degree (EPS / 255)", fontsize=13, fontweight="bold")
ax.set_ylabel("SAR-LPIPS Distance", fontsize=13, fontweight="bold")
ax.set_xticks(eps)
ax.set_xticklabels(eps_labels)
ax.set_xlim(4, 64)
ax.set_ylim(0.17, 0.38)
ax.grid(True, linestyle="--", alpha=0.45)

# =========================
# Unified legend on top
# =========================

handles, legend_labels = axes[0].get_legend_handles_labels()

# remove duplicate background labels
unique = {}
for h, l in zip(handles, legend_labels):
    if l not in unique:
        unique[l] = h

ordered_labels = [
    "OnlyEff (α=0)",
    "OnlyYOLOv9 (α=1)",
    "Half (α=0.5)",
    "MoreYOLOv9 (α=0.7)",
    "MoreEff (α=0.3)",
    "Covert Zone (EPS = 4)",
    "Transition Zone (EPS ≈ 8)",
    "Exposure Zone (EPS ≥ 16)",
]

ordered_handles = [unique[l] for l in ordered_labels if l in unique]

fig.legend(
    ordered_handles,
    ordered_labels,
    loc="upper center",
    ncol=4,
    frameon=True,
    fontsize=12,
    bbox_to_anchor=(0.5, 1.08),
    edgecolor="black"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig("Fig5_1_SRSDD_Stealthiness_StyleMatched.png", dpi=600, bbox_inches="tight")
plt.savefig("Fig5_1_SRSDD_Stealthiness_StyleMatched.svg", bbox_inches="tight")
plt.show()