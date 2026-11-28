
# ============================================================
# MURSA RQ3 publication figures
# Self-contained Google Colab code
#
# Figure 1: Parameter robustness
#   (a) Neighborhood size k
#   (b) Graph-refinement strength beta
#
# Figure 2: Robustness to imperfect / reduced evidence
#   (a) View availability, ROC-AUC
#   (b) View availability, MCC
#   (c) Orientation corruption, ROC-AUC
#   (d) Orientation corruption, MCC
#
# IMPORTANT
# The reference/default MURSA values are the FINAL RQ1 values:
# ROC-AUC = 0.7711111111
# MCC     = 0.3229629630
#
# The code plots ABSOLUTE performance values, not differences.
# ============================================================

import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

# ------------------------------------------------------------
# 1. Output folder
# ------------------------------------------------------------
OUT = "RQ3_Publication_Figures"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------
# 2. Final RQ1 MURSA reference
# ------------------------------------------------------------
RQ1_AUC = 0.7711111111111111
RQ1_MCC = 0.32296296296296295

# ------------------------------------------------------------
# 3. Embedded finalized RQ3 results
# ------------------------------------------------------------

# Parameter sensitivity
k_labels = [r"$0.5\log n$", r"$\log n$", r"$2\log n$"]
k_auc = np.array([
    0.7655648152701673,
    RQ1_AUC,
    0.7689729686745268
])
k_mcc = np.array([
    0.3150846587091502,
    RQ1_MCC,
    0.3161472060795878
])

beta_values = np.array([0.00, 0.25, 0.50, 0.75, 0.90])
beta_auc = np.array([
    0.7533271043059753,
    0.7652912079145412,
    RQ1_AUC,
    0.7729585959663520,
    0.7582210934438114
])
beta_mcc = np.array([
    0.3074271506737676,
    0.3118299088398997,
    RQ1_MCC,
    0.3264377135579392,
    0.3093286437480265
])

# View availability
# Values are family-level means from the finalized RQ3 analysis.
view_results = {
    "AEEEM": {
        "views": np.array([1, 2]),
        "auc": np.array([0.6859525947477297, 0.7420000000000000]),
        "mcc": np.array([0.2304531067606610, 0.3020000000000000]),
    },
    "JIRA": {
        "views": np.array([1, 2, 3]),
        "auc": np.array([
            0.8048493024227947,
            0.8240288430903160,
            0.8522222222222222
        ]),
        "mcc": np.array([
            0.2975679740366020,
            0.3457927165488205,
            0.3777777777777778
        ]),
    },
    "PROMISE": {
        "views": np.array([1, 2]),
        "auc": np.array([0.6710147117779253, 0.7320000000000000]),
        "mcc": np.array([0.2142849364069496, 0.2920000000000000]),
    },
    "ReLink": {
        "views": np.array([1, 2]),
        "auc": np.array([0.6459192636254030, 0.7066666666666667]),
        "mcc": np.array([0.2166756135515860, 0.2966666666666667]),
    },
}

# Orientation misspecification stress test
# 0% uses the FINAL RQ1 MURSA reference as requested.
orientation_pct = np.array([0, 10, 20])
orientation_auc = np.array([
    RQ1_AUC,
    0.7620204667937880,
    0.7403068234786657
])
orientation_mcc = np.array([
    RQ1_MCC,
    0.3094141970648016,
    0.2870064561788590
])

# ------------------------------------------------------------
# 4. Validation
# ------------------------------------------------------------
assert np.isclose(k_auc[1], RQ1_AUC)
assert np.isclose(k_mcc[1], RQ1_MCC)
assert np.isclose(beta_auc[2], RQ1_AUC)
assert np.isclose(beta_mcc[2], RQ1_MCC)
assert np.isclose(orientation_auc[0], RQ1_AUC)
assert np.isclose(orientation_mcc[0], RQ1_MCC)

print("Embedded RQ3 values validated.")
print(f"Final RQ1 reference: ROC-AUC={RQ1_AUC:.3f}, MCC={RQ1_MCC:.3f}")

# ------------------------------------------------------------
# 5. Publication style
# ------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 12,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "lines.markersize": 6.5,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.tick_params(direction="out", length=3.5, width=0.8)

def annotate_points(ax, x, y, fmt="{:.3f}", dy=6):
    for xi, yi in zip(x, y):
        ax.annotate(
            fmt.format(yi),
            (xi, yi),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5
        )

def save_all(fig, stem):
    png = os.path.join(OUT, stem + ".png")
    pdf = os.path.join(OUT, stem + ".pdf")
    svg = os.path.join(OUT, stem + ".svg")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.04, dpi=600)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.04)
    print("Saved:", png)
    print("Saved:", pdf)
    print("Saved:", svg)

# ============================================================
# FIGURE 1
# Parameter robustness
# Absolute performance values
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.6))
fig.subplots_adjust(
    left=0.10, right=0.985, bottom=0.11, top=0.94,
    wspace=0.28, hspace=0.48
)

xk = np.arange(len(k_labels))

# (a) k vs ROC-AUC
ax = axes[0, 0]
ax.plot(xk, k_auc, marker="o")
ax.scatter([1], [RQ1_AUC], s=78, facecolors="none", linewidths=1.6, zorder=5)
ax.set_xticks(xk)
ax.set_xticklabels(k_labels)
ax.set_ylabel("ROC-AUC")
ax.set_title("(a) Neighborhood size $k$")
ax.set_ylim(0.758, 0.778)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
annotate_points(ax, xk, k_auc)
clean_axis(ax)

# (b) k vs MCC
ax = axes[0, 1]
ax.plot(xk, k_mcc, marker="s")
ax.scatter([1], [RQ1_MCC], s=78, facecolors="none", linewidths=1.6, zorder=5)
ax.set_xticks(xk)
ax.set_xticklabels(k_labels)
ax.set_ylabel("MCC")
ax.set_title("(b) Neighborhood size $k$")
ax.set_ylim(0.308, 0.329)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
annotate_points(ax, xk, k_mcc)
clean_axis(ax)

# (c) beta vs ROC-AUC
ax = axes[1, 0]
ax.plot(beta_values, beta_auc, marker="o")
ax.scatter([0.50], [RQ1_AUC], s=78, facecolors="none", linewidths=1.6, zorder=5)
ax.set_xlabel(r"Refinement strength $\beta$")
ax.set_ylabel("ROC-AUC")
ax.set_title(r"(c) Refinement strength $\beta$")
ax.set_xticks(beta_values)
ax.set_ylim(0.747, 0.779)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
annotate_points(ax, beta_values, beta_auc)
clean_axis(ax)

# (d) beta vs MCC
ax = axes[1, 1]
ax.plot(beta_values, beta_mcc, marker="s")
ax.scatter([0.50], [RQ1_MCC], s=78, facecolors="none", linewidths=1.6, zorder=5)
ax.set_xlabel(r"Refinement strength $\beta$")
ax.set_ylabel("MCC")
ax.set_title(r"(d) Refinement strength $\beta$")
ax.set_xticks(beta_values)
ax.set_ylim(0.300, 0.333)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
annotate_points(ax, beta_values, beta_mcc)
clean_axis(ax)

fig.suptitle("MURSA parameter robustness", y=0.992, fontweight="bold")
fig.text(
    0.5, 0.015,
    "Open markers identify the fixed default configuration used in the main experiments.",
    ha="center", va="bottom", fontsize=9
)

save_all(fig, "RQ3_Fig1_Parameter_Robustness")
plt.show()

# ============================================================
# FIGURE 2
# Robustness to available and imperfect evidence
# Absolute performance values
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.9))
fig.subplots_adjust(
    left=0.10, right=0.985, bottom=0.11, top=0.94,
    wspace=0.28, hspace=0.50
)

# (a) View availability, ROC-AUC
ax = axes[0, 0]
for family, d in view_results.items():
    ax.plot(d["views"], d["auc"], marker="o", label=family)
ax.set_xlabel("Number of retained views")
ax.set_ylabel("ROC-AUC")
ax.set_title("(a) View availability")
ax.set_xticks([1, 2, 3])
ax.set_xlim(0.85, 3.15)
ax.set_ylim(0.62, 0.88)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
clean_axis(ax)
ax.legend(
    frameon=False,
    ncol=2,
    loc="lower right",
    columnspacing=0.9,
    handlelength=1.8
)

# (b) View availability, MCC
ax = axes[0, 1]
for family, d in view_results.items():
    ax.plot(d["views"], d["mcc"], marker="s", label=family)
ax.set_xlabel("Number of retained views")
ax.set_ylabel("MCC")
ax.set_title("(b) View availability")
ax.set_xticks([1, 2, 3])
ax.set_xlim(0.85, 3.15)
ax.set_ylim(0.18, 0.41)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
clean_axis(ax)
ax.legend(
    frameon=False,
    ncol=2,
    loc="lower right",
    columnspacing=0.9,
    handlelength=1.8
)

# (c) Orientation corruption, ROC-AUC
ax = axes[1, 0]
ax.plot(orientation_pct, orientation_auc, marker="o")
ax.scatter([0], [RQ1_AUC], s=78, facecolors="none", linewidths=1.6, zorder=5)
ax.set_xlabel("Reversed one-sided orientations (%)")
ax.set_ylabel("ROC-AUC")
ax.set_title("(c) Orientation misspecification")
ax.set_xticks(orientation_pct)
ax.set_ylim(0.73, 0.78)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
annotate_points(ax, orientation_pct, orientation_auc)
clean_axis(ax)

# (d) Orientation corruption, MCC
ax = axes[1, 1]
ax.plot(orientation_pct, orientation_mcc, marker="s")
ax.scatter([0], [RQ1_MCC], s=78, facecolors="none", linewidths=1.6, zorder=5)
ax.set_xlabel("Reversed one-sided orientations (%)")
ax.set_ylabel("MCC")
ax.set_title("(d) Orientation misspecification")
ax.set_xticks(orientation_pct)
ax.set_ylim(0.278, 0.332)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
annotate_points(ax, orientation_pct, orientation_mcc)
clean_axis(ax)

fig.suptitle("MURSA robustness to reduced and imperfect evidence", y=0.992, fontweight="bold")
fig.text(
    0.5, 0.015,
    "The 0% orientation point uses the finalized RQ1 MURSA performance.",
    ha="center", va="bottom", fontsize=9
)

save_all(fig, "RQ3_Fig2_Evidence_Robustness")
plt.show()

# ------------------------------------------------------------
# 6. Optional ZIP for easy download from Colab
# ------------------------------------------------------------
zip_path = shutil.make_archive("RQ3_Publication_Figures", "zip", OUT)
print("\nZIP created:", zip_path)

# In Google Colab, uncomment these two lines if you want
# the ZIP to download automatically.
#
# from google.colab import files
# files.download(zip_path)
