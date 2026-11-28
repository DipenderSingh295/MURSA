
# ============================================================
# MURSA RQ3 single-panel publication figures
# Self-contained Google Colab code
#
# Each exported file contains ONE plot only.
# ROC-AUC and MCC are shown together with a legend.
#
# Figures:
#   Fig 1: Neighborhood size k
#   Fig 2: Refinement strength beta
#   Fig 3: View availability
#   Fig 4: Orientation misspecification
#
# IMPORTANT
# The reference/default MURSA values are the FINAL RQ1 values:
# ROC-AUC = 0.7711111111
# MCC     = 0.3229629630
# ============================================================

import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

# ------------------------------------------------------------
# Output folder
# ------------------------------------------------------------
OUT = "RQ3_SinglePanel_Figures"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------
# Final RQ1 MURSA reference
# ------------------------------------------------------------
RQ1_AUC = 0.7711111111111111
RQ1_MCC = 0.32296296296296295

# ------------------------------------------------------------
# Embedded finalized RQ3 results
# ------------------------------------------------------------

# 1) Neighborhood size k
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

# 2) Refinement strength beta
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

# 3) View availability
# Use the mean over all reduced-view configurations within each retained-view level.
# For retained_views = 3, only JIRA contributes.
view_levels = np.array([1, 2, 3])
view_auc = np.array([
    np.mean([0.6859525947477297, 0.8048493024227947, 0.6710147117779253, 0.6459192636254030]),
    np.mean([0.7420000000000000, 0.8240288430903160, 0.7320000000000000, 0.7066666666666667]),
    0.8522222222222222
])
view_mcc = np.array([
    np.mean([0.2304531067606610, 0.2975679740366020, 0.2142849364069496, 0.2166756135515860]),
    np.mean([0.3020000000000000, 0.3457927165488205, 0.2920000000000000, 0.2966666666666667]),
    0.3777777777777778
])

# 4) Orientation misspecification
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
# Validation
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
# Publication style
# ------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 12,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.9,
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

def annotate_points(ax, x, y, fmt="{:.3f}", dy=5):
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

def single_panel_plot(x, auc, mcc, xlabels=None, xlabel="", title="", stem="", ylim=None, xticks=None):
    fig, ax = plt.subplots(figsize=(7.16, 3.4))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.88)

    ax.plot(x, auc, marker="o", label="ROC-AUC")
    ax.plot(x, mcc, marker="s", label="MCC")

    if xlabels is not None:
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
    elif xticks is not None:
        ax.set_xticks(xticks)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Performance")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    if ylim is not None:
        ax.set_ylim(*ylim)

    annotate_points(ax, x, auc, fmt="{:.3f}", dy=6)
    annotate_points(ax, x, mcc, fmt="{:.3f}", dy=-12)

    clean_axis(ax)
    ax.legend(frameon=False, loc="best")

    save_all(fig, stem)
    plt.show()

# ------------------------------------------------------------
# Fig 1: Neighborhood size k
# ------------------------------------------------------------
xk = np.arange(len(k_labels))
single_panel_plot(
    x=xk,
    auc=k_auc,
    mcc=k_mcc,
    xlabels=k_labels,
    xlabel="Neighborhood size $k$",
    title="MURSA robustness to neighborhood size",
    stem="RQ3_Fig1_Neighborhood_Size_k",
    ylim=(0.28, 0.80)
)

# ------------------------------------------------------------
# Fig 2: Refinement strength beta
# ------------------------------------------------------------
single_panel_plot(
    x=beta_values,
    auc=beta_auc,
    mcc=beta_mcc,
    xlabel=r"Refinement strength $\beta$",
    title="MURSA robustness to refinement strength",
    stem="RQ3_Fig2_Refinement_Strength_beta",
    ylim=(0.28, 0.80),
    xticks=beta_values
)

# ------------------------------------------------------------
# Fig 3: View availability
# ------------------------------------------------------------
single_panel_plot(
    x=view_levels,
    auc=view_auc,
    mcc=view_mcc,
    xlabel="Number of retained views",
    title="MURSA robustness to reduced view availability",
    stem="RQ3_Fig3_View_Availability",
    ylim=(0.18, 0.90),
    xticks=view_levels
)

# ------------------------------------------------------------
# Fig 4: Orientation misspecification
# ------------------------------------------------------------
single_panel_plot(
    x=orientation_pct,
    auc=orientation_auc,
    mcc=orientation_mcc,
    xlabel="Reversed one-sided orientations (%)",
    title="MURSA robustness to orientation misspecification",
    stem="RQ3_Fig4_Orientation_Misspecification",
    ylim=(0.25, 0.80),
    xticks=orientation_pct
)

# ------------------------------------------------------------
# ZIP for easy download from Colab
# ------------------------------------------------------------
zip_path = shutil.make_archive("RQ3_SinglePanel_Figures", "zip", OUT)
print("\nZIP created:", zip_path)

# In Google Colab, uncomment these two lines if you want
# the ZIP to download automatically.
#
# from google.colab import files
# files.download(zip_path)
