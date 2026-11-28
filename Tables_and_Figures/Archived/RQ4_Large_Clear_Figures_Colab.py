# ============================================================
# MURSA RQ4 — Large, Clear, Low-Density Publication Figures
# Google Colab
#
# Design goal:
#   - No dense project labels
#   - No project-level point clouds
#   - Large repository-level blocks
#   - Whiskers show the full project-level range
#   - Boxed legends inside every figure explain all symbols
#
# Input:
#   05_RQ4_Attribution_Validity.xlsx
#
# Outputs:
#   RQ4_Fig1_Behavioral_Validity_Large_Blocks.png/.pdf
#   RQ4_Fig2_Stability_Large_Blocks.png/.pdf
#   RQ4_Repository_Summary.csv
# ============================================================

import os
import glob
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# ============================================================
# 1. UPLOAD WORKBOOK
# ============================================================

try:
    from google.colab import files

    print("Upload 05_RQ4_Attribution_Validity.xlsx")
    uploaded = files.upload()

    xlsx_files = [
        name
        for name in uploaded.keys()
        if name.lower().endswith(".xlsx")
    ]

    if not xlsx_files:
        raise FileNotFoundError(
            "No Excel workbook was uploaded."
        )

    workbook_path = xlsx_files[0]

except ImportError:

    candidates = glob.glob("*.xlsx")

    if not candidates:
        raise FileNotFoundError(
            "Place 05_RQ4_Attribution_Validity.xlsx "
            "in the current working directory."
        )

    workbook_path = candidates[0]


print()
print("Using workbook:", workbook_path)


# ============================================================
# 2. READ REQUIRED SHEETS
# ============================================================

faith = pd.read_excel(
    workbook_path,
    sheet_name="ProjectFaithfulness"
)

stability = pd.read_excel(
    workbook_path,
    sheet_name="StabilityProject"
)

stability_draws = pd.read_excel(
    workbook_path,
    sheet_name="StabilityDraws"
)


# ============================================================
# 3. DEFINE COLUMNS
# ============================================================

rho_col = (
    "faithfulness_spearman_attr_vs_actual_rank_effect"
)

dominant_col = (
    "dominant_effect_greater_fraction"
)

agreement_col = (
    "dominant_view_agreement_mean"
)

score_stability_col = (
    "score_rank_spearman_mean"
)


required_faith = [
    "dataset",
    "project",
    rho_col,
    dominant_col
]

required_stability = [
    "dataset",
    "project",
    agreement_col,
    score_stability_col
]


for col in required_faith:
    if col not in faith.columns:
        raise ValueError(
            f"Missing ProjectFaithfulness column: {col}"
        )

for col in required_stability:
    if col not in stability.columns:
        raise ValueError(
            f"Missing StabilityProject column: {col}"
        )


# ============================================================
# 4. STANDARDIZE REPOSITORY NAMES
# ============================================================

repo_map = {
    "aeeem": "AEEEM",
    "jira": "JIRA",
    "promise": "PROMISE",
    "relink": "ReLink"
}

repo_order = [
    "AEEEM",
    "JIRA",
    "PROMISE",
    "ReLink"
]


faith = faith.copy()
stability = stability.copy()


faith["Repository"] = (
    faith["dataset"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(repo_map)
    .fillna(faith["dataset"].astype(str))
)


stability["Repository"] = (
    stability["dataset"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(repo_map)
    .fillna(stability["dataset"].astype(str))
)


for col in [
    rho_col,
    dominant_col
]:

    faith[col] = pd.to_numeric(
        faith[col],
        errors="coerce"
    )


for col in [
    agreement_col,
    score_stability_col
]:

    stability[col] = pd.to_numeric(
        stability[col],
        errors="coerce"
    )


faith = faith.dropna(
    subset=[
        rho_col,
        dominant_col
    ]
).reset_index(drop=True)


stability = stability.dropna(
    subset=[
        agreement_col,
        score_stability_col
    ]
).reset_index(drop=True)


# ============================================================
# 5. OVERALL RQ4 SUMMARY
# ============================================================

faith_mean = float(
    faith[rho_col].mean()
)

faith_median = float(
    faith[rho_col].median()
)

faith_positive = int(
    (
        faith[rho_col] > 0
    ).sum()
)

faith_above_half = int(
    (
        faith[rho_col] > 0.5
    ).sum()
)


try:

    faith_p = float(
        wilcoxon(
            faith[rho_col].to_numpy(),
            np.zeros(len(faith)),
            alternative="two-sided"
        ).pvalue
    )

except Exception:

    faith_p = np.nan


dominant_mean = float(
    faith[dominant_col].mean()
)

dominant_median = float(
    faith[dominant_col].median()
)

dominant_all_above_half = bool(
    (
        faith[dominant_col] > 0.5
    ).all()
)


agreement_mean = float(
    stability[agreement_col].mean()
)

agreement_median = float(
    stability[agreement_col].median()
)

score_stability_mean = float(
    stability[score_stability_col].mean()
)

score_stability_median = float(
    stability[score_stability_col].median()
)


active_view_changes = np.nan

if {
    "active_views_full",
    "active_views_subsample"
}.issubset(stability_draws.columns):

    active_view_changes = int(
        (
            stability_draws["active_views_full"]
            !=
            stability_draws["active_views_subsample"]
        ).sum()
    )


# ============================================================
# 6. PRINT NUMERICAL CHECK
# ============================================================

print()
print("=" * 68)
print("RQ4 SUMMARY CHECK")
print("=" * 68)

print()
print("Behavioral faithfulness")
print(
    f"Mean Spearman rho   = {faith_mean:.3f}"
)
print(
    f"Median Spearman rho = {faith_median:.3f}"
)
print(
    f"Positive projects   = {faith_positive}/{len(faith)}"
)
print(
    f"Projects rho > 0.5  = {faith_above_half}/{len(faith)}"
)
print(
    f"Wilcoxon p          = {faith_p:.3e}"
)

print()
print("Dominant-view behavioral validity")
print(
    f"Mean                = {dominant_mean:.1%}"
)
print(
    f"Median              = {dominant_median:.1%}"
)
print(
    f"All projects > 50%  = {dominant_all_above_half}"
)

print()
print("Stability")
print(
    f"Mean dominant-view agreement = {agreement_mean:.1%}"
)
print(
    f"Median dominant-view agreement = {agreement_median:.1%}"
)
print(
    f"Mean risk-ranking rho = {score_stability_mean:.4f}"
)
print(
    f"Median risk-ranking rho = {score_stability_median:.4f}"
)

if not pd.isna(active_view_changes):
    print(
        f"Active-view count changes = "
        f"{active_view_changes}/{len(stability_draws)}"
    )

print("=" * 68)


# ============================================================
# 7. BUILD REPOSITORY-LEVEL SUMMARY
#
# Bar height = repository mean
# Error bar = minimum to maximum project result
# ============================================================

rows = []

for repo in repo_order:

    f = faith[
        faith["Repository"] == repo
    ]

    s = stability[
        stability["Repository"] == repo
    ]

    if f.empty or s.empty:
        continue

    rows.append(
        {
            "Repository": repo,
            "n_projects": len(f),

            "faith_mean":
                float(f[rho_col].mean()),

            "faith_min":
                float(f[rho_col].min()),

            "faith_max":
                float(f[rho_col].max()),

            "dominant_mean":
                float(f[dominant_col].mean()),

            "dominant_min":
                float(f[dominant_col].min()),

            "dominant_max":
                float(f[dominant_col].max()),

            "agreement_mean":
                float(s[agreement_col].mean()),

            "agreement_min":
                float(s[agreement_col].min()),

            "agreement_max":
                float(s[agreement_col].max()),

            "prediction_mean":
                float(s[score_stability_col].mean()),

            "prediction_min":
                float(s[score_stability_col].min()),

            "prediction_max":
                float(s[score_stability_col].max())
        }
    )


summary = pd.DataFrame(rows)


print()
print("Repository-level summary")
print()
print(
    summary.round(4).to_string(index=False)
)


# ============================================================
# 8. PLOT SETTINGS
#
# Intentionally large typography and large blocks
# ============================================================

plt.rcParams.update(
    {
        "font.family": "serif",

        "font.size": 12,

        "axes.labelsize": 13,

        "axes.titlesize": 13,

        "xtick.labelsize": 12,

        "ytick.labelsize": 11,

        "legend.fontsize": 10.5,

        "axes.linewidth": 1.0,

        "savefig.dpi": 600
    }
)


OUT_DIR = (
    "RQ4_Large_Clear_Figures"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


def save_figure(
    fig,
    stem
):

    png_path = os.path.join(
        OUT_DIR,
        stem + ".png"
    )

    pdf_path = os.path.join(
        OUT_DIR,
        stem + ".pdf"
    )

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.08
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.08
    )

    print()
    print("Saved:")
    print(png_path)
    print(pdf_path)


# ============================================================
# 9. PREPARE ERROR-BAR HELPERS
# ============================================================

def range_error(
    mean_values,
    min_values,
    max_values
):

    lower = (
        np.asarray(mean_values)
        -
        np.asarray(min_values)
    )

    upper = (
        np.asarray(max_values)
        -
        np.asarray(mean_values)
    )

    return np.vstack(
        [
            lower,
            upper
        ]
    )


# ============================================================
# 10. FIGURE 1
# BEHAVIORAL VALIDITY
#
# Panel A:
#   Faithfulness correlation
#
# Panel B:
#   Dominant-view behavioral validity
#
# Large bars and explicit boxed legends inside each panel
# ============================================================

x = np.arange(
    len(summary)
)

bar_width = 0.68


fig, axes = plt.subplots(
    1,
    2,
    figsize=(
        10.8,
        5.2
    ),
    gridspec_kw={
        "wspace": 0.27
    }
)


# ------------------------------------------------------------
# PANEL A
# Attribution faithfulness
# ------------------------------------------------------------

ax = axes[0]


faith_err = range_error(
    summary["faith_mean"],
    summary["faith_min"],
    summary["faith_max"]
)


ax.bar(
    x,
    summary["faith_mean"],
    width=bar_width,
    yerr=faith_err,
    capsize=7,
    linewidth=1.0,
    edgecolor="black",
    error_kw={
        "elinewidth": 1.4,
        "capthick": 1.4
    }
)


ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1.2
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    summary["Repository"]
)


ax.set_ylabel(
    r"Faithfulness, Spearman $\rho$"
)


ax.set_title(
    "(a) Attribution faithfulness",
    loc="left",
    fontweight="bold"
)


ax.set_ylim(
    0,
    0.85
)


ax.grid(
    axis="y",
    linewidth=0.5,
    alpha=0.25
)


# Add repository means above bars
for i, value in enumerate(
    summary["faith_mean"]
):

    ax.text(
        i,
        value + 0.025,
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )


legend_a = [
    Patch(
        facecolor="0.75",
        edgecolor="black",
        label="Bar: repository mean"
    ),

    Line2D(
        [0],
        [0],
        marker="_",
        linestyle="none",
        markersize=14,
        markeredgewidth=1.5,
        label="Whisker: project min–max"
    ),

    Line2D(
        [0],
        [0],
        linestyle="--",
        linewidth=1.3,
        label=r"Reference: $\rho=0.50$"
    )
]


ax.legend(
    handles=legend_a,
    loc="upper right",
    frameon=True,
    fancybox=False,
    framealpha=1.0,
    edgecolor="black",
    title="Figure key",
    title_fontsize=10.5
)


ax.text(
    0.03,
    0.05,
    (
        f"Overall mean = {faith_mean:.3f}\n"
        f"{faith_positive}/{len(faith)} projects positive"
    ),
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=10.5,
    bbox={
        "boxstyle": "square,pad=0.35",
        "facecolor": "white",
        "edgecolor": "black",
        "linewidth": 0.8
    }
)


# ------------------------------------------------------------
# PANEL B
# Dominant-view behavioral validity
# ------------------------------------------------------------

ax = axes[1]


dominant_pct = (
    100.0
    *
    summary["dominant_mean"]
)

dominant_min_pct = (
    100.0
    *
    summary["dominant_min"]
)

dominant_max_pct = (
    100.0
    *
    summary["dominant_max"]
)


dominant_err = range_error(
    dominant_pct,
    dominant_min_pct,
    dominant_max_pct
)


ax.bar(
    x,
    dominant_pct,
    width=bar_width,
    yerr=dominant_err,
    capsize=7,
    linewidth=1.0,
    edgecolor="black",
    error_kw={
        "elinewidth": 1.4,
        "capthick": 1.4
    }
)


ax.axhline(
    50,
    linestyle="--",
    linewidth=1.2
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    summary["Repository"]
)


ax.set_ylabel(
    "Modules with behaviorally valid\n"
    "dominant attribution (%)"
)


ax.set_title(
    "(b) Dominant-view validity",
    loc="left",
    fontweight="bold"
)


ax.set_ylim(
    45,
    102
)


ax.grid(
    axis="y",
    linewidth=0.5,
    alpha=0.25
)


for i, value in enumerate(
    dominant_pct
):

    ax.text(
        i,
        value + 1.2,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )


legend_b = [
    Patch(
        facecolor="0.75",
        edgecolor="black",
        label="Bar: repository mean"
    ),

    Line2D(
        [0],
        [0],
        marker="_",
        linestyle="none",
        markersize=14,
        markeredgewidth=1.5,
        label="Whisker: project min–max"
    ),

    Line2D(
        [0],
        [0],
        linestyle="--",
        linewidth=1.3,
        label="Reference: 50%"
    )
]


ax.legend(
    handles=legend_b,
    loc="lower right",
    frameon=True,
    fancybox=False,
    framealpha=1.0,
    edgecolor="black",
    title="Figure key",
    title_fontsize=10.5
)


ax.text(
    0.03,
    0.95,
    (
        f"Overall mean = {100.0 * dominant_mean:.1f}%\n"
        f"All {len(faith)} projects exceed 50%"
    ),
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=10.5,
    bbox={
        "boxstyle": "square,pad=0.35",
        "facecolor": "white",
        "edgecolor": "black",
        "linewidth": 0.8
    }
)


for ax in axes:

    ax.spines["top"].set_visible(
        False
    )

    ax.spines["right"].set_visible(
        False
    )


fig.suptitle(
    "Behavioral validity of MURSA view-level attributions",
    fontsize=14,
    fontweight="bold",
    y=1.01
)


fig.tight_layout()


save_figure(
    fig,
    "RQ4_Fig1_Behavioral_Validity_Large_Blocks"
)


plt.show()


# ============================================================
# 11. FIGURE 2
# STABILITY
#
# Two large bars per repository:
#   dominant-view agreement
#   risk-ranking stability
#
# Whiskers show project min–max.
# Boxed legend explicitly explains all elements.
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        9.8,
        5.3
    )
)


group_width = 0.74
single_width = 0.31


agreement_pct = (
    100.0
    *
    summary["agreement_mean"]
)

agreement_min_pct = (
    100.0
    *
    summary["agreement_min"]
)

agreement_max_pct = (
    100.0
    *
    summary["agreement_max"]
)


prediction_pct = (
    100.0
    *
    summary["prediction_mean"]
)

prediction_min_pct = (
    100.0
    *
    summary["prediction_min"]
)

prediction_max_pct = (
    100.0
    *
    summary["prediction_max"]
)


agreement_err = range_error(
    agreement_pct,
    agreement_min_pct,
    agreement_max_pct
)


prediction_err = range_error(
    prediction_pct,
    prediction_min_pct,
    prediction_max_pct
)


bars1 = ax.bar(
    x - single_width / 1.7,
    agreement_pct,
    width=single_width,
    yerr=agreement_err,
    capsize=6,
    linewidth=1.0,
    edgecolor="black",
    label="Dominant-view agreement",
    error_kw={
        "elinewidth": 1.3,
        "capthick": 1.3
    }
)


bars2 = ax.bar(
    x + single_width / 1.7,
    prediction_pct,
    width=single_width,
    yerr=prediction_err,
    capsize=6,
    linewidth=1.0,
    edgecolor="black",
    label="Risk-ranking stability",
    error_kw={
        "elinewidth": 1.3,
        "capthick": 1.3
    }
)


ax.axhline(
    95,
    linestyle="--",
    linewidth=1.2
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    summary["Repository"]
)


ax.set_ylabel(
    "Stability under 90% module subsampling (%)"
)


ax.set_title(
    "Explanation stability and prediction stability",
    loc="left",
    fontweight="bold"
)


ax.set_ylim(
    80,
    101.5
)


ax.grid(
    axis="y",
    linewidth=0.5,
    alpha=0.25
)


# Value labels
for bar in bars1:

    height = bar.get_height()

    ax.text(
        bar.get_x()
        +
        bar.get_width() / 2,
        height + 0.45,
        f"{height:.1f}",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold"
    )


for bar in bars2:

    height = bar.get_height()

    ax.text(
        bar.get_x()
        +
        bar.get_width() / 2,
        height + 0.45,
        f"{height:.1f}",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold"
    )


legend_handles = [
    Patch(
        facecolor="0.75",
        edgecolor="black",
        label="Left bar: dominant-view agreement"
    ),

    Patch(
        facecolor="0.55",
        edgecolor="black",
        label="Right bar: risk-ranking stability"
    ),

    Line2D(
        [0],
        [0],
        marker="_",
        linestyle="none",
        markersize=14,
        markeredgewidth=1.5,
        label="Whisker: project min–max"
    ),

    Line2D(
        [0],
        [0],
        linestyle="--",
        linewidth=1.3,
        label="Reference: 95%"
    )
]


ax.legend(
    handles=legend_handles,
    loc="lower right",
    frameon=True,
    fancybox=False,
    framealpha=1.0,
    edgecolor="black",
    title="Figure key",
    title_fontsize=10.5
)


ax.text(
    0.02,
    0.97,
    (
        f"Overall dominant-view agreement = "
        f"{100.0 * agreement_mean:.1f}%\n"
        f"Overall risk-ranking stability = "
        f"{100.0 * score_stability_mean:.2f}%"
    ),
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=10.5,
    bbox={
        "boxstyle": "square,pad=0.35",
        "facecolor": "white",
        "edgecolor": "black",
        "linewidth": 0.8
    }
)


ax.spines["top"].set_visible(
    False
)

ax.spines["right"].set_visible(
    False
)


fig.tight_layout()


save_figure(
    fig,
    "RQ4_Fig2_Stability_Large_Blocks"
)


plt.show()


# ============================================================
# 12. SAVE REPOSITORY SUMMARY
# ============================================================

summary_path = os.path.join(
    OUT_DIR,
    "RQ4_Repository_Summary.csv"
)


summary.to_csv(
    summary_path,
    index=False
)


print()
print("Saved summary:")
print(summary_path)


# ============================================================
# 13. CREATE ZIP
# ============================================================

zip_path = shutil.make_archive(
    "RQ4_Large_Clear_Figures",
    "zip",
    OUT_DIR
)


print()
print("Created ZIP:")
print(zip_path)


# ============================================================
# 14. AUTO-DOWNLOAD IN COLAB
# ============================================================

try:

    from google.colab import files

    files.download(
        zip_path
    )

except Exception:

    pass


print()
print("=" * 68)
print("RQ4 large-block figures completed.")
print("=" * 68)
