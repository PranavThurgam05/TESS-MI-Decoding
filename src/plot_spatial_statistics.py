from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# File paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "spatial_transfer"

stats = pd.read_csv(RESULTS / "confirm_statistics.csv")


# Select comparisons for the primary calibration budget
comparisons = {
    "TESS-guided CSP-LDA vs Rest-guided CSP-LDA":
        "Rest-guided CSP",

    "TESS-guided CSP-LDA vs Target CSP-LDA":
        "Conventional CSP",

    "TESS-guided CSP-LDA vs Regularized target CSP-LDA":
        "Regularized CSP",

    "TESS-guided CSP-LDA vs Shuffled TESS CSP-LDA":
        "Shuffled TESS CSP",

    "TESS-guided CSP-LDA vs TESS-baseline CSP-LDA":
        "TESS-baseline CSP",
}


df = (
    stats.loc[
        (stats["k"] == 5)
        & stats["comparison"].isin(comparisons)
    ]
    .set_index("comparison")
    .loc[list(comparisons)]
    .reset_index()
)

df["label"] = df["comparison"].map(comparisons)

y = np.arange(len(df))


# Plot
fig, ax = plt.subplots(figsize=(10, 5))

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1.2
)

for i, row in df.iterrows():

    mean = row["difference_pp"]

    lower = mean - row["ci_low_pp"]
    upper = row["ci_high_pp"] - mean

    color = (
        "#15803d"
        if row["comparison"]
        == "TESS-guided CSP-LDA vs Rest-guided CSP-LDA"
        else "#475569"
    )

    ax.errorbar(
        mean,
        i,
        xerr=[[lower], [upper]],
        fmt="o",
        color=color,
        markersize=8,
        capsize=5,
        linewidth=2
    )


ax.set_yticks(y)
ax.set_yticklabels(df["label"], fontsize=11)
ax.invert_yaxis()

ax.set_xlabel(
    "TESS-guided accuracy improvement "
    "(percentage points)",
    fontsize=12
)

ax.set_title(
    "Paired classifier comparisons\n"
    "5 calibration trials per class",
    fontsize=15
)

ax.set_xlim(-2.5, 7.0)

ax.grid(
    axis="x",
    linestyle=":",
    alpha=0.4
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# Add statistical information beside the figure
for i, row in df.iterrows():

    p = row["p_signflip"]

    if pd.isna(row["p_holm_secondary"]):
        label = f"Primary: p = {p:.3f}"
    else:
        adjusted = row["p_holm_secondary"]
        label = (
            f"p = {p:.3f}; "
            f"Holm p = {adjusted:.3f}"
        )

    ax.text(
        1.02,
        i,
        label,
        transform=ax.get_yaxis_transform(),
        va="center",
        fontsize=9
    )


fig.text(
    0.5,
    0.02,
    "Points represent paired participant mean differences; "
    "intervals are unadjusted.",
    ha="center",
    fontsize=9
)

fig.subplots_adjust(
    left=0.24,
    right=0.69,
    top=0.82,
    bottom=0.17
)

output = RESULTS / "spatial_statistical_comparisons.png"

fig.savefig(
    output,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved {output}")