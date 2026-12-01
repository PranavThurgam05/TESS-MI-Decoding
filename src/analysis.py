from config import (
    RESULTS_DIR,
    FIGURES_DIR
)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from itertools import product


sns.set_theme(
    style="whitegrid"
)


# Load results

df = pd.read_csv(
    RESULTS_DIR / "metrics.csv"
)

priors = pd.read_csv(
    RESULTS_DIR / "priors.csv"
)


models = [
    "Standard LR",
    "CSP-LDA",
    "Rest-guided LR",
    "TESS-guided LR"
]

colors = {
    "Standard LR": "#64748b",
    "CSP-LDA": "#d97706",
    "Rest-guided LR": "#2563eb",
    "TESS-guided LR": "#16a34a"
}


# Average repeated experiments within each participant

participant_means = df.groupby(

    ["subject", "model", "k"],

    as_index=False

)[

    ["accuracy", "balanced_accuracy", "f1"]

].mean()


participant_means.to_csv(

    RESULTS_DIR / "participant_means.csv",

    index=False

)


# Group-level summary

summary = participant_means.groupby(

    ["model", "k"]

)["balanced_accuracy"].agg(

    ["mean", "std", "sem", "count"]

).reset_index()


summary.to_csv(

    RESULTS_DIR / "summary.csv",

    index=False

)


print("\nBalanced accuracy summary (%):")

for k in sorted(summary["k"].unique()):

    print(
        f"\nCalibration: {k} trials per class"
    )

    for model in models:

        row = summary[
            (summary["model"] == model) &
            (summary["k"] == k)
        ].iloc[0]

        print(

            model,

            f"{row['mean'] * 100:.2f}",

            "+/-",

            f"{row['std'] * 100:.2f}"

        )


# Generate results table

summary["formatted"] = summary.apply(

    lambda row:

        f"{row['mean'] * 100:.2f} "
        f"+/- {row['std'] * 100:.2f}",

    axis=1

)

results_table = summary.pivot(

    index="model",

    columns="k",

    values="formatted"

).reindex(models)


results_table.to_csv(

    RESULTS_DIR / "results_table.csv"

)


# ---------------------------------------------
# FIGURE 1: Calibration performance
# ---------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 5)
)


for model in models:

    subset = summary[
        summary["model"] == model
    ].sort_values("k")

    ax.errorbar(

        subset["k"],

        subset["mean"] * 100,

        yerr=subset["sem"] * 100,

        marker="o",

        linewidth=2,

        capsize=4,

        color=colors[model],

        label=model

    )


ax.axhline(

    50,

    linestyle="--",

    color="black",

    linewidth=1,

    label="Chance"

)


ax.set_xlabel(
    "Calibration trials per class"
)

ax.set_ylabel(
    "Balanced accuracy (%)"
)

ax.set_title(
    "Motor imagery decoding with limited calibration"
)

ax.set_xticks(
    sorted(summary["k"].unique())
)

ax.legend()

plt.tight_layout()

plt.savefig(

    FIGURES_DIR / "calibration_performance.png",

    dpi=300

)

plt.close()


# ---------------------------------------------
# FIGURE 2: Individual participant improvement
# ---------------------------------------------

table = participant_means.pivot(

    index=["subject", "k"],

    columns="model",

    values="balanced_accuracy"

)


lowest_k = min(
    summary["k"]
)

low = table.xs(

    lowest_k,

    level="k"

).copy()


low["vs_standard"] = (

    low["TESS-guided LR"]
    - low["Standard LR"]

) * 100


low["vs_rest"] = (

    low["TESS-guided LR"]
    - low["Rest-guided LR"]

) * 100


fig, axes = plt.subplots(

    1, 2,

    figsize=(11, 5),

    sharey=True

)


comparisons = [

    (
        "vs_standard",
        "TESS-guided vs. Standard LR"
    ),

    (
        "vs_rest",
        "TESS-guided vs. Rest-guided LR"
    )

]


for ax, (column, title) in zip(
    axes,
    comparisons
):

    values = low[column]

    bar_colors = [

        "#16a34a" if value >= 0

        else "#dc2626"

        for value in values

    ]

    ax.barh(

        [str(subject) for subject in low.index],

        values,

        color=bar_colors

    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_xlabel(
        "Balanced accuracy change (percentage points)"
    )

    ax.set_title(title)


axes[0].set_ylabel(
    "Participant"
)

fig.suptitle(
    f"Participant-level improvement: {lowest_k} trials per class"
)

plt.tight_layout()

plt.savefig(

    FIGURES_DIR / "individual_improvement.png",

    dpi=300

)

plt.close()


# ---------------------------------------------
# FIGURE 3: Source feature informativeness
# ---------------------------------------------

prior_summary = priors.groupby(

    "feature",

    as_index=False

)[

    ["rest_score", "tess_score",
     "rest_penalty", "tess_penalty"]

].mean()


prior_summary["channel"] = (

    prior_summary["feature"]

    .str.split("_")

    .str[0]

)


prior_summary["band"] = (

    prior_summary["feature"]

    .str.split("_")

    .str[1]

)


channel_order = [

    "FC5", "FC1", "FC2", "FC6",

    "C3", "CZ", "C4",

    "CP5", "CP1", "CP2", "CP6"

]


rest_heatmap = prior_summary.pivot(

    index="channel",

    columns="band",

    values="rest_score"

).reindex(

    index=channel_order,

    columns=["mu", "beta"]

)


tess_heatmap = prior_summary.pivot(

    index="channel",

    columns="band",

    values="tess_score"

).reindex(

    index=channel_order,

    columns=["mu", "beta"]

)


maximum = max(

    rest_heatmap.to_numpy().max(),

    tess_heatmap.to_numpy().max()

)


fig, axes = plt.subplots(

    1, 2,

    figsize=(8, 7)

)


sns.heatmap(

    rest_heatmap,

    annot=True,

    fmt=".2f",

    cmap="Blues",

    vmin=0,

    vmax=maximum,

    ax=axes[0]

)


sns.heatmap(

    tess_heatmap,

    annot=True,

    fmt=".2f",

    cmap="Blues",

    vmin=0,

    vmax=maximum,

    ax=axes[1]

)


axes[0].set_title(
    "Rest-derived feature scores"
)

axes[1].set_title(
    "TESS-derived feature scores"
)

plt.tight_layout()

plt.savefig(

    FIGURES_DIR / "feature_importance.png",

    dpi=300

)

plt.close()


# ---------------------------------------------
# Paired statistical comparisons
# ---------------------------------------------

def paired_permutation(differences):

    differences = np.asarray(
        differences
    )

    observed = abs(
        differences.mean()
    )

    null = []

    for signs in product(

        [-1, 1],

        repeat=len(differences)

    ):

        null.append(

            abs(

                np.mean(
                    differences * signs
                )

            )

        )

    return np.mean(

        np.array(null)
        >= observed - 1e-12

    )


stats = []


for k in sorted(summary["k"].unique()):

    subset = table.xs(
        k,
        level="k"
    )


    for baseline in [

        "Standard LR",

        "Rest-guided LR",

        "CSP-LDA"

    ]:

        differences = (

            subset["TESS-guided LR"]
            - subset[baseline]

        ).to_numpy()


        p = paired_permutation(

            differences

        )


        stats.append({

            "k": k,

            "comparison":
                "TESS-guided LR vs " + baseline,

            "mean_difference_pp":
                differences.mean() * 100,

            "std_difference_pp":
                differences.std(ddof=1) * 100,

            "participants_improved":
                int(np.sum(differences > 0)),

            "n_participants":
                len(differences),

            "p_value":
                p

        })


statistics = pd.DataFrame(
    stats
)

statistics.to_csv(

    RESULTS_DIR / "statistics.csv",

    index=False

)


print("\nStatistical comparisons:")

print(
    statistics.to_string(index=False)
)


print("\nAnalysis completed.")

print("Figures and statistics saved.")