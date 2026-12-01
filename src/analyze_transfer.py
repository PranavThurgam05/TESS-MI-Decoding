from config import (
    FOLLOWUP,
    RESULTS_DIR,
    FIGURES_DIR
)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from itertools import product


if not FOLLOWUP:

    raise RuntimeError(
        "Set TESS_FOLLOWUP=1 first."
    )


# Load final Day 5 results

df = pd.read_csv(

    RESULTS_DIR / "confirm_metrics.csv"

)


assert set(df["test_day"]) == {5}


# Average repeated trials within participants

participant_means = df.groupby(

    ["subject", "model", "k"],

    as_index=False

)["balanced_accuracy"].mean()


summary = participant_means.groupby(

    ["model", "k"]

)["balanced_accuracy"].agg(

    ["mean", "std", "sem", "count"]

).reset_index()


summary.to_csv(

    RESULTS_DIR / "final_summary.csv",

    index=False

)


# =============================================
# Figure 1: Final classifier performance
# =============================================

colors = {

    "Standard LR": "#64748b",

    "CSP-LDA": "#d97706",

    "Rest-feature LR": "#60a5fa",

    "TESS-feature LR": "#4ade80",

    "Shuffled TESS-feature LR": "#9333ea",

    "Rest-coefficient LR": "#1d4ed8",

    "TESS-coefficient LR": "#15803d"

}


plt.figure(
    figsize=(10, 6)
)


for model in colors:

    subset = summary[

        summary["model"] == model

    ].sort_values("k")


    plt.errorbar(

        subset["k"],

        subset["mean"] * 100,

        yerr=subset["sem"] * 100,

        marker="o",

        linewidth=2,

        capsize=3,

        label=model,

        color=colors[model]

    )


plt.axhline(

    50,

    color="black",

    linestyle="--",

    label="Chance"

)

plt.xlabel(
    "Calibration trials per class"
)

plt.ylabel(
    "Balanced accuracy (%)"
)

plt.title(
    "Motor imagery decoding on independent Day 5 recordings"
)

plt.xticks([5, 10, 20])

plt.legend()

plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(

    FIGURES_DIR / "transfer_performance.png",

    dpi=300

)

plt.close()


# =============================================
# Figure 2: Development ablation
# =============================================

development = pd.read_csv(

    RESULTS_DIR / "develop_summary.csv"

)


fig, axes = plt.subplots(

    1, 2,

    figsize=(12, 5)

)


for name in [

    "Rest-feature LR",

    "TESS-feature LR"

]:

    subset = development[

        development["model"] == name

    ].sort_values("strength")


    axes[0].errorbar(

        subset["strength"],

        subset["mean"] * 100,

        yerr=subset["sem"] * 100,

        marker="o",

        capsize=4,

        label=name,

        color=colors[name]

    )


axes[0].set_xlabel(
    "Feature-weighting strength"
)

axes[0].set_ylabel(
    "Balanced accuracy (%)"
)

axes[0].set_title(
    "Feature-weight ablation"
)

axes[0].legend()


for name in [

    "Rest-coefficient LR",

    "TESS-coefficient LR"

]:

    subset = development[

        development["model"] == name

    ].sort_values("strength")


    axes[1].errorbar(

        subset["strength"],

        subset["mean"] * 100,

        yerr=subset["sem"] * 100,

        marker="o",

        capsize=4,

        label=name,

        color=colors[name]

    )


axes[1].set_xlabel(
    "Coefficient-transfer strength"
)

axes[1].set_ylabel(
    "Balanced accuracy (%)"
)

axes[1].set_title(
    "Coefficient-transfer ablation"
)

axes[1].legend()


plt.tight_layout()

plt.savefig(

    FIGURES_DIR / "transfer_ablation.png",

    dpi=300

)

plt.close()


# =============================================
# Statistical comparisons
# =============================================

table = participant_means.pivot(

    index=["subject", "k"],

    columns="model",

    values="balanced_accuracy"

)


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

            abs(np.mean(
                differences * signs
            ))

        )

    return np.mean(

        np.array(null)
        >= observed - 1e-12

    )


comparisons = [

    (
        "TESS-coefficient LR",
        "Rest-coefficient LR"
    ),

    (
        "TESS-coefficient LR",
        "Standard LR"
    ),

    (
        "TESS-coefficient LR",
        "CSP-LDA"
    ),

    (
        "TESS-coefficient LR",
        "TESS-feature LR"
    ),

    (
        "TESS-feature LR",
        "Rest-feature LR"
    ),

    (
        "TESS-feature LR",
        "Shuffled TESS-feature LR"
    )

]


statistics = []


for k in [5, 10, 20]:

    subset = table.xs(
        k,
        level="k"
    )

    for method, baseline in comparisons:

        diff = (

            subset[method]
            - subset[baseline]

        ).to_numpy()


        statistics.append({

            "k": k,

            "method": method,

            "baseline": baseline,

            "difference_pp":
                diff.mean() * 100,

            "std_difference_pp":
                diff.std(ddof=1) * 100,

            "participants_improved":
                np.sum(diff > 0),

            "n_participants":
                len(diff),

            "p_value":
                paired_permutation(diff)

        })


stats = pd.DataFrame(
    statistics
)

stats.to_csv(

    RESULTS_DIR / "transfer_statistics.csv",

    index=False

)


# =============================================
# Figure 3: Individual transfer improvement
# =============================================

low_calibration = table.xs(

    5,

    level="k"

)


differences = (

    low_calibration["TESS-coefficient LR"]

    - low_calibration["Rest-coefficient LR"]

) * 100


plt.figure(
    figsize=(8, 5)
)


plt.barh(

    differences.index.astype(str),

    differences.values,

    color=[

        "#16a34a" if value >= 0

        else "#dc2626"

        for value in differences

    ]

)


plt.axvline(
    0,
    color="black"
)

plt.xlabel(
    "Balanced accuracy difference (percentage points)"
)

plt.ylabel(
    "Participant"
)

plt.title(
    "TESS vs. Rest coefficient transfer"
)

plt.tight_layout()

plt.savefig(

    FIGURES_DIR / "coefficient_improvement.png",

    dpi=300

)

plt.close()


print("\nFinal classifier performance:")

summary["mean_percent"] = (

    summary["mean"] * 100

)

summary["std_percent"] = (

    summary["std"] * 100

)

print(

    summary[

        ["model", "k", "mean_percent", "std_percent"]

    ].to_string(index=False)

)


print("\nStatistical comparisons:")

print(
    stats.to_string(index=False)
)

print("\nFollow-up analysis completed.")