import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.linalg import eigh
from scipy.stats import rankdata, t

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from spatial_prepare import (
    CHANNELS,
    FEATURES,
    REST_IDS,
    TESS_IDS
)


CACHE = Path("data/processed/spatial_transfer")
RESULTS = Path("results/spatial_transfer")

SEED = 184
REPEATS = 20

BUDGETS = (5, 10, 20)
STRENGTHS = (0.10, 0.25, 0.50, 0.75)

SHRINK = 0.10
N_COMPONENTS = 4
SOURCE_CAP = 25


TARGET = "Target CSP-LDA"
RIDGE = "Regularized target CSP-LDA"

REST = "Rest-guided CSP-LDA"
TESS = "TESS-guided CSP-LDA"

REST_PRE = "Rest-baseline CSP-LDA"
TESS_PRE = "TESS-baseline CSP-LDA"

SHUFFLE = "Shuffled TESS CSP-LDA"

LR = "ERD standard LR"
LR_REST = "Rest-change ERD LR"
LR_TESS = "TESS-change ERD LR"


MODELS = [
    TARGET,
    RIDGE,
    REST,
    TESS,
    REST_PRE,
    TESS_PRE,
    SHUFFLE,
    LR,
    LR_REST,
    LR_TESS
]


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load(stage):

    with np.load(
        CACHE / f"{stage}.npz",
        allow_pickle=False
    ) as z:

        data = {
            key: z[key]
            for key in z.files
        }

    n = len(data["y"])

    assert data["cov"].shape == (
        n,
        len(CHANNELS),
        len(CHANNELS)
    )

    assert data["features"].shape == (
        n,
        len(FEATURES)
    )

    assert data["channels"].tolist() == CHANNELS
    assert data["feature_names"].tolist() == FEATURES

    assert set(data["y"]) == {0, 1}

    for key in (
        "subject",
        "group",
        "session",
        "run",
        "start"
    ):
        assert len(data[key]) == n

    assert np.isfinite(data["cov"]).all()
    assert np.isfinite(data["features"]).all()

    assert np.allclose(
        np.trace(
            data["cov"],
            axis1=-2,
            axis2=-1
        ),
        1.0
    )

    metadata = pd.DataFrame({
        key: data[key]
        for key in (
            "group",
            "subject",
            "session",
            "run",
            "start"
        )
    })

    assert not metadata.duplicated().any(), (
        "Duplicate epoch IDs"
    )

    return data


def indices(data, group, subject, session, label=None):

    mask = (
        (data["group"] == group)
        &
        (data["subject"] == subject)
        &
        (data["session"] == session)
    )

    if label is not None:

        mask &= data["y"] == label

    return np.flatnonzero(mask)


def rng_for(*values):

    return np.random.default_rng(
        np.random.SeedSequence(
            [SEED, *values]
        )
    )


# --------------------------------------------------
# Covariance alignment and CSP
# --------------------------------------------------


def class_means(cov, y):

    if set(y) != {0, 1}:

        raise ValueError(
            "Both classes are required."
        )

    return np.stack([
        cov[y == c].mean(axis=0)
        for c in (0, 1)
    ])


def inverse_sqrt(a):

    values, vectors = eigh(
        (a + a.T) / 2
    )

    values = np.maximum(
        values,
        1e-10
    )

    return (
        vectors / np.sqrt(values)
    ) @ vectors.T


def align_class_means(cov, y, shrink=SHRINK):

    a = class_means(
        cov,
        y
    )

    p = cov.shape[-1]

    a = (
        (1 - shrink) * a
        +
        shrink * np.eye(p)[None] / p
    )

    w = inverse_sqrt(
        a.mean(axis=0)
    )

    aligned = (
        w[None]
        @ a
        @ w.T[None]
    )

    return aligned, w


def csp_transform(cov, projection):

    variance = np.einsum(
        "ij,njk,ik->ni",
        projection,
        cov,
        projection
    )

    return np.log(
        np.maximum(
            variance,
            1e-12
        )
    )


def csp_score(
    train_cov,
    y,
    test_cov,
    test_y,
    prior=None,
    strength=0.0,
    shrink=SHRINK
):

    a, w = align_class_means(
        train_cov,
        y,
        shrink
    )

    if prior is not None:

        a = (
            (1 - strength) * a
            +
            strength * prior
        )

    p = a.shape[-1]

    _, vectors = eigh(
        (a[1] + a[1].T) / 2,

        a[0] + a[1]
        +
        1e-10 * np.eye(p)
    )

    half = N_COMPONENTS // 2

    cols = np.r_[
        np.arange(half),
        np.arange(p - half, p)
    ]

    projection = (
        vectors[:, cols].T @ w
    )

    z = csp_transform(
        train_cov,
        projection
    )

    ztest = csp_transform(
        test_cov,
        projection
    )

    lda = LinearDiscriminantAnalysis(
        solver="lsqr",
        shrinkage="auto"
    )

    lda.fit(z, y)

    predictions = lda.predict(
        ztest
    )

    return balanced_accuracy_score(
        test_y,
        predictions
    )


# --------------------------------------------------
# ERD-guided logistic regression
# --------------------------------------------------


def smd(x, y):

    a = x[y == 0]
    b = x[y == 1]

    pooled_sd = np.sqrt(
        (
            a.var(axis=0, ddof=1)
            +
            b.var(axis=0, ddof=1)
        ) / 2
    )

    return (
        np.abs(
            a.mean(axis=0)
            -
            b.mean(axis=0)
        )
        /
        np.maximum(
            pooled_sd,
            1e-6
        )
    )


def make_weights(score):

    if np.allclose(score, score[0]):

        return np.ones_like(score)

    ranks = rankdata(
        score,
        method="average"
    )

    return (
        0.5
        +
        (ranks - 1)
        /
        (len(ranks) - 1)
    )


def lr_score(x, y, xt, yt, feature_weight=None):

    scaler = StandardScaler().fit(x)

    z = scaler.transform(x)
    ztest = scaler.transform(xt)

    if feature_weight is not None:

        scale = np.sqrt(
            feature_weight
        )

        z = z * scale
        ztest = ztest * scale

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000
    )

    model.fit(z, y)

    predictions = model.predict(ztest)

    return balanced_accuracy_score(
        yt,
        predictions
    )


# --------------------------------------------------
# Matched source-cohort priors
# --------------------------------------------------


def matched_priors(data, target, late):

    rest = [
        subject
        for subject in REST_IDS
        if subject != target
    ]

    omitted = TESS_IDS[
        REST_IDS.index(target)
    ]

    tess = [
        subject
        for subject in TESS_IDS
        if subject != omitted
    ]

    assert len(rest) == 9
    assert len(tess) == 9

    store = {
        group: {
            1: [],
            late: []
        }
        for group in ("Rest", "TESS")
    }

    improvement = {
        "Rest": [],
        "TESS": []
    }

    shuffled = []
    audit = []

    for pair, (r, s) in enumerate(
        zip(rest, tess)
    ):

        donor_ids = {
            "Rest": r,
            "TESS": s
        }

        pool = {
            (group, session, c): indices(
                data,
                group,
                donor_ids[group],
                session,
                c
            )
            for group in donor_ids
            for session in (1, late)
            for c in (0, 1)
        }

        count = min(
            SOURCE_CAP,
            *(len(ix) for ix in pool.values())
        )

        if count < 5:

            raise ValueError(
                "Insufficient matched source trials "
                f"(target={target}, pair={r}/{s}, "
                f"min={count}). "
                "Inspect extraction quality."
            )

        audit.append({
            "target": target,
            "rest_donor": r,
            "tess_donor": s,
            "tess_omitted": omitted,
            "trials_per_class_per_session": count
        })

        for gi, group in enumerate(donor_ids):

            scores = {}

            for session in (1, late):

                rng = rng_for(
                    target,
                    pair,
                    gi,
                    session,
                    41
                )

                ix = np.concatenate([
                    rng.choice(
                        pool[group, session, c],
                        count,
                        replace=False
                    )
                    for c in (0, 1)
                ])

                labels = data["y"][ix]

                assert np.array_equal(
                    np.bincount(labels),
                    [count, count]
                )

                aligned, _ = align_class_means(
                    data["cov"][ix],
                    labels
                )

                store[group][session].append(
                    aligned
                )

                scores[session] = smd(
                    data["features"][ix],
                    labels
                )

                if group == "TESS" and session == late:

                    y_shuffle = rng_for(
                        target,
                        pair,
                        72
                    ).permutation(labels)

                    shuffled_cov, _ = align_class_means(
                        data["cov"][ix],
                        y_shuffle
                    )

                    shuffled.append(
                        shuffled_cov
                    )

            improvement[group].append(
                scores[late] - scores[1]
            )

    prior = {
        REST: np.mean(
            store["Rest"][late],
            axis=0
        ),

        TESS: np.mean(
            store["TESS"][late],
            axis=0
        ),

        REST_PRE: np.mean(
            store["Rest"][1],
            axis=0
        ),

        TESS_PRE: np.mean(
            store["TESS"][1],
            axis=0
        ),

        SHUFFLE: np.mean(
            shuffled,
            axis=0
        )
    }

    weight = {
        LR_REST: make_weights(
            np.mean(
                improvement["Rest"],
                axis=0
            )
        ),

        LR_TESS: make_weights(
            np.mean(
                improvement["TESS"],
                axis=0
            )
        )
    }

    return prior, weight, audit


# --------------------------------------------------
# Calibration and classifier evaluation
# --------------------------------------------------


def evaluate(data, stage, strength=None):

    if stage == "develop":

        late = 3
        test_session = 4
        budgets = (5,)

    else:

        late = 5
        test_session = 6
        budgets = BUDGETS

    rows = []
    audits = []
    eligibility = []

    for target in REST_IDS:

        train = indices(
            data,
            "Rest",
            target,
            late
        )

        test = indices(
            data,
            "Rest",
            target,
            test_session
        )

        train_classes = [
            train[data["y"][train] == c]
            for c in (0, 1)
        ]

        test_counts = np.bincount(
            data["y"][test],
            minlength=2
        )

        if min(test_counts) < 5:

            raise ValueError(
                f"Target {target} has too few "
                f"test epochs: {test_counts}"
            )

        if min(map(len, train_classes)) < min(budgets):

            raise ValueError(
                f"Target {target} has fewer "
                "than 5 trials/class."
            )

        prior, weights, audit = matched_priors(
            data,
            target,
            late
        )

        audits.extend(audit)

        test_cov = data["cov"][test]
        test_feat = data["features"][test]
        test_y = data["y"][test]

        for k in budgets:

            ok = (
                min(map(len, train_classes)) >= k
            )

            eligibility.append({
                "target": target,
                "k": k,
                "calibration_left": len(train_classes[0]),
                "calibration_right": len(train_classes[1]),
                "test_left": int(test_counts[0]),
                "test_right": int(test_counts[1]),
                "eligible": ok
            })

            if not ok:

                print(
                    f"Target {target}: insufficient "
                    f"class count at k={k}; "
                    "exclude all models at this budget."
                )

                continue

            for repeat in range(REPEATS):

                rng = rng_for(
                    target,
                    repeat,
                    91
                )

                ix = np.concatenate([
                    rng.permutation(c)[:k]
                    for c in train_classes
                ])

                y = data["y"][ix]
                cov = data["cov"][ix]
                feat = data["features"][ix]

                def record(model, score, lam=0.0):

                    rows.append({
                        "subject": target,
                        "k": k,
                        "repeat": repeat,
                        "model": model,
                        "strength": lam,
                        "balanced_accuracy": score,
                        "test_n": len(test_y)
                    })

                record(
                    TARGET,

                    csp_score(
                        cov,
                        y,
                        test_cov,
                        test_y,
                        shrink=0.0
                    )
                )

                record(
                    RIDGE,

                    csp_score(
                        cov,
                        y,
                        test_cov,
                        test_y
                    )
                )

                if stage == "develop":

                    for lam in STRENGTHS:

                        for model in (REST, TESS):

                            record(
                                model,

                                csp_score(
                                    cov,
                                    y,
                                    test_cov,
                                    test_y,
                                    prior[model],
                                    lam
                                ),

                                lam
                            )

                else:

                    for model, p in prior.items():

                        record(
                            model,

                            csp_score(
                                cov,
                                y,
                                test_cov,
                                test_y,
                                p,
                                strength
                            ),

                            strength
                        )

                record(
                    LR,

                    lr_score(
                        feat,
                        y,
                        test_feat,
                        test_y
                    )
                )

                for model, weight in weights.items():

                    record(
                        model,

                        lr_score(
                            feat,
                            y,
                            test_feat,
                            test_y,
                            weight
                        )
                    )

        print(
            f"{stage}: completed target {target:03d}",
            flush=True
        )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(audits),
        pd.DataFrame(eligibility)
    )


# --------------------------------------------------
# Summary and statistical analysis
# --------------------------------------------------


def participant_means(rows):

    return rows.groupby(
        [
            "subject",
            "k",
            "model",
            "strength"
        ],
        as_index=False
    ).balanced_accuracy.mean()


def summarize(rows):

    a = participant_means(rows)

    summary = a.groupby(
        [
            "k",
            "model",
            "strength"
        ]
    ).balanced_accuracy.agg(
        mean="mean",
        std="std",
        n="count"
    ).reset_index()

    summary["sem"] = (
        summary["std"]
        /
        np.sqrt(summary["n"])
    )

    return summary


def signflip(delta):

    n = len(delta)

    if n == 0:
        return float("nan")

    observed = abs(
        np.mean(delta)
    )

    permuted = [
        abs(
            np.dot(sign, delta) / n
        )
        for sign in itertools.product(
            [-1, 1],
            repeat=n
        )
    ]

    return float(
        np.mean(
            np.asarray(permuted)
            >=
            observed - 1e-12
        )
    )


def holm(p):

    p = np.asarray(p)

    order = np.argsort(p)

    adjusted = np.empty_like(p)

    adjusted[order] = np.minimum(
        1,
        np.maximum.accumulate(
            p[order]
            *
            (
                len(p)
                -
                np.arange(len(p))
            )
        )
    )

    return adjusted


def paired_statistics(rows):

    means = participant_means(rows)

    result = []

    comparisons = [
        (TESS, REST),
        (TESS, TARGET),
        (TESS, RIDGE),
        (TESS, SHUFFLE),
        (TESS, TESS_PRE),
        (REST, REST_PRE),
        (LR_TESS, LR_REST),
        (LR_TESS, LR)
    ]

    def add(k, label, delta, primary=False):

        delta = np.asarray(
            delta.dropna()
        ) * 100

        n = len(delta)

        if n < 2:
            return

        mean = delta.mean()
        sd = delta.std(ddof=1)

        half = (
            t.ppf(0.975, n - 1)
            *
            sd
            /
            np.sqrt(n)
        )

        result.append({
            "k": k,

            "comparison": label,

            "primary": primary,

            "n": n,

            "difference_pp": mean,

            "ci_low_pp": mean - half,

            "ci_high_pp": mean + half,

            "participants_improved": int(
                (delta > 1e-10).sum()
            ),

            "p_signflip": signflip(delta)
        })

    for k in BUDGETS:

        table = means[
            means.k == k
        ].pivot(
            index="subject",
            columns="model",
            values="balanced_accuracy"
        )

        if table.empty:
            continue

        for method, baseline in comparisons:

            add(
                k,

                f"{method} vs {baseline}",

                table[method]
                -
                table[baseline],

                primary=(
                    k == 5
                    and method == TESS
                    and baseline == REST
                )
            )

        add(
            k,

            "TESS late-minus-baseline minus "
            "Rest late-minus-baseline",

            (
                table[TESS]
                -
                table[TESS_PRE]
            )

            -

            (
                table[REST]
                -
                table[REST_PRE]
            )
        )

    stats = pd.DataFrame(result)

    stats["p_holm_secondary"] = np.nan

    mask = ~stats["primary"]

    stats.loc[
        mask,
        "p_holm_secondary"
    ] = holm(
        stats.loc[
            mask,
            "p_signflip"
        ].to_numpy()
    )

    return stats


# --------------------------------------------------
# Longitudinal mu-band lateralization
# --------------------------------------------------


def laterality(data, late):

    c3 = FEATURES.index("C3_mu")
    c4 = FEATURES.index("C4_mu")

    rows = []

    for group, ids in (
        ("Rest", REST_IDS),
        ("TESS", TESS_IDS)
    ):

        for subject in ids:

            for session in (1, late):

                left_ix = indices(
                    data,
                    group,
                    subject,
                    session,
                    0
                )

                right_ix = indices(
                    data,
                    group,
                    subject,
                    session,
                    1
                )

                if not len(left_ix) or not len(right_ix):

                    raise ValueError(
                        "Missing classes for lateralization: "
                        f"{group}/{subject}/{session}"
                    )

                x = data["features"]

                left = (
                    x[left_ix, c3]
                    -
                    x[left_ix, c4]
                ).mean()

                right = (
                    x[right_ix, c4]
                    -
                    x[right_ix, c3]
                ).mean()

                rows.append({
                    "group": group,
                    "subject": subject,
                    "session": session,
                    "left": left,
                    "right": right,
                    "mu_lateralization": (
                        left + right
                    ) / 2
                })

    long = pd.DataFrame(rows)

    wide = long.pivot(
        index=["group", "subject"],
        columns="session",
        values="mu_lateralization"
    ).reset_index()

    wide["change"] = (
        wide[late]
        -
        wide[1]
    )

    values = wide["change"].to_numpy()
    group = wide["group"].to_numpy()

    observed = (
        values[group == "TESS"].mean()
        -
        values[group == "Rest"].mean()
    )

    n = int(
        (group == "TESS").sum()
    )

    total = values.sum()

    all_stats = []

    for perm in itertools.combinations(
        range(len(values)),
        n
    ):

        v = values[list(perm)].sum()

        all_stats.append(
            v / n
            -
            (total - v)
            /
            (len(values) - n)
        )

    p = np.mean(
        np.abs(all_stats)
        >=
        abs(observed) - 1e-12
    )

    summary = {
        "rest_change": float(
            values[group == "Rest"].mean()
        ),

        "tess_change": float(
            values[group == "TESS"].mean()
        ),

        "difference": float(observed),

        "p_group_permutation": float(p),

        "interpretation": (
            "Exploratory sensor-level lateralization, "
            "not cortical source localization."
        )
    }

    return long, wide, summary


# --------------------------------------------------
# Figure generation
# --------------------------------------------------


def plots(summary, rows, lateral, stage, strength=None):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    if stage == "develop":

        fig, ax = plt.subplots(
            figsize=(7, 4.4)
        )

        for model, color in [
            (REST, "#2563eb"),
            (TESS, "#15803d")
        ]:

            s = summary[
                summary.model == model
            ].sort_values("strength")

            ax.errorbar(
                s.strength,
                s["mean"] * 100,
                yerr=s["sem"] * 100,

                marker="o",
                label=model,
                color=color,
                capsize=3
            )

        ax.axvline(
            strength,
            linestyle=":",
            color="grey",
            label="Selected strength"
        )

        ax.set(
            xlabel="Covariance transfer strength",
            ylabel="Balanced accuracy (%)",
            title="Development: Session 003 to 004"
        )

        ax.legend(fontsize=8)

        fig.tight_layout()

        fig.savefig(
            RESULTS / "development_strength.png",
            dpi=180
        )

        plt.close(fig)

        return

    colors = {
        TARGET: "#d97706",
        RIDGE: "#64748b",
        REST: "#2563eb",
        TESS: "#15803d",
        REST_PRE: "#93c5fd",
        TESS_PRE: "#86efac",
        SHUFFLE: "#9333ea",
        LR: "#64748b",
        LR_REST: "#2563eb",
        LR_TESS: "#15803d"
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        sharey=True
    )

    panels = [
        (
            axes[0],
            MODELS[:7],
            "Spatial covariance transfer"
        ),

        (
            axes[1],
            MODELS[7:],
            "Longitudinal ERD regularization"
        )
    ]

    for ax, models, title in panels:

        for model in models:

            s = summary[
                summary.model == model
            ].sort_values("k")

            ax.errorbar(
                s.k,
                s["mean"] * 100,
                yerr=s["sem"] * 100,

                color=colors[model],

                marker="o",

                capsize=3,

                label=model,

                linestyle=(
                    "--"
                    if (
                        "baseline" in model
                        or "Shuffled" in model
                    )
                    else "-"
                )
            )

        ax.axhline(
            50,
            color="black",
            linestyle="--",
            linewidth=1
        )

        ax.set(
            title=title,

            xlabel="Calibration trials per class",

            xticks=list(BUDGETS)
        )

        ax.legend(
            fontsize=7,
            loc="best"
        )

    axes[0].set_ylabel(
        "Balanced accuracy (%)"
    )

    fig.suptitle(
        "Held-out Session 006 "
        "(participant means ± SEM)"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "spatial_performance.png",
        dpi=200
    )

    plt.close(fig)

    a = participant_means(rows)

    table = a[
        a.k == 5
    ].pivot(
        index="subject",
        columns="model",
        values="balanced_accuracy"
    )

    delta = (
        table[TESS]
        -
        table[REST]
    ) * 100

    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    ax.barh(
        delta.index.astype(str),
        delta.values,
        color=np.where(
            delta > 0,
            "#16a34a",
            "#dc2626"
        )
    )

    ax.axvline(
        0,
        color="black"
    )

    ax.set(
        title=(
            "TESS vs Rest spatial transfer "
            "(5 trials/class)"
        ),

        xlabel=(
            "Balanced accuracy change "
            "(percentage points)"
        ),

        ylabel="Participant"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "spatial_participant_differences.png",
        dpi=180
    )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    for i, (group, color) in enumerate([
        ("Rest", "#2563eb"),
        ("TESS", "#15803d")
    ]):

        values = lateral[
            lateral.group == group
        ]["change"].to_numpy()

        x = i + np.linspace(
            -0.10,
            0.10,
            len(values)
        )

        ax.scatter(
            x,
            values,
            color=color,
            alpha=0.8
        )

        ax.errorbar(
            i,
            values.mean(),
            yerr=(
                values.std(ddof=1)
                /
                np.sqrt(len(values))
            ),

            color="black",
            marker="_",
            capsize=6,
            markersize=18
        )

    ax.set(
        xticks=[0, 1],

        xticklabels=[
            "Rest",
            "TESS"
        ],

        ylabel=(
            "Change in mu lateralization "
            "(log ratio)"
        ),

        title=(
            "Session 005 minus "
            "pre-conditioning Session 001"
        )
    )

    ax.axhline(
        0,
        color="grey",
        linestyle="--"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "mu_lateralization.png",
        dpi=180
    )

    plt.close(fig)


# --------------------------------------------------
# Main execution
# --------------------------------------------------


def main(stage):

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    selected = (
        RESULTS
        /
        "selected_parameters.json"
    )

    if (
        RESULTS / f"{stage}_results.csv"
    ).exists():

        raise FileExistsError(
            f"{stage} results already exist. "
            "Do not overwrite the experiment."
        )

    data = load(stage)

    prep_hash = str(
        data["prepare_sha"].item()
    )

    expected_sessions = {
        "develop": {1, 3, 4},
        "confirm": {1, 5, 6}
    }[stage]

    assert set(
        data["session"]
    ) == expected_sessions

    assert np.all(
        data["group"][
            data["session"]
            ==
            max(expected_sessions)
        ]
        ==
        "Rest"
    )

    if stage == "develop":

        rows, audit, eligibility = evaluate(
            data,
            stage
        )

        summary = summarize(rows)

        scores = summary[
            summary.model.isin(
                [REST, TESS]
            )
        ].groupby(
            "strength"
        )["mean"].mean()

        # Choose a common strength based on average
        # prediction accuracy, not TESS's advantage.

        winner = float(
            scores.sort_index().idxmax()
        )

        params = {
            "strength": winner,
            "strength_grid": list(STRENGTHS),
            "seed": SEED,
            "repeats": REPEATS,
            "shrinkage": SHRINK,
            "components": N_COMPONENTS,
            "source_cap": SOURCE_CAP,

            "develop_sessions": [
                1, 3, 4
            ],

            "confirm_sessions": [
                1, 5, 6
            ],

            "budgets": list(BUDGETS),

            "selection": (
                "Mean of Rest-guided and "
                "TESS-guided participant accuracy "
                "at k=5"
            ),

            "primary": (
                "TESS-guided vs Rest-guided "
                "CSP at k=5"
            ),

            "prepare_sha": prep_hash,

            "experiment_sha": sha(
                Path(__file__)
            )
        }

        selected.write_text(
            json.dumps(
                params,
                indent=2
            ),
            encoding="utf-8"
        )

        scores.rename(
            "joint_development_accuracy"
        ).to_csv(
            RESULTS / "development_strengths.csv"
        )

        plots(
            summary,
            rows,
            None,
            stage,
            winner
        )

    else:

        if not selected.is_file():

            raise RuntimeError(
                "Run development first."
            )

        params = json.loads(
            selected.read_text(
                encoding="utf-8"
            )
        )

        if (
            params["prepare_sha"] != prep_hash

            or

            params["experiment_sha"]
            != sha(Path(__file__))
        ):

            raise RuntimeError(
                "A script changed since development. "
                "Do not silently change the "
                "locked protocol."
            )

        rows, audit, eligibility = evaluate(
            data,
            stage,
            float(params["strength"])
        )

        summary = summarize(rows)

        paired_statistics(rows).to_csv(
            RESULTS / "confirm_statistics.csv",
            index=False
        )

        long, lateral, lat_stats = laterality(
            data,
            5
        )

        long.to_csv(
            RESULTS / "source_lateralization.csv",
            index=False
        )

        lateral.to_csv(
            RESULTS / "source_lateralization_change.csv",
            index=False
        )

        (
            RESULTS
            /
            "lateralization_statistics.json"
        ).write_text(
            json.dumps(
                lat_stats,
                indent=2
            ),
            encoding="utf-8"
        )

        plots(
            summary,
            rows,
            lateral,
            stage
        )

    rows.to_csv(
        RESULTS / f"{stage}_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / f"{stage}_summary.csv",
        index=False
    )

    participant_means(rows).to_csv(
        RESULTS / f"{stage}_participant_means.csv",
        index=False
    )

    audit.to_csv(
        RESULTS / f"{stage}_donor_audit.csv",
        index=False
    )

    eligibility.to_csv(
        RESULTS / f"{stage}_eligibility.csv",
        index=False
    )

    print(
        summary.to_string(index=False)
    )

    print(
        f"\nSaved files in {RESULTS}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=[
            "develop",
            "confirm"
        ],
        required=True
    )

    args = parser.parse_args()

    main(args.stage)