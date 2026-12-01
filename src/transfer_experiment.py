from config import (
    FOLLOWUP,
    PROCESSED_DIR,
    METADATA_DIR,
    RESULTS_DIR,
    CALIBRATION_SIZES,
    N_REPEATS,
    SEED
)

from models import (
    standard_lr,
    csp_lda,
    guided_lr,
    feature_scores,
    feature_penalties
)

from transfer_models import (
    train_source_classifier,
    coefficient_transfer
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)

import numpy as np
import pandas as pd
import argparse
import json
import mne


mne.set_log_level("ERROR")

if not FOLLOWUP:

    raise RuntimeError(
        "Set TESS_FOLLOWUP=1 first."
    )


# Choose experiment stage

parser = argparse.ArgumentParser()

parser.add_argument(

    "--stage",

    required=True,

    choices=["develop", "confirm"]

)

args = parser.parse_args()

stage = args.stage


ALPHA_GRID = [0.5, 1.0, 2.0]

RHO_GRID = [0.25, 0.5, 1.0]


settings_path = (
    RESULTS_DIR / "selected_parameters.json"
)


if stage == "develop":

    test_day = 4

    # Choose parameters for the primary low-calibration
    # condition only.

    calibration_sizes = [5]

    feature_strengths = ALPHA_GRID
    coefficient_strengths = RHO_GRID

else:

    test_day = 5

    calibration_sizes = CALIBRATION_SIZES

    with open(settings_path) as file:

        settings = json.load(file)

    feature_strengths = [

        settings["feature_alpha"]

    ]

    coefficient_strengths = [

        settings["coefficient_rho"]

    ]


# Load the processed data

epochs = np.load(
    PROCESSED_DIR / "epochs.npz"
)

features = np.load(
    PROCESSED_DIR / "features.npz"
)

metadata = pd.read_csv(
    PROCESSED_DIR / "epochs_metadata.csv"
)

quality = pd.read_csv(
    METADATA_DIR / "recording_quality.csv"
)


X_eeg = epochs["X"].astype(
    np.float64
) * 1e6

X_features = features["X"]

y = features["y"]


assert len(X_eeg) == len(X_features)
assert len(y) == len(metadata)

assert np.array_equal(
    epochs["y"],
    y
)


# Remove recordings with inconsistent event logs

bad_recordings = quality[

    quality["log_match"].astype(str)
    .str.lower() != "true"

]


keep = np.ones(
    len(metadata),
    dtype=bool
)

for _, row in bad_recordings.iterrows():

    bad = (

        (metadata["group"] == row["group"]) &

        (metadata["subject"] == row["subject"]) &

        (metadata["day"] == row["day"]) &

        (metadata["run"] == row["run"])

    )

    keep &= ~bad.to_numpy()


X_eeg = X_eeg[keep]
X_features = X_features[keep]

y = y[keep]

metadata = metadata[
    keep
].reset_index(drop=True)


groups = metadata["group"].to_numpy()

subjects = metadata["subject"].to_numpy()

days = metadata["day"].to_numpy()


rest_subjects = np.unique(
    subjects[groups == "Rest"]
)

tess_subjects = np.unique(
    subjects[groups == "TESS"]
)


assert len(rest_subjects) == 10
assert len(tess_subjects) == 10


results = []


# Function for recording classifier performance

def save_result(
    target,
    name,
    k,
    repeat,
    strength,
    true,
    predicted
):

    results.append({

        "subject": target,

        "model": name,

        "k": k,

        "repeat": repeat,

        "strength": strength,

        "test_day": test_day,

        "n_test": len(true),

        "accuracy":
            accuracy_score(true, predicted),

        "balanced_accuracy":
            balanced_accuracy_score(
                true,
                predicted
            )

    })


# Leave-one-target-participant-out experiment

for fold, target in enumerate(rest_subjects):

    print("\n" + "=" * 60)

    print(
        "Stage:", stage,
        "Target:", target,
        "Test day:", test_day
    )


    # Rest donors exclude the target participant

    rest_source = (

        (groups == "Rest") &

        (subjects != target) &

        (days == 3)

    )


    # Match the number of donors in both groups

    selected_tess = np.delete(
        tess_subjects,
        fold
    )

    tess_source = (

        (groups == "TESS") &

        np.isin(subjects, selected_tess) &

        (days == 3)

    )


    assert len(
        np.unique(subjects[rest_source])
    ) == 9

    assert len(
        np.unique(subjects[tess_source])
    ) == 9


    # Calculate source feature penalties

    rest_penalties = feature_penalties(

        feature_scores(

            X_features[rest_source],

            y[rest_source],

            subjects[rest_source]

        )

    )


    tess_penalties = feature_penalties(

        feature_scores(

            X_features[tess_source],

            y[tess_source],

            subjects[tess_source]

        )

    )


    # Identify calibration and testing data

    target_mask = (

        (groups == "Rest") &

        (subjects == target)

    )

    calibration = np.where(

        target_mask & (days == 3)

    )[0]

    test = np.where(

        target_mask & (days == test_day)

    )[0]


    left = calibration[
        y[calibration] == 0
    ]

    right = calibration[
        y[calibration] == 1
    ]


    assert set(
        np.unique(y[test])
    ) == {0, 1}


    for k in calibration_sizes:

        if min(len(left), len(right)) < k:

            raise ValueError(
                f"Insufficient calibration trials: {target}"
            )


        for repeat in range(N_REPEATS):

            rng = np.random.default_rng(

                np.random.SeedSequence([

                    SEED,

                    int(target),

                    k,

                    repeat

                ])

            )


            # Same calibration trials for every model

            train = np.concatenate([

                rng.choice(
                    left,
                    k,
                    replace=False
                ),

                rng.choice(
                    right,
                    k,
                    replace=False
                )

            ])

            rng.shuffle(train)


            assert len(
                np.intersect1d(train, test)
            ) == 0


            # ---------------------------------------
            # Standard logistic regression
            # ---------------------------------------

            baseline = standard_lr()

            baseline.fit(
                X_features[train],
                y[train]
            )

            prediction = baseline.predict(
                X_features[test]
            )

            save_result(

                target,

                "Standard LR",

                k,

                repeat,

                0,

                y[test],

                prediction

            )


            # ---------------------------------------
            # CSP-LDA
            # ---------------------------------------

            csp = csp_lda()

            csp.fit(
                X_eeg[train],
                y[train]
            )

            prediction = csp.predict(
                X_eeg[test]
            )

            save_result(

                target,

                "CSP-LDA",

                k,

                repeat,

                0,

                y[test],

                prediction

            )


            # ---------------------------------------
            # Feature-weighting ablation
            # ---------------------------------------

            for alpha in feature_strengths:

                for name, penalties in [

                    ("Rest-feature LR", rest_penalties),

                    ("TESS-feature LR", tess_penalties)

                ]:

                    adjusted = penalties ** alpha

                    adjusted /= adjusted.mean()

                    model = guided_lr(
                        adjusted
                    )

                    model.fit(
                        X_features[train],
                        y[train]
                    )

                    prediction = model.predict(
                        X_features[test]
                    )

                    save_result(

                        target,

                        name,

                        k,

                        repeat,

                        alpha,

                        y[test],

                        prediction

                    )


                # Random feature-weight control

                if stage == "confirm":

                    shuffle_rng = np.random.default_rng(

                        np.random.SeedSequence([

                            SEED,

                            int(target),

                            k,

                            repeat,

                            999

                        ])

                    )

                    shuffled = shuffle_rng.permutation(
                        tess_penalties
                    )

                    shuffled = shuffled ** alpha

                    shuffled /= shuffled.mean()

                    model = guided_lr(
                        shuffled
                    )

                    model.fit(
                        X_features[train],
                        y[train]
                    )

                    prediction = model.predict(
                        X_features[test]
                    )

                    save_result(

                        target,

                        "Shuffled TESS-feature LR",

                        k,

                        repeat,

                        alpha,

                        y[test],

                        prediction

                    )


            # ---------------------------------------
            # Common source/target standardization
            # ---------------------------------------

            scaler = StandardScaler()

            scaler.fit(
                X_features[train]
            )

            target_train = scaler.transform(
                X_features[train]
            )

            target_test = scaler.transform(
                X_features[test]
            )

            rest_X = scaler.transform(
                X_features[rest_source]
            )

            tess_X = scaler.transform(
                X_features[tess_source]
            )


            # Unit check:
            # A zero coefficient prior should reproduce
            # ordinary logistic regression.

            if fold == 0 and k == 5 and repeat == 0:

                zero_prediction = coefficient_transfer(

                    target_train,

                    y[train],

                    target_test,

                    np.zeros(X_features.shape[1]),

                    strength=0

                )

                baseline_prediction = baseline.predict(
                    X_features[test]
                )

                agreement = np.mean(

                    zero_prediction
                    == baseline_prediction

                )

                print(
                    "Zero-prior baseline agreement:",
                    agreement
                )

                if agreement < 0.98:

                    raise RuntimeError(
                        "Zero-prior model does not match "
                        "standard logistic regression."
                    )


            # ---------------------------------------
            # Learn source classifier coefficients
            # ---------------------------------------

            rest_coefficients = train_source_classifier(

                rest_X,

                y[rest_source],

                subjects[rest_source]

            )

            tess_coefficients = train_source_classifier(

                tess_X,

                y[tess_source],

                subjects[tess_source]

            )


            # ---------------------------------------
            # Target coefficient transfer
            # ---------------------------------------

            for rho in coefficient_strengths:

                for name, coefficients in [

                    (
                        "Rest-coefficient LR",
                        rest_coefficients
                    ),

                    (
                        "TESS-coefficient LR",
                        tess_coefficients
                    )

                ]:

                    prediction = coefficient_transfer(

                        target_train,

                        y[train],

                        target_test,

                        coefficients,

                        strength=rho

                    )

                    save_result(

                        target,

                        name,

                        k,

                        repeat,

                        rho,

                        y[test],

                        prediction

                    )


        print(
            "Completed calibration size:",
            k
        )


    # Save progress after each target participant

    pd.DataFrame(results).to_csv(

        RESULTS_DIR / f"{stage}_metrics.csv",

        index=False

    )


# Average repetitions within subjects first

df = pd.DataFrame(results)

participant_means = df.groupby(

    ["subject", "model", "k", "strength"],

    as_index=False

)["balanced_accuracy"].mean()


summary = participant_means.groupby(

    ["model", "k", "strength"]

)["balanced_accuracy"].agg(

    ["mean", "std", "sem", "count"]

).reset_index()


summary.to_csv(

    RESULTS_DIR / f"{stage}_summary.csv",

    index=False

)


print("\nSummary:")

print(
    summary.to_string(index=False)
)


# Select parameters on the development session only

if stage == "develop":

    feature_results = summary[

        summary["model"].isin([

            "Rest-feature LR",

            "TESS-feature LR"

        ])

    ]

    coefficient_results = summary[

        summary["model"].isin([

            "Rest-coefficient LR",

            "TESS-coefficient LR"

        ])

    ]


    # Use average performance of both source groups,
    # not the TESS-versus-Rest difference.

    best_alpha = feature_results.groupby(

        "strength"

    )["mean"].mean().idxmax()


    best_rho = coefficient_results.groupby(

        "strength"

    )["mean"].mean().idxmax()


    settings = {

        "feature_alpha": float(best_alpha),

        "coefficient_rho": float(best_rho)

    }


    with open(settings_path, "w") as file:

        json.dump(
            settings,
            file,
            indent=4
        )


    print("\nSelected parameters:")

    print(settings)


print("\nExperiment complete.")

print(
    "Total model evaluations:",
    len(df)
)