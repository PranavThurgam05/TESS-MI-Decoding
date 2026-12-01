from config import (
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

import numpy as np
import pandas as pd
import mne

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

mne.set_log_level("ERROR")


# Load EEG and features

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


X_eeg = epochs["X"]
X_features = features["X"]

y = features["y"]

feature_names = features["names"]


# Check data consistency

assert len(X_eeg) == len(X_features)

assert len(y) == len(metadata)

assert np.array_equal(
    epochs["y"],
    y
)


# Exclude recordings with inconsistent event logs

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

    keep &= (
        ~bad.to_numpy()
    )


print(
    "Trials excluded for log mismatch:",
    np.sum(~keep)
)

X_features = X_features[keep]

X_eeg = X_eeg[keep].astype(
    np.float64
) * 1e6

y = y[keep]

metadata = metadata[
    keep
].reset_index(drop=True)


print("Trials available:", len(y))


# Extract participant information

groups = metadata[
    "group"
].to_numpy()

subjects = metadata[
    "subject"
].to_numpy()

days = metadata[
    "day"
].to_numpy()


rest_subjects = np.unique(
    subjects[groups == "Rest"]
)

tess_subjects = np.unique(
    subjects[groups == "TESS"]
)


assert len(rest_subjects) == 10
assert len(tess_subjects) == 10

assert len(
    np.intersect1d(
        rest_subjects,
        tess_subjects
    )
) == 0


results = []
prior_results = []


# Evaluate every Rest participant

for fold, target in enumerate(rest_subjects):

    print("\n" + "=" * 50)

    print(
        "Target participant:",
        target
    )


    # Rest source group
    # Exclude the held-out participant

    rest_source = (
        (groups == "Rest") &
        (subjects != target) &
        (days == 3)
    )


    # Match source group sizes
    # Rotate omitted TESS participant across folds

    selected_tess = np.delete(
        tess_subjects,
        fold
    )

    tess_source = (
        (groups == "TESS") &
        np.isin(
            subjects,
            selected_tess
        ) &
        (days == 3)
    )


    assert len(
        np.unique(
            subjects[rest_source]
        )
    ) == 9

    assert len(
        np.unique(
            subjects[tess_source]
        )
    ) == 9


    # Calculate source feature informativeness

    rest_scores = feature_scores(
        X_features[rest_source],
        y[rest_source],
        subjects[rest_source]
    )

    tess_scores = feature_scores(
        X_features[tess_source],
        y[tess_source],
        subjects[tess_source]
    )


    # Calculate source-derived penalties

    rest_penalties = feature_penalties(
        rest_scores
    )

    tess_penalties = feature_penalties(
        tess_scores
    )


    # Save feature scores and penalties

    for j, name in enumerate(feature_names):

        prior_results.append({

            "target": target,

            "feature": name,

            "rest_score":
                rest_scores[j],

            "tess_score":
                tess_scores[j],

            "rest_penalty":
                rest_penalties[j],

            "tess_penalty":
                tess_penalties[j]

        })


    # Identify target calibration and testing trials

    target_mask = (
        (subjects == target) &
        (groups == "Rest")
    )

    calibration = np.where(
        target_mask &
        (days == 3)
    )[0]

    test = np.where(
        target_mask &
        (days == 4)
    )[0]


    left = calibration[
        y[calibration] == 0
    ]

    right = calibration[
        y[calibration] == 1
    ]


    # Check that both classes exist in the test set

    assert set(
        np.unique(y[test])
    ) == {0, 1}


    print("Calibration left:", len(left))
    print("Calibration right:", len(right))
    print("Test trials:", len(test))


    # Run each calibration condition

    for k in CALIBRATION_SIZES:

        if min(len(left), len(right)) < k:

            raise ValueError(
                f"Insufficient trials for {target}, k={k}"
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


            # Randomly sample equal numbers per class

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

            rng.shuffle(
                train
            )


            # Ensure no train/test overlap

            assert len(
                np.intersect1d(
                    train,
                    test
                )
            ) == 0


            # Create all four classifiers

            models = [

                (
                    "Standard LR",
                    standard_lr(),
                    X_features
                ),

                (
                    "CSP-LDA",
                    csp_lda(),
                    X_eeg
                ),

                (
                    "Rest-guided LR",
                    guided_lr(rest_penalties),
                    X_features
                ),

                (
                    "TESS-guided LR",
                    guided_lr(tess_penalties),
                    X_features
                )

            ]


            # Train and test each classifier

            for name, model, X in models:

                model.fit(
                    X[train],
                    y[train]
                )

                predictions = model.predict(
                    X[test]
                )


                accuracy = accuracy_score(
                    y[test],
                    predictions
                )

                balanced_accuracy = (
                    balanced_accuracy_score(
                        y[test],
                        predictions
                    )
                )

                f1 = f1_score(
                    y[test],
                    predictions,
                    average="macro"
                )


                results.append({

                    "subject": target,

                    "model": name,

                    "k": k,

                    "repeat": repeat,

                    "n_train": len(train),

                    "n_test": len(test),

                    "accuracy": accuracy,

                    "balanced_accuracy":
                        balanced_accuracy,

                    "f1": f1

                })


        print(
            "Completed calibration size:",
            k
        )


    # Save progress after each participant

    pd.DataFrame(
        results
    ).to_csv(

        RESULTS_DIR / "metrics.csv",

        index=False

    )

    pd.DataFrame(
        prior_results
    ).to_csv(

        RESULTS_DIR / "priors.csv",

        index=False

    )


# Validate completed experiment

expected = (
    len(rest_subjects)
    * len(CALIBRATION_SIZES)
    * N_REPEATS
    * 4
)

assert len(results) == expected


print("\nExperiment completed.")

print(
    "Total model evaluations:",
    len(results)
)