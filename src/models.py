import numpy as np

from scipy.stats import rankdata

from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis
)

from mne.decoding import CSP


# Standard logistic regression

def standard_lr():

    return make_pipeline(

        StandardScaler(),

        LogisticRegression(
            C=1.0,
            max_iter=1000
        )

    )


# CSP and shrinkage LDA

def csp_lda():

    return make_pipeline(

        CSP(
            n_components=4,
            reg="ledoit_wolf",
            log=True,
            norm_trace=False
        ),

        LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto"
        )

    )


# Calculate feature informativeness

def feature_scores(X, y, subjects):

    scores = []

    for subject in np.unique(subjects):

        mask = subjects == subject

        left = X[
            mask & (y == 0)
        ]

        right = X[
            mask & (y == 1)
        ]

        if len(left) < 2 or len(right) < 2:

            raise ValueError(
                "Insufficient source trials"
            )

        mean_difference = np.abs(
            left.mean(axis=0)
            - right.mean(axis=0)
        )

        pooled_std = np.sqrt(
            (
                left.var(axis=0, ddof=1)
                + right.var(axis=0, ddof=1)
            ) / 2 + 1e-12
        )

        effect_size = (
            mean_difference
            / pooled_std
        )

        scores.append(
            effect_size
        )

    return np.mean(
        scores,
        axis=0
    )


# Turn feature scores into regularization penalties

def feature_penalties(scores):

    ranks = rankdata(
        scores
    )

    normalized = (
        ranks - 1
    ) / (
        len(scores) - 1
    )

    penalties = (
        1.5 - normalized
    )

    penalties = (
        penalties
        / penalties.mean()
    )

    return penalties


# Source-guided logistic regression

def guided_lr(penalties):

    scaling = (
        1 / np.sqrt(penalties)
    )

    def transform(X):

        return X * scaling

    return make_pipeline(

        StandardScaler(),

        FunctionTransformer(
            transform
        ),

        LogisticRegression(
            C=1.0,
            max_iter=1000
        )

    )