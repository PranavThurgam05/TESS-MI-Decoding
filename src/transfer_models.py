import numpy as np

from scipy.optimize import minimize
from scipy.special import expit

from sklearn.linear_model import LogisticRegression


# Train a source classifier using equally weighted
# subjects and classes.

def train_source_classifier(X, y, subjects):

    sample_weights = np.zeros(
        len(y),
        dtype=float
    )

    for subject in np.unique(subjects):

        for label in [0, 1]:

            mask = (
                (subjects == subject) &
                (y == label)
            )

            count = np.sum(mask)

            if count == 0:

                raise ValueError(
                    "Source subject missing a class"
                )

            sample_weights[mask] = 1.0 / count

    sample_weights *= (
        len(sample_weights)
        / sample_weights.sum()
    )

    # A fixed source regularization parameter

    source_lambda = 0.1

    source = LogisticRegression(

        C=1 / (len(y) * source_lambda),

        max_iter=2000,

        tol=1e-8

    )

    source.fit(

        X,

        y,

        sample_weight=sample_weights

    )

    return source.coef_.ravel()


# Fit target logistic regression with an L2
# penalty centered on the source coefficients.

def coefficient_transfer(
    X_train,
    y_train,
    X_test,
    source_coefficients,
    strength=1.0,
    C=1.0
):

    n_features = X_train.shape[1]

    prior = (
        strength * source_coefficients
    )

    # Objective function and analytic gradient

    def objective(parameters):

        w = parameters[:n_features]
        b = parameters[-1]

        logits = X_train @ w + b

        loss = np.sum(
            np.logaddexp(0, logits)
            - y_train * logits
        )

        penalty = (
            np.sum((w - prior) ** 2)
            / (2 * C)
        )

        probabilities = expit(
            logits
        )

        residual = (
            probabilities - y_train
        )

        gradient_w = (

            X_train.T @ residual

            + (w - prior) / C

        )

        gradient_b = np.sum(
            residual
        )

        gradient = np.concatenate([

            gradient_w,

            [gradient_b]

        ])

        return loss + penalty, gradient


    initial = np.concatenate([

        prior.copy(),

        [0.0]

    ])

    result = minimize(

        objective,

        initial,

        method="L-BFGS-B",

        jac=True,

        options={

            "maxiter": 1000,

            "ftol": 1e-12,

            "gtol": 1e-8

        }

    )

    if not result.success:

        raise RuntimeError(
            result.message
        )

    w = result.x[:n_features]
    b = result.x[-1]

    probabilities = expit(
        X_test @ w + b
    )

    return (
        probabilities >= 0.5
    ).astype(int)