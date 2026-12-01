from config import (
    PROCESSED_DIR,
    SFREQ,
    BANDS
)

import numpy as np

from scipy.signal import welch
from scipy.integrate import trapezoid


data = np.load(
    PROCESSED_DIR / "epochs.npz"
)

X = data["X"]
y = data["y"]
channels = data["channels"]


# Estimate power spectral density

frequencies, psd = welch(
    X,
    fs=SFREQ,
    nperseg=X.shape[-1],
    axis=-1
)


features = []
feature_names = []


# Calculate log bandpower

for channel_index, channel in enumerate(channels):

    for band_name, (low, high) in BANDS.items():

        indices = (
            (frequencies >= low) &
            (frequencies <= high)
        )

        power = trapezoid(
            psd[:, channel_index, :][:, indices],
            x=frequencies[indices],
            axis=-1
        )

        log_power = np.log(
            power + 1e-30
        )

        features.append(
            log_power
        )

        feature_names.append(
            channel + "_" + band_name
        )


# Combine all features

features = np.column_stack(
    features
)


# Validate the feature matrix

assert len(features) == len(y)

assert features.shape[1] == 22

assert np.isfinite(features).all()


# Save features

np.savez_compressed(
    PROCESSED_DIR / "features.npz",
    X=features,
    y=y,
    names=feature_names
)


print("Original EEG shape:", X.shape)

print("Feature shape:", features.shape)

print("\nFeature names:")

for name in feature_names:

    print(name)

print("\nFeature extraction completed.")