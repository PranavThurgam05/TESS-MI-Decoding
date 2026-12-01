from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    SFREQ
)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import welch


data = np.load(
    PROCESSED_DIR / "epochs.npz"
)

X = data["X"]
y = data["y"]
channels = data["channels"]

metadata = pd.read_csv(
    PROCESSED_DIR / "epochs_metadata.csv"
)

print("EEG shape:", X.shape)
print("Labels shape:", y.shape)
print("Channels:", channels)

assert len(X) == len(y)
assert len(X) == len(metadata)

print("\nSignal amplitude in microvolts:")

print(
    np.percentile(
        np.abs(X) * 1e6,
        [50, 95, 99, 100]
    )
)


# Plot example left-hand and right-hand trials

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 6),
    sharey=True
)

time = np.arange(
    X.shape[-1]
) / SFREQ

for label, ax in enumerate(axes):

    trial_index = np.where(
        y == label
    )[0][0]

    for i, channel in enumerate(channels):

        ax.plot(
            time,
            X[trial_index, i] * 1e6 + i * 50,
            linewidth=0.8
        )

    ax.set_yticks(
        np.arange(len(channels)) * 50
    )

    ax.set_yticklabels(channels)

    ax.set_title(
        "Left-hand MI"
        if label == 0
        else "Right-hand MI"
    )

    ax.set_xlabel(
        "Time within EEG epoch (s)"
    )

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "example_epochs.png",
    dpi=300
)

plt.close()


# Plot average power spectra at C3 and C4

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4)
)

for channel, ax in zip(
    ["C3", "C4"],
    axes
):

    channel_index = list(
        channels
    ).index(channel)

    for label in [0, 1]:

        frequencies, psd = welch(
            X[y == label, channel_index],
            fs=SFREQ,
            nperseg=X.shape[-1],
            axis=-1
        )

        mean_psd = psd.mean(axis=0)

        ax.plot(
            frequencies,
            10 * np.log10(
                mean_psd * 1e12 + 1e-20
            ),
            label="Left MI"
            if label == 0
            else "Right MI"
        )

    ax.set_title(channel)
    ax.set_xlim(5, 35)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB µV²/Hz)")
    ax.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "example_psd.png",
    dpi=300
)

plt.close()

print("\nPreprocessing figures saved.")