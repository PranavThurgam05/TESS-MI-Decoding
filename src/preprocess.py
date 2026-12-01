from config import (
    RAW_DIR,
    METADATA_DIR,
    PROCESSED_DIR,
    ORIGINAL_SFREQ,
    SFREQ,
    CHANNELS,
    RAW_TO_VOLTS,
    ARTIFACT_THRESHOLD,
    EPOCH_START,
    EPOCH_END
)

import numpy as np
import pandas as pd
import mne

from scipy.signal import (
    butter,
    sosfiltfilt,
    detrend,
    resample_poly
)

from math import gcd

mne.set_log_level("ERROR")


manifest = pd.read_csv(
    METADATA_DIR / "trial_manifest.csv"
)


# EEG filter for artifact detection

artifact_filter = butter(
    4,
    [1, 40],
    btype="bandpass",
    fs=ORIGINAL_SFREQ,
    output="sos"
)


# Sensorimotor frequency filter

mi_filter = butter(
    4,
    [8, 30],
    btype="bandpass",
    fs=ORIGINAL_SFREQ,
    output="sos"
)


# Resampling ratio

common = gcd(ORIGINAL_SFREQ, SFREQ)

up = SFREQ // common
down = ORIGINAL_SFREQ // common


# Storage for processed trials

X = []
y = []
metadata = []
artifact_log = []

recordings = manifest.groupby(
    "path",
    sort=False
)


for index, (path, trials) in enumerate(recordings):

    file = RAW_DIR / path

    raw = mne.io.read_raw_gdf(
        file,
        preload=True
    )

    if raw.info["sfreq"] != ORIGINAL_SFREQ:

        raise ValueError(
            f"Unexpected sampling rate: {file}"
        )

    missing_channels = [
        channel
        for channel in CHANNELS
        if channel not in raw.ch_names
    ]

    if missing_channels:

        raise ValueError(
            f"Missing channels: {missing_channels}"
        )


    # Extract selected EEG channels

    data = raw.get_data(
        picks=CHANNELS
    )

    # Convert microvolt-scale values to volts

    data = data * RAW_TO_VOLTS

    accepted = 0
    rejected = 0


    for _, row in trials.iterrows():

        start = int(row["start_sample"])
        stop = int(row["stop_sample"])

        epoch = data[:, start:stop]

        expected_samples = round(
            (EPOCH_END - EPOCH_START)
            * ORIGINAL_SFREQ
        )

        if epoch.shape[1] != expected_samples:

            raise ValueError(
                "Unexpected epoch length"
            )

        # Reject invalid numerical values

        if not np.isfinite(epoch).all():

            artifact_log.append({
                **row.to_dict(),
                "accepted": False,
                "reason": "Nonfinite EEG values",
                "peak_to_peak_uv": np.nan
            })

            rejected += 1
            continue


        # Remove DC offsets and linear trends

        epoch = detrend(
            epoch,
            axis=-1,
            type="linear"
        )


        # Band-pass filter for artifact detection

        qc_epoch = sosfiltfilt(
            artifact_filter,
            epoch,
            axis=-1
        )


        # Calculate peak-to-peak amplitude

        peak_to_peak = np.ptp(
            qc_epoch,
            axis=-1
        )

        maximum_amplitude = np.max(
            peak_to_peak
        )


        # Reject contaminated trials

        if maximum_amplitude > ARTIFACT_THRESHOLD:

            artifact_log.append({
                **row.to_dict(),
                "accepted": False,
                "reason": "Amplitude artifact",
                "peak_to_peak_uv":
                    maximum_amplitude * 1e6
            })

            rejected += 1
            continue


        # Filter to motor-imagery frequencies

        filtered = sosfiltfilt(
            mi_filter,
            epoch,
            axis=-1
        )


        # Resample from 512 Hz to 128 Hz

        processed = resample_poly(
            filtered,
            up,
            down,
            axis=-1
        )

        assert processed.shape == (
            len(CHANNELS),
            round(
                (EPOCH_END - EPOCH_START)
                * SFREQ
            )
        )


        # Store accepted trial

        X.append(
            processed.astype(np.float32)
        )

        y.append(
            int(row["label"])
        )

        metadata.append(
            row.to_dict()
        )

        artifact_log.append({
            **row.to_dict(),
            "accepted": True,
            "reason": "",
            "peak_to_peak_uv":
                maximum_amplitude * 1e6
        })

        accepted += 1


    print(
        f"{index + 1}/{len(recordings)}",
        file.name,
        "Accepted:", accepted,
        "Rejected:", rejected
    )

    del raw
    del data


# Save artifact rejection information

artifact_df = pd.DataFrame(
    artifact_log
)

artifact_df.to_csv(
    METADATA_DIR / "artifact_log.csv",
    index=False
)

if not X:

    raise RuntimeError(
        "All epochs were rejected. "
        "Inspect artifact_log.csv."
    )


# Convert lists to arrays

X = np.stack(X)
y = np.array(y)

metadata_df = pd.DataFrame(
    metadata
)


# Validate processed data

assert len(X) == len(y)
assert len(X) == len(metadata_df)
assert np.isfinite(X).all()
assert set(np.unique(y)) == {0, 1}


# Save processed EEG

np.savez_compressed(
    PROCESSED_DIR / "epochs.npz",
    X=X,
    y=y,
    channels=CHANNELS
)

metadata_df.to_csv(
    PROCESSED_DIR / "epochs_metadata.csv",
    index=False
)


# Print final summary

print("\nPreprocessing completed.")

print("EEG array shape:", X.shape)
print("Label array shape:", y.shape)

print("Total input trials:", len(manifest))
print("Total accepted trials:", len(X))

print(
    "Total artifact rejections:",
    len(manifest) - len(X)
)

print(
    "Retention percentage:",
    100 * len(X) / len(manifest)
)

print("\nClass distribution:")

print(
    pd.Series(y).value_counts()
)

print("\nTrials per participant and class:")

counts = metadata_df.groupby(
    ["group", "subject", "day", "label"]
).size().unstack(fill_value=0)

print(counts)

counts.to_csv(
    METADATA_DIR / "processed_trial_counts.csv"
)

print("\nPeak-to-peak amplitudes in microvolts:")

print(
    artifact_df["peak_to_peak_uv"].describe()
)

print("\nProcessed dataset saved successfully.")