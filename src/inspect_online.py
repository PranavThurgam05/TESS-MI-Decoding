from config import RAW_DIR, METADATA_DIR, CHANNELS
from collections import Counter

import mne
import numpy as np
import pandas as pd


df = pd.read_csv(
    METADATA_DIR / "recording_manifest.csv"
)

mne.set_log_level("ERROR")


for group in ["Rest", "TESS"]:

    for day in [3, 4]:

        subset = df[
            (df["group"] == group) &
            (df["day"] == day)
        ]

        row = subset.iloc[0]

        file = RAW_DIR / row["path"]
        log_file = RAW_DIR / row["log_path"]

        print("\n" + "=" * 80)

        print("Group:", group)
        print("Day:", day)
        print("Subject:", row["subject"])
        print("Run:", row["run"])

        print("\nEEG file:")
        print(file)

        raw = mne.io.read_raw_gdf(
            file,
            preload=False
        )

        print("\nSampling frequency:")
        print(raw.info["sfreq"])

        print("\nChannel names:")
        print(raw.ch_names)

        print("\nRecording duration:")
        print(raw.times[-1])

        print("\nAnnotation counts:")

        print(
            Counter(
                raw.annotations.description
            )
        )

        print("\nFirst 40 annotations:")

        for annotation in raw.annotations[:40]:

            print(
                round(annotation["onset"], 4),
                annotation["description"],
                round(annotation["duration"], 4)
            )

        # Inspect representative raw signal values

        data = raw.get_data(
            picks=CHANNELS,
            start=0,
            stop=min(
                raw.n_times,
                int(raw.info["sfreq"] * 60)
            )
        )

        print("\nRaw EEG amplitude statistics:")

        print("Minimum:", np.min(data))
        print("Maximum:", np.max(data))
        print("Standard deviation:", np.std(data))

        print(
            "95th percentile absolute amplitude:",
            np.percentile(np.abs(data), 95)
        )

        # Inspect the original online recording log

        print("\nProbability log:")
        print(log_file)

        lines = log_file.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines()

        print("\nNumber of log lines:", len(lines))

        print("\nFirst 25 lines of probability log:")

        for line in lines[:25]:
            print(line)

        print("\nLast 10 lines of probability log:")

        for line in lines[-10:]:
            print(line)


print("\nOnline recording inspection completed.")