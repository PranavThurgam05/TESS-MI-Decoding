from config import (
    RAW_DIR,
    METADATA_DIR,
    EPOCH_START,
    EPOCH_END
)

import pandas as pd
import mne

mne.set_log_level("ERROR")


recordings = pd.read_csv(
    METADATA_DIR / "recording_manifest.csv"
)

trials = []
rejected = []
quality = []

# Left = 0, Right = 1

START_CODES = {
    7691: 0,
    7701: 1
}

CUE_CODES = {
    769: 0,
    770: 1
}

END_CODES = {
    7692: 0,
    7693: 0,
    7702: 1,
    7703: 1
}

RESET_CODES = [
    1000,
    768,
    32766
]

ALL_CODES = (
    list(START_CODES)
    + list(CUE_CODES)
    + list(END_CODES)
    + RESET_CODES
)

event_id = {
    str(code): code
    for code in ALL_CODES
}


def reject(row, trial_number, reason):

    rejected.append({
        "subject": row["subject"],
        "group": row["group"],
        "day": row["day"],
        "run": row["run"],
        "path": row["path"],
        "trial": trial_number,
        "reason": reason
    })


def read_log_events(path):

    events = []

    valid_codes = (
        list(START_CODES) +
        list(END_CODES)
    )

    with open(
        path,
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line in file:

            parts = line.split()

            if len(parts) < 3:
                continue

            # Event rows repeat the code three times

            if parts[0] == parts[1] == parts[2]:

                if parts[0].isdigit():

                    code = int(parts[0])

                    if code in valid_codes:
                        events.append(code)

    return events


for index, row in recordings.iterrows():

    file = RAW_DIR / row["path"]

    raw = mne.io.read_raw_gdf(
        file,
        preload=False
    )

    sfreq = raw.info["sfreq"]

    events, _ = mne.events_from_annotations(
        raw,
        event_id=event_id
    )

    current_trial = None
    cue_label = None

    trial_number = 0
    completed_marks = []

    accepted_before = len(trials)
    rejected_before = len(rejected)

    for sample, _, code in events:

        sample = int(sample - raw.first_samp)

        # New trial or recording boundary

        if code in RESET_CODES:

            if current_trial is not None:

                reject(
                    row,
                    current_trial["trial"],
                    "Incomplete trial"
                )

                current_trial = None

            cue_label = None
            continue

        # Left or right cue

        if code in CUE_CODES:

            cue_label = CUE_CODES[code]
            continue

        # Feedback onset

        if code in START_CODES:

            if current_trial is not None:

                reject(
                    row,
                    current_trial["trial"],
                    "New start before previous end"
                )

            trial_number += 1

            current_trial = {
                "trial": trial_number,
                "start_sample": sample,
                "start_code": code,
                "label": START_CODES[code],
                "cue_label": cue_label
            }

            continue

        # Feedback termination

        if code in END_CODES:

            if current_trial is None:
                continue

            trial = current_trial
            current_trial = None

            label = trial["label"]

            # Check consistency of the left/right markers

            if label != END_CODES[code]:

                reject(
                    row,
                    trial["trial"],
                    "Mismatched termination label"
                )

                continue

            completed_marks.extend([
                trial["start_code"],
                code
            ])

            if trial["cue_label"] != label:

                reject(
                    row,
                    trial["trial"],
                    "Missing or mismatched cue"
                )

                continue

            duration = (
                sample - trial["start_sample"]
            ) / sfreq

            # Calculate the exact EEG window

            start = (
                trial["start_sample"]
                + round(EPOCH_START * sfreq)
            )

            stop = (
                trial["start_sample"]
                + round(EPOCH_END * sfreq)
            )

            # Exclude trials that terminate too early

            if stop > sample:

                reject(
                    row,
                    trial["trial"],
                    "Trial too short"
                )

                continue

            if start < 0 or stop > raw.n_times:

                reject(
                    row,
                    trial["trial"],
                    "Outside recording"
                )

                continue

            trials.append({
                "subject": row["subject"],
                "group": row["group"],
                "day": row["day"],
                "session": row["session"],
                "run": row["run"],
                "trial": trial["trial"],
                "path": row["path"],
                "label": label,
                "onset_s":
                    trial["start_sample"] / sfreq,
                "duration_s": duration,
                "start_sample": start,
                "stop_sample": stop
            })

    # Handle unfinished trials at the end of a file

    if current_trial is not None:

        reject(
            row,
            current_trial["trial"],
            "Incomplete final trial"
        )

    # Compare the GDF markers with the probability log

    log_events = read_log_events(
        RAW_DIR / row["log_path"]
    )

    quality.append({
        "subject": row["subject"],
        "group": row["group"],
        "day": row["day"],
        "run": row["run"],
        "starts": trial_number,
        "accepted": len(trials) - accepted_before,
        "rejected": len(rejected) - rejected_before,
        "log_match": completed_marks == log_events
    })

    print(
        f"{index + 1}/{len(recordings)}",
        row["group"],
        "Subject", row["subject"],
        "Day", row["day"],
        "Run", row["run"],
        "Accepted:", len(trials) - accepted_before
    )


# Save the trial manifest

df = pd.DataFrame(trials)

if df.empty:
    raise RuntimeError("No valid trials were found.")

df.to_csv(
    METADATA_DIR / "trial_manifest.csv",
    index=False
)


# Save rejected trials and recording quality

rejected_df = pd.DataFrame(
    rejected,
    columns=[
        "subject", "group", "day", "run",
        "path", "trial", "reason"
    ]
)

rejected_df.to_csv(
    METADATA_DIR / "rejected_trials.csv",
    index=False
)

quality_df = pd.DataFrame(quality)

quality_df.to_csv(
    METADATA_DIR / "recording_quality.csv",
    index=False
)


print("\nTotal accepted trials:", len(df))
print("Total rejected trials:", len(rejected))

print("\nAccepted trials by group and day:")

print(
    df.groupby(
        ["group", "day", "label"]
    ).size()
)

print("\nTrials per participant and class:")

print(
    df.groupby(
        ["group", "subject", "day", "label"]
    ).size().unstack(fill_value=0)
)

print("\nProbability log agreement:")

print(
    quality_df["log_match"].value_counts()
)

print("\nRejection reasons:")

print(
    rejected_df["reason"].value_counts()
)

print("\nTrial manifest completed.")