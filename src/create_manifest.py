from config import (
    RAW_DIR,
    METADATA_DIR,
    SESSIONS,
    EXPECTED_RECORDINGS
)

import pandas as pd
import re


recordings = []

groups = {
    "REST_n10": "Rest",
    "TESS_n10": "TESS"
}


for folder_name, group in groups.items():

    folder = RAW_DIR / folder_name / "Online_Recordings"

    for file in sorted(folder.rglob("*.gdf")):

        subject_match = re.search(
            r"Subject_(\d+)",
            file.parent.parent.name
        )

        session_match = re.search(
            r"_s(\d+)_r(\d+)",
            file.name
        )

        if subject_match is None:
            raise ValueError(file)

        if session_match is None:
            raise ValueError(file)

        subject = int(subject_match.group(1))
        session = int(session_match.group(1))
        run = int(session_match.group(2))

        # Only use sessions 3 and 4

        if session not in SESSIONS:
            continue

        if session == 5 and group != "Rest":
            continue

        # Find the corresponding probability log

        run_id = f"s{session:03d}_r{run:03d}"

        logs = list(
            file.parent.glob(
                f"*{run_id}*probabilities_log.txt"
            )
        )

        if len(logs) != 1:
            raise ValueError(
                f"Unexpected number of logs: {file}"
            )

        log_file = logs[0]

        recordings.append({
            "subject": subject,
            "group": group,
            "day": session,
            "session": session,
            "run": run,
            "path": str(file.relative_to(RAW_DIR)),
            "log_path": str(
                log_file.relative_to(RAW_DIR)
            )
        })


df = pd.DataFrame(recordings)

df = df.sort_values(
    ["group", "subject", "session", "run"]
).reset_index(drop=True)


assert len(df) == EXPECTED_RECORDINGS

assert not df.duplicated(
    ["group", "subject", "session", "run"]
).any()


df.to_csv(
    METADATA_DIR / "recording_manifest.csv",
    index=False
)


print("Total recordings:", len(df))

print("\nParticipants per group:")

print(
    df.groupby("group")["subject"].nunique()
)

print("\nRecordings per group and day:")

print(
    df.groupby(["group", "day"]).size()
)

print("\nRecordings per participant and day:")

print(
    df.groupby(
        ["group", "subject", "day"]
    ).size()
)

print("\nRecording manifest saved successfully.")