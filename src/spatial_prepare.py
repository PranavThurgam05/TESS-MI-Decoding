import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt


ROOT = Path(
    r"C:\Users\thurg\Documents\Data_Proj\d1_Main_Group_n20"
)

OUT = Path("data/processed/spatial_transfer")

CHANNELS = [
    "FC5", "FC1", "FC2", "FC6",
    "C3", "CZ", "C4",
    "CP5", "CP1", "CP2", "CP6"
]

BANDS = {
    "mu": (8, 13),
    "beta": (13, 30)
}

FEATURES = [
    f"{ch}_{band}"
    for band in BANDS
    for ch in CHANNELS
]

GROUPS = {
    "Rest": "REST_n10",
    "TESS": "TESS_n10"
}

REST_IDS = [
    4, 8, 9, 10, 13,
    17, 18, 19, 20, 22
]

TESS_IDS = [
    2, 3, 5, 6, 7,
    11, 14, 15, 16, 21
]

STAGE = {
    "develop": {
        "Rest": (1, 3, 4),
        "TESS": (1, 3)
    },
    "confirm": {
        "Rest": (1, 5, 6),
        "TESS": (1, 5)
    }
}

STARTS = {
    7691: 0,
    7701: 1
}

ENDS = {
    7692: 0,
    7693: 0,
    7702: 1,
    7703: 1
}

CUES = {
    769: 0,
    770: 1
}

ARTIFACT_UV = 150.0

REFERENCE_S = (-0.8, 0.0)
TASK_S = (0.1, 1.1)


def discover(root, stage):
    result = []

    for group, folder in GROUPS.items():

        online = root / folder / "Online_Recordings"

        if not online.is_dir():
            raise FileNotFoundError(
                f"Cannot find {online}"
            )

        for path in online.rglob("*.gdf"):

            folder_match = next(
                (
                    re.match(
                        r"Subject_(\d+)_Session_(\d+)",
                        p,
                        re.I
                    )
                    for p in path.relative_to(online).parts[:-1]
                    if re.match(
                        r"Subject_(\d+)_Session_(\d+)",
                        p,
                        re.I
                    )
                ),
                None
            )

            file_match = re.search(
                r"_s(\d+)_r(\d+)",
                path.name,
                re.I
            )

            if not folder_match or not file_match:
                raise ValueError(
                    f"Unexpected online GDF name: {path}"
                )

            subject, session = map(
                int, folder_match.groups()
            )

            file_session, run = map(
                int, file_match.groups()
            )

            if session != file_session:

                # Known naming discrepancy for Rest 017.
                # Folder and recording timestamps indicate
                # that this belongs to Session 001.

                known = (
                    group, subject, session, run, file_session
                ) == ("Rest", 17, 1, 3, 2)

                if not known:
                    raise ValueError(
                        f"Unexpected session mismatch: {path}"
                    )

                print(
                    "Known filename session discrepancy; "
                    f"using folder/timestamp: {path.name}"
                )

            if session not in STAGE[stage][group]:
                continue

            log = path.with_name(
                path.stem + "_probabilities_log.txt"
            )

            result.append(
                (
                    group,
                    subject,
                    session,
                    run,
                    path,
                    log
                )
            )

    result.sort(key=lambda r: r[:4])

    keys = [r[:4] for r in result]

    if len(set(keys)) != len(keys):
        raise ValueError(
            "Duplicate group/subject/session/run."
        )

    for group, ids in [
        ("Rest", REST_IDS),
        ("TESS", TESS_IDS)
    ]:

        for session in STAGE[stage][group]:

            actual = {
                r[1]
                for r in result
                if r[0] == group and r[2] == session
            }

            if actual != set(ids):
                raise ValueError(
                    f"{group} session {session}: "
                    f"found {actual}; expected {ids}"
                )

    return result


def decode_text(path):
    raw = path.read_bytes()

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")

    if b"\x00" in raw[:200]:
        return raw.decode(
            "utf-16-le",
            errors="replace"
        )

    return raw.decode(
        "utf-8-sig",
        errors="replace"
    )


def complete_pairs(codes):

    pending = None
    pairs = []

    for c in codes:

        if c in STARTS:
            pending = c

        elif c in ENDS:

            if (
                pending is not None
                and STARTS[pending] == ENDS[c]
            ):
                pairs.append((pending, c))

            pending = None

        elif c in (768, 1000, 32766) or c in CUES:
            pending = None

    return pairs


def log_pairs(path):

    codes = []

    for line in decode_text(path).splitlines():

        tokens = line.split()

        valid_codes = {
            "7691", "7701",
            "7692", "7693",
            "7702", "7703"
        }

        if (
            len(tokens) >= 3
            and tokens[0] in valid_codes
            and tokens[0] == tokens[1] == tokens[2]
        ):
            codes.append(int(tokens[0]))

    return complete_pairs(codes)


def valid_trials(events, sf, length):

    cue = None
    pending = None
    result = []

    for sample, code in events:

        t = sample / sf

        if code in (768, 1000, 32766):

            cue = None
            pending = None

        elif code in CUES:

            cue = (t, CUES[code])
            pending = None

        elif code in STARTS:

            pending = None

            if (
                cue is not None
                and cue[1] == STARTS[code]
                and 1.5 <= t - cue[0] <= 2.5
            ):
                pending = (
                    sample,
                    STARTS[code]
                )

            cue = None

        elif code in ENDS:

            if pending is not None:

                start, label = pending

                duration = (sample - start) / sf

                if (
                    label == ENDS[code]
                    and duration >= TASK_S[1]
                ):

                    a = start + round(
                        REFERENCE_S[0] * sf
                    )

                    b = start + round(
                        TASK_S[0] * sf
                    )

                    c = start + round(
                        TASK_S[1] * sf
                    )

                    if 0 <= a < start < b < c <= length:

                        result.append(
                            (start, label, a, b, c)
                        )

            cue = None
            pending = None

    return result


def filter_data(x, band, sf):

    sos = butter(
        4,
        band,
        btype="bandpass",
        fs=sf,
        output="sos"
    )

    return sosfilt(
        sos,
        x,
        axis=-1
    )


def trial_cov(x):

    x = x - x.mean(
        axis=-1,
        keepdims=True
    )

    cov = x @ x.T

    trace = np.trace(cov)

    if not np.isfinite(trace) or trace <= 1e-15:
        return None

    return cov / trace


def process_one(record, root):

    import mne

    group, subject, session, run, path, log = record

    q = {
        "group": group,
        "subject": subject,
        "session": session,
        "run": run,
        "path": str(path.relative_to(root)),

        "filename_subject_mismatch": (
            int(
                re.search(
                    r"Subject_(\d+)",
                    path.name
                ).group(1)
            ) != subject
        ),

        "filename_session_mismatch": (
            int(
                re.search(
                    r"_s(\d+)_r",
                    path.name,
                    re.I
                ).group(1)
            ) != session
        ),

        "filename_singlepulse": (
            "singlepulse" in path.name.lower()
        ),

        "starts_left": 0,
        "starts_right": 0,
        "eligible_left": 0,
        "eligible_right": 0,
        "accepted_left": 0,
        "accepted_right": 0,
        "log_status": ""
    }

    if not log.is_file():

        q["log_status"] = "missing"

        return [], q

    raw = mne.io.read_raw_gdf(
        str(path),
        preload=False,
        verbose="ERROR"
    )

    try:

        sf = float(raw.info["sfreq"])

        if sf != 512:

            raise ValueError(
                f"Unexpected sampling rate {sf}: {path}"
            )

        descriptions = set(
            map(str, raw.annotations.description)
        )

        codes = (
            set(STARTS)
            | set(ENDS)
            | set(CUES)
            | {768, 1000, 32766}
        )

        event_id = {
            str(c): c
            for c in codes
            if str(c) in descriptions
        }

        if not event_id:

            q["log_status"] = "no_recognized_events"

            return [], q

        events, _ = mne.events_from_annotations(
            raw,
            event_id=event_id,
            use_rounding=True,
            verbose="ERROR"
        )

        events = [
            (
                int(sample - raw.first_samp),
                int(code)
            )
            for sample, _, code in events
        ]

        q["starts_left"] = sum(
            code == 7691
            for _, code in events
        )

        q["starts_right"] = sum(
            code == 7701
            for _, code in events
        )

        eeg_pairs = complete_pairs(
            [code for _, code in events]
        )

        probability_pairs = log_pairs(log)

        if not eeg_pairs or eeg_pairs != probability_pairs:

            q["log_status"] = "mismatch"

            q["gdf_complete_pairs"] = len(
                eeg_pairs
            )

            q["log_complete_pairs"] = len(
                probability_pairs
            )

            return [], q

        q["log_status"] = "matched"

        channel_map = {
            name.strip().upper(): name
            for name in raw.ch_names
        }

        if not all(
            ch in channel_map
            for ch in CHANNELS
        ):

            raise ValueError(
                f"Missing selected EEG channels: {path}"
            )

        x = raw.get_data(
            picks=[
                channel_map[ch]
                for ch in CHANNELS
            ]
        ) 

        if not np.isfinite(x).all():

            q["log_status"] = "nonfinite_eeg"

            return [], q

        eligible = valid_trials(
            events,
            sf,
            x.shape[-1]
        )

        q["eligible_left"] = sum(
            trial[1] == 0
            for trial in eligible
        )

        q["eligible_right"] = sum(
            trial[1] == 1
            for trial in eligible
        )

        broad = filter_data(
            x,
            (8, 30),
            sf
        )
        peak_to_peak_values = []

        for start, label, a, b, c in eligible:

            reference_ptp = np.ptp(
                broad[:, a:start],
                axis=-1
            ).max()

            task_ptp = np.ptp(
                broad[:, b:c],
                axis=-1
            ).max()

            peak_to_peak_values.append(
                max(reference_ptp, task_ptp)
            )

        if peak_to_peak_values:

            q["median_peak_to_peak_uv"] = float(
                np.median(peak_to_peak_values)
            )

            q["max_peak_to_peak_uv"] = float(
                np.max(peak_to_peak_values)
            )

        else:

            q["median_peak_to_peak_uv"] = np.nan
            q["max_peak_to_peak_uv"] = np.nan
        band_data = {
            name: filter_data(
                x,
                band,
                sf
            )
            for name, band in BANDS.items()
        }

        rows = []

        for start, label, a, b, c in eligible:

            reference = broad[:, a:start]
            task = broad[:, b:c]

            if (
                np.ptp(
                    reference,
                    axis=-1
                ).max() > ARTIFACT_UV
                or
                np.ptp(
                    task,
                    axis=-1
                ).max() > ARTIFACT_UV
            ):
                continue

            cov = trial_cov(task)

            if cov is None:
                continue

            features = []

            for band in BANDS:

                z = band_data[band]

                reference_power = np.var(
                    z[:, a:start],
                    axis=-1
                )

                task_power = np.var(
                    z[:, b:c],
                    axis=-1
                )

                features.extend(
                    np.log(
                        (task_power + 1e-12)
                        /
                        (reference_power + 1e-12)
                    )
                )

            if not np.isfinite(features).all():
                continue

            rows.append(
                (
                    cov,
                    features,
                    label,
                    subject,
                    group,
                    session,
                    run,
                    start
                )
            )

        q["accepted_left"] = sum(
            row[2] == 0
            for row in rows
        )

        q["accepted_right"] = sum(
            row[2] == 1
            for row in rows
        )

        return rows, q

    finally:

        raw.close()


def prepare(root, stage):

    if stage == "confirm":

        parameters = Path(
            "results/spatial_transfer/selected_parameters.json"
        )

        if not parameters.is_file():

            raise RuntimeError(
                "Complete development and model "
                "selection before Session 006 extraction."
            )

    records = discover(root, stage)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    cache = OUT / f"{stage}.npz"

    if cache.exists():

        raise FileExistsError(
            f"{cache} already exists. "
            "Do not overwrite an existing run."
        )

    print(
        f"{stage}: {len(records)} recordings."
    )

    rows = []
    quality = []

    for i, record in enumerate(records, 1):

        block, q = process_one(
            record,
            root
        )

        rows.extend(block)
        quality.append(q)

        print(
            f"{i}/{len(records)} "
            f"{record[:4]} "
            f"accepted={len(block)} "
            f"log={q['log_status']}",
            flush=True
        )

    if not rows:

        raise RuntimeError(
            "No valid epochs. Check event markers and logs."
        )

    cov, features, y, subject, group, session, run, start = zip(
        *rows
    )

    prepare_sha = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()

    np.savez_compressed(
        cache,

        cov=np.asarray(cov),

        features=np.asarray(features),

        y=np.asarray(y, dtype=int),

        subject=np.asarray(subject, dtype=int),

        group=np.asarray(group),

        session=np.asarray(session, dtype=int),

        run=np.asarray(run, dtype=int),

        start=np.asarray(start, dtype=int),

        channels=np.asarray(CHANNELS),

        feature_names=np.asarray(FEATURES),

        prepare_sha=np.asarray(prepare_sha)
    )

    qdf = pd.DataFrame(quality)

    qdf.to_csv(
        OUT / f"{stage}_quality.csv",
        index=False
    )

    metadata = pd.DataFrame({
        "group": group,
        "subject": subject,
        "session": session,
        "run": run,
        "label": y
    })

    counts = metadata.groupby(
        [
            "group",
            "subject",
            "session",
            "label"
        ]
    ).size().unstack(
        fill_value=0
    )

    counts.to_csv(
        OUT / f"{stage}_trial_counts.csv"
    )

    print(counts.to_string())

    print(
        "\nLog checks:\n",
        qdf["log_status"].value_counts().to_string()
    )

    print(
        f"\nSaved {cache}: "
        f"{len(y)} trials, "
        f"{len(CHANNELS)} channels."
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT
    )

    parser.add_argument(
        "--stage",
        required=True,
        choices=STAGE
    )

    args = parser.parse_args()

    prepare(
        args.root,
        args.stage
    )