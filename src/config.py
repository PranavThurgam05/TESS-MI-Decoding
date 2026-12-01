from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = Path(
    r"C:\Users\thurg\Documents\Data_Proj\d1_Main_Group_n20"
)

FOLLOWUP = (
    os.environ.get("TESS_FOLLOWUP") == "1"
)

WORK_DIR = (
    ROOT / "followup"
    if FOLLOWUP
    else ROOT
)

METADATA_DIR = WORK_DIR / "data" / "metadata"
PROCESSED_DIR = WORK_DIR / "data" / "processed"
RESULTS_DIR = WORK_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

for folder in [
    METADATA_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR
]:
    folder.mkdir(
        parents=True,
        exist_ok=True
    )

ORIGINAL_SFREQ = 512
SFREQ = 128

CHANNELS = [
    "FC5", "FC1", "FC2", "FC6",
    "C3", "CZ", "C4",
    "CP5", "CP1", "CP2", "CP6"
]

BANDS = {
    "mu": (8, 13),
    "beta": (13, 30)
}

EPOCH_START = 0.1
EPOCH_END = 1.1

RAW_TO_VOLTS = 1e-6
ARTIFACT_THRESHOLD = 200e-6

CALIBRATION_SIZES = [5, 10, 20]
N_REPEATS = 10
SEED = 42

SESSIONS = (
    [3, 4, 5]
    if FOLLOWUP
    else [3, 4]
)

EXPECTED_RECORDINGS = (
    200
    if FOLLOWUP
    else 160
)