from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = Path(r"C:\Users\thurg\Documents\Data_Proj\d1_Main_Group_n20")

METADATA_DIR = ROOT / "data" / "metadata"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

for folder in [
    METADATA_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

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

CALIBRATION_SIZES = [5, 10, 20]
N_REPEATS = 10
SEED = 42