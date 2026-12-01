from config import RAW_DIR
from collections import Counter
import mne

files = sorted(RAW_DIR.rglob("*.gdf"))

print("Total GDF files:", len(files))

if not files:
    raise RuntimeError("No GDF files found.")

print("\nFirst 20 GDF files:")

for i, path in enumerate(files[:20]):
    print(i, path.relative_to(RAW_DIR))

file = files[0]

print("\nLoading recording:")
print(file)

raw = mne.io.read_raw_gdf(
    file,
    preload=False
)

print("\nRecording information:")
print(raw.info)

print("\nChannel names:")
print(raw.ch_names)

print("\nSampling frequency:")
print(raw.info["sfreq"])

print("\nNumber of channels:")
print(len(raw.ch_names))

print("\nRecording duration (seconds):")
print(raw.times[-1])

print("\nAnnotation types:")
print(Counter(raw.annotations.description))

print("\nFirst 30 annotations:")

for annotation in raw.annotations[:30]:
    print(annotation)