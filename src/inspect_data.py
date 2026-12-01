from config import RAW_DIR, METADATA_DIR
import pandas as pd

if not RAW_DIR.exists():
    raise FileNotFoundError(RAW_DIR)

print("Dataset location:")
print(RAW_DIR)

print("\nTop-level folders:")

for path in sorted(RAW_DIR.iterdir()):
    print(path.name)

files = []

for path in sorted(RAW_DIR.rglob("*")):

    if path.is_file():

        files.append({
            "path": str(path.relative_to(RAW_DIR)),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_mb": round(
                path.stat().st_size / 1000000, 2
            )
        })

df = pd.DataFrame(files)

if df.empty:
    raise RuntimeError("No files found.")

print("\nTotal files:")
print(len(df))

print("\nFile types:")
print(df["extension"].value_counts())

print("\nFirst 30 files:")
print(df.head(30).to_string(index=False))

df.to_csv(
    METADATA_DIR / "file_inventory.csv",
    index=False
)

print("\nFile inventory saved.")