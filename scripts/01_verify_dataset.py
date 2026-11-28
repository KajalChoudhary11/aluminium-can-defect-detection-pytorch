"""
STEP 1: VERIFY LABELLED DATASET
Checks every image is readable, records its size/channels, and flags exact
duplicate files (a duplicate in train AND test would leak test data).
Output: outputs/results/dataset_verification_report.csv
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from PIL import Image

from config import CLASSES, IMG_EXT, LABELED_DIR, RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
rows = []

print("===== DATASET VERIFICATION =====")
for cls in CLASSES:
    folder = LABELED_DIR / cls
    if not folder.is_dir():
        print(f"WARNING: class folder missing: {folder}")
        continue
    bad = 0
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))
    for name in files:
        path = folder / name
        row = dict(filename=name, cls=cls, width=None, height=None, channels=None,
                   file_bytes=path.stat().st_size, md5=None, status="OK", message="Readable")
        try:
            with Image.open(path) as img:
                img.verify()                      # detects truncated / corrupt files
            with Image.open(path) as img:
                row["width"], row["height"] = img.size
                row["channels"] = len(img.getbands())
            row["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
        except Exception as e:                    # unreadable image
            row["status"], row["message"] = "ERROR", str(e)
            bad += 1
        rows.append(row)
    print(f"{cls:10s}: {len(files):3d} images | {bad} unreadable")

df = pd.DataFrame(rows)

# Exact duplicate files (same bytes) -> potential train/test leakage
dupes = df[df["md5"].notna() & df.duplicated("md5", keep=False)]
df["duplicate"] = df["md5"].isin(dupes["md5"])

out = RESULTS_DIR / "dataset_verification_report.csv"
df.to_csv(out, index=False)

print(f"\nTotal checked : {len(df)}")
print(f"Readable      : {(df.status == 'OK').sum()}")
print(f"Unreadable    : {(df.status == 'ERROR').sum()}")
print(f"Duplicate files: {len(dupes)}")
print("\nImage size range (W x H): "
      f"{df.width.min()}-{df.width.max()} x {df.height.min()}-{df.height.max()}")
print(f"Report saved: {out}")
