"""
STEP 4: CLASSICAL DEFECT SEGMENTATION (OpenCV)
Background subtraction -> threshold -> morphology -> remove small blobs -> contours.
Tells us WHERE the defect is (the CNN tells WHAT it is).

Why background subtraction? A large median blur erases small defects but keeps the
smooth can surface, so |image - background| is high only at defects. Unlike a
plain dark-pixel threshold, it catches BOTH dark defects (holes, dents) and
bright ones (shiny scratches).

Input : outputs/processed_images/   (run 03 first)
Output: outputs/defect_masks/, outputs/detected_defects/, results/segmentation_summary.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pandas as pd

from config import (BG_KERNEL, BORDER_MARGIN, DETECTED_DIR, DIFF_THRESH, IMG_EXT,
                    MASK_DIR, MIN_DEFECT_AREA, MORPH_RADIUS, PROCESSED_DIR, RESULTS_DIR)

for d in (MASK_DIR, DETECTED_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

files = sorted(f for f in os.listdir(PROCESSED_DIR) if f.lower().endswith(IMG_EXT))
if not files:
    sys.exit("No processed images found. Run 03_preprocess_images.py first.")

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (2 * MORPH_RADIUS + 1, 2 * MORPH_RADIUS + 1))
rows = []

for i, name in enumerate(files, 1):
    gray = cv2.imread(str(PROCESSED_DIR / name), cv2.IMREAD_GRAYSCALE)

    # 4.1 Estimate defect-free background and take the absolute difference
    background = cv2.medianBlur(gray, BG_KERNEL)
    diff = cv2.absdiff(gray, background)

    # 4.2 Threshold: pixels that differ strongly from the background = defect
    _, bw = cv2.threshold(diff, DIFF_THRESH, 255, cv2.THRESH_BINARY)

    # 4.3 Ignore a thin border (tile frames / edge artefacts)
    m = BORDER_MARGIN
    bw[:m, :] = 0; bw[-m:, :] = 0; bw[:, :m] = 0; bw[:, -m:] = 0

    # 4.4 Opening removes thin noise; closing fills small gaps inside defects
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

    # 4.5 Keep connected components of at least MIN_DEFECT_AREA pixels
    n, cc, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    mask = np.zeros_like(bw)
    for k in range(1, n):                                  # label 0 = background
        if stats[k, cv2.CC_STAT_AREA] >= MIN_DEFECT_AREA:
            mask[cc == k] = 255
    cv2.imwrite(str(MASK_DIR / f"mask_{name}"), mask)

    # 4.6 Draw defect boundaries in red
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(result, contours, -1, (0, 0, 255), 2)
    cv2.imwrite(str(DETECTED_DIR / f"detected_{name}"), result)

    rows.append(dict(filename=name, regions=len(contours),
                     defect_area_pct=round(100 * (mask > 0).mean(), 2)))
    print(f"Segmented {i}/{len(files)}: {name} | regions {len(contours)}")

df = pd.DataFrame(rows)
df.to_csv(RESULTS_DIR / "segmentation_summary.csv", index=False)
print(f"\nImages with >=1 defect region: {(df.regions > 0).sum()}/{len(df)}")
print(f"Median regions per image: {df.regions.median():.0f}")
print(f"Masks: {MASK_DIR}\nDetections: {DETECTED_DIR}")
