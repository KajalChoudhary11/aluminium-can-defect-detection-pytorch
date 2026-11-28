"""
STEP 3: CLASSICAL IMAGE PREPROCESSING (OpenCV)
resize -> grayscale -> Gaussian blur (noise removal) -> CLAHE (local contrast)
Output: outputs/processed_images/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from config import (CLAHE_CLIP, CLAHE_TILES, GAUSSIAN_SIGMA, IMG_EXT, PREPROCESS_SIZE,
                    PROCESSED_DIR, RAW_DIR)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
files = sorted(f for f in os.listdir(RAW_DIR) if f.lower().endswith(IMG_EXT))
print(f"Total images found: {len(files)}")

clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES)

for i, name in enumerate(files, 1):
    img = cv2.imread(str(RAW_DIR / name))
    if img is None:
        print(f"Skipping unreadable file: {name}")
        continue

    img = cv2.resize(img, (PREPROCESS_SIZE, PREPROCESS_SIZE))      # same size for all
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)                    # colour not needed
    blur = cv2.GaussianBlur(gray, (0, 0), GAUSSIAN_SIGMA)           # kernel size from sigma
    enhanced = clahe.apply(blur)                                    # contrast-limited equalisation

    cv2.imwrite(str(PROCESSED_DIR / name), enhanced)
    print(f"Processed {i}/{len(files)}: {name}")

print(f"\nProcessed images saved in: {PROCESSED_DIR}")
