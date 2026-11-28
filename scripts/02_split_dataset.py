"""
STEP 2: STRATIFIED TRAIN / VALIDATION / TEST SPLIT (70 / 15 / 15)
Stratified = each class keeps the same proportion in every set, so rare
classes (scratch, stain) appear in train, validation AND test.
Output: outputs/dataset_split/{train,validation,test}/<class>/  + split_manifest.csv
Use --force to delete and recreate an existing split.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (CLASSES, LABELED_DIR, SEED, SPLIT_DIR, TEST_OF_HELD_OUT,
                    VAL_TEST_FRACTION)
from src.dataset import list_images

if SPLIT_DIR.exists():
    if "--force" not in sys.argv:
        sys.exit(f"{SPLIT_DIR} already exists. Run with --force to recreate it.")
    shutil.rmtree(SPLIT_DIR)

paths, labels = list_images(LABELED_DIR)

# 70% train, 30% held out -> held out split 50/50 into validation and test
tr_p, tmp_p, tr_y, tmp_y = train_test_split(paths, labels, test_size=VAL_TEST_FRACTION,
                                            stratify=labels, random_state=SEED)
va_p, te_p, va_y, te_y = train_test_split(tmp_p, tmp_y, test_size=TEST_OF_HELD_OUT,
                                          stratify=tmp_y, random_state=SEED)

rows = []
print("===== DATASET SPLIT =====")
for set_name, ps, ys in [("train", tr_p, tr_y), ("validation", va_p, va_y), ("test", te_p, te_y)]:
    for p, y in zip(ps, ys):
        dest = SPLIT_DIR / set_name / CLASSES[y]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest / os.path.basename(p))
        rows.append(dict(filename=os.path.basename(p), cls=CLASSES[y], set=set_name))
    counts = dict(zip(CLASSES, np.bincount(ys, minlength=len(CLASSES)).tolist()))
    print(f"{set_name:10s}: {len(ys):3d} {counts}")

pd.DataFrame(rows).to_csv(SPLIT_DIR / "split_manifest.csv", index=False)
print(f"\nManifest saved: {SPLIT_DIR / 'split_manifest.csv'}")
