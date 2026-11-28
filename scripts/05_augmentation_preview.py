"""
STEP 5: DATA AUGMENTATION PREVIEW
Augmentation itself happens ON THE FLY during training (src/transforms.py),
applied to TRAIN images only, so no augmented copy of a test image can leak
into training. This script saves examples so you can check the augmentations
look realistic.
Input : outputs/dataset_split/train/   (run 02 first)
Output: outputs/augmentation_preview/<class>_augmentations.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from config import AUG_PREVIEW_DIR, CLASSES, IMG_EXT, SEED, SPLIT_DIR
from src.transforms import preview_tf

N_IMAGES, N_AUG = 3, 5            # 3 images per class, 5 random augmentations each
torch.manual_seed(SEED)
AUG_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

for cls in CLASSES:
    folder = SPLIT_DIR / "train" / cls
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))[:N_IMAGES]
    fig, axes = plt.subplots(len(files), N_AUG + 1, figsize=(2 * (N_AUG + 1), 2.2 * len(files)),
                             squeeze=False)
    for r, name in enumerate(files):
        img = Image.open(folder / name).convert("RGB")
        axes[r, 0].imshow(img.resize((224, 224))); axes[r, 0].set_title("original", fontsize=8)
        for c in range(1, N_AUG + 1):
            axes[r, c].imshow(preview_tf(img)); axes[r, c].set_title(f"aug {c}", fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle(f"Class: {cls}")
    fig.tight_layout()
    out = AUG_PREVIEW_DIR / f"{cls}_augmentations.png"
    fig.savefig(out, dpi=100); plt.close(fig)
    print(f"Saved {out}")
