"""
STEP 6: TRAIN RESNET-18 (TRANSFER LEARNING)
ImageNet-pretrained ResNet-18, frozen stem + layer1, new 4-class head,
class-weighted cross-entropy, AdamW + cosine LR, early stopping on val macro-F1.
Input : outputs/dataset_split/train, outputs/dataset_split/validation
Output: outputs/models/best_model.pt, results/training_history.csv,
        results/training_curves.png
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from config import CLASSES, MODEL_DIR, RESULTS_DIR, SEED, SPLIT_DIR
from src.dataset import list_images
from src.engine import plot_history, set_seed, train_model

set_seed(SEED)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

tr_p, tr_y = list_images(SPLIT_DIR / "train")
va_p, va_y = list_images(SPLIT_DIR / "validation")
print("train     :", len(tr_y), dict(zip(CLASSES, np.bincount(tr_y, minlength=4).tolist())))
print("validation:", len(va_y), dict(zip(CLASSES, np.bincount(va_y, minlength=4).tolist())))

print("\n===== RESNET-18 TRAINING STARTED =====")
t0 = time.time()
model, weights, history = train_model(tr_p, tr_y, va_p, va_y, seed=SEED)
print(f"===== TRAINING COMPLETED in {time.time() - t0:.0f}s =====")
print("class weights:", dict(zip(CLASSES, [round(w, 2) for w in weights.tolist()])))

torch.save({"state_dict": model.state_dict(), "classes": CLASSES,
            "class_weights": weights}, MODEL_DIR / "best_model.pt")
pd.DataFrame(history).to_csv(RESULTS_DIR / "training_history.csv", index=False)
plot_history(history, RESULTS_DIR / "training_curves.png")
print(f"Model saved to {MODEL_DIR / 'best_model.pt'}")
print("Next: run 07_evaluate_model.py")
