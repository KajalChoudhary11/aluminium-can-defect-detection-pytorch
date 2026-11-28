"""
STEP 7: EVALUATE ON THE HELD-OUT TEST SET
The test set is used ONLY here, after training and model selection are done.
Output: results/test_metrics.json, results/classification_report.txt,
        results/confusion_matrix.png, results/test_predictions.csv
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASSES, MODEL_DIR, RESULTS_DIR, SPLIT_DIR
from src.dataset import list_images
from src.engine import evaluate, plot_confusion
from src.model import build_model

ckpt = torch.load(MODEL_DIR / "best_model.pt", map_location="cpu")
model = build_model(len(CLASSES), pretrained=False)
model.load_state_dict(ckpt["state_dict"])

te_p, te_y = list_images(SPLIT_DIR / "test")
r = evaluate(model, te_p, te_y, ckpt["class_weights"])
labels = list(range(len(CLASSES)))
cm = confusion_matrix(r["y_true"], r["y_pred"], labels=labels)
report = classification_report(r["y_true"], r["y_pred"], labels=labels,
                               target_names=CLASSES, zero_division=0)

# Baseline: always predict the majority class ("hole")
majority = max(set(te_y.tolist()), key=te_y.tolist().count)
baseline_acc = (te_y == majority).mean()

print(f"Test images      : {len(te_y)}")
print(f"Accuracy         : {r['accuracy']:.3f}   (majority-class baseline {baseline_acc:.3f})")
print(f"Macro-F1         : {r['macro_f1']:.3f}")
print(f"Weighted-F1      : {r['weighted_f1']:.3f}\n")
print(report)
print("Confusion matrix (rows = true, cols = predicted):")
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
with open(RESULTS_DIR / "test_metrics.json", "w") as f:
    json.dump(dict(n_test=len(te_y), accuracy=r["accuracy"], macro_f1=r["macro_f1"],
                   weighted_f1=r["weighted_f1"], majority_baseline_accuracy=float(baseline_acc),
                   confusion_matrix=cm.tolist()), f, indent=2)
with open(RESULTS_DIR / "classification_report.txt", "w") as f:
    f.write(report)
plot_confusion(cm.tolist(), RESULTS_DIR / "confusion_matrix.png", "Test confusion matrix")

pd.DataFrame(dict(filename=[os.path.basename(p) for p in te_p],
                  true=[CLASSES[y] for y in r["y_true"]],
                  predicted=[CLASSES[y] for y in r["y_pred"]],
                  confidence=[round(max(p), 3) for p in r["probs"]])
             ).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
print(f"\nResults saved in {RESULTS_DIR}")
