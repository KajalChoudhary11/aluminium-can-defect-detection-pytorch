"""
STEP 8: STRATIFIED 5-FOLD CROSS-VALIDATION
With only 15 test images, one prediction moves accuracy by ~7%. CV tests
every one of the 100 images exactly once, giving a more reliable estimate.
In each fold: 4/5 of data -> (85% train, 15% validation for early stopping),
1/5 of data -> test.
Output: results/cv_results.json, results/cv_confusion_matrix.png
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import CLASSES, CV_FOLDS, LABELED_DIR, RESULTS_DIR, SEED
from src.dataset import list_images
from src.engine import evaluate, plot_confusion, set_seed, train_model

set_seed(SEED)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
paths, labels = list_images(LABELED_DIR)

skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
all_true, all_pred, folds = [], [], []

for k, (trv_idx, te_idx) in enumerate(skf.split(paths, labels), 1):
    tr_idx, va_idx = train_test_split(trv_idx, test_size=0.15,
                                      stratify=labels[trv_idx], random_state=SEED)
    model, weights, _ = train_model(paths[tr_idx], labels[tr_idx],
                                    paths[va_idx], labels[va_idx], seed=SEED, log=False)
    r = evaluate(model, paths[te_idx], labels[te_idx], weights)
    all_true += r["y_true"]; all_pred += r["y_pred"]
    folds.append(dict(fold=k, accuracy=r["accuracy"], macro_f1=r["macro_f1"]))
    print(f"fold {k}: accuracy {r['accuracy']:.3f} | macro-F1 {r['macro_f1']:.3f}")

accs = [f["accuracy"] for f in folds]
f1s = [f["macro_f1"] for f in folds]
cm = confusion_matrix(all_true, all_pred)
summary = dict(folds=folds,
               mean_accuracy=float(np.mean(accs)), std_accuracy=float(np.std(accs)),
               mean_macro_f1=float(np.mean(f1s)), std_macro_f1=float(np.std(f1s)),
               pooled_accuracy=accuracy_score(all_true, all_pred),
               pooled_macro_f1=f1_score(all_true, all_pred, average="macro"),
               pooled_confusion=cm.tolist())

print(f"\nAccuracy : {summary['mean_accuracy']:.3f} ± {summary['std_accuracy']:.3f}")
print(f"Macro-F1 : {summary['mean_macro_f1']:.3f} ± {summary['std_macro_f1']:.3f}")
print(f"Pooled over all 100 images: accuracy {summary['pooled_accuracy']:.3f}, "
      f"macro-F1 {summary['pooled_macro_f1']:.3f}\n")
print(classification_report(all_true, all_pred, target_names=CLASSES, zero_division=0))

with open(RESULTS_DIR / "cv_results.json", "w") as f:
    json.dump(summary, f, indent=2)
plot_confusion(cm.tolist(), RESULTS_DIR / "cv_confusion_matrix.png",
               f"{CV_FOLDS}-fold CV confusion matrix")
