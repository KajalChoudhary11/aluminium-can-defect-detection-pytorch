# Aluminium Can Surface Defect Detection

Classifies surface defects on aluminium cans into **4 classes: dent, hole, scratch, stain**
with an ImageNet-pretrained **ResNet-18 (PyTorch)**, and localises them with a classical
**OpenCV** segmentation pipeline.

The first prototype was built in MATLAB (`*.m` files in the repo root). The PyTorch
pipeline below is the main version.

## Dataset

100 labelled images (20 full can-surface images + 80 cropped defect tiles).

| Class   | Images |
|---------|-------:|
| hole    | 77 |
| dent    | 11 |
| scratch | 6 |
| stain   | 6 |

The dataset is heavily imbalanced (77% holes), so **macro-F1** is the main metric:
a model that always predicts "hole" gets 77% accuracy but only 0.22 macro-F1.

## Project structure

```
├── config.py                      # all paths, classes and hyperparameters
├── requirements.txt
├── raw_images/                    # original images
├── labeled_dataset/<class>/       # images sorted by class
├── src/
│   ├── dataset.py                 # image loading + PyTorch Dataset
│   ├── transforms.py              # augmentation (train only) + eval transforms
│   ├── model.py                   # ResNet-18 transfer learning + class weights
│   └── engine.py                  # training loop, early stopping, evaluation, plots
├── scripts/
│   ├── 01_verify_dataset.py       # readability, sizes, duplicate check
│   ├── 02_split_dataset.py        # stratified 70/15/15 split
│   ├── 03_preprocess_images.py    # resize, grayscale, Gaussian blur, CLAHE
│   ├── 04_segment_defects.py      # background subtraction + morphology -> masks
│   ├── 05_augmentation_preview.py # saves examples of the augmentations
│   ├── 06_train_resnet.py         # trains ResNet-18
│   ├── 07_evaluate_model.py       # test-set metrics + confusion matrix
│   ├── 08_cross_validation.py     # stratified 5-fold cross-validation
│   └── 09_predict.py              # predict on new images
└── outputs/
    ├── dataset_split/             # train / validation / test folders + manifest
    ├── processed_images/
    ├── defect_masks/
    ├── detected_defects/
    ├── augmentation_preview/
    ├── models/                    # best_model.pt (created by step 06)
    └── results/                   # reports, metrics and plots
```

## How to run

```bash
pip install -r requirements.txt

python scripts/01_verify_dataset.py
python scripts/02_split_dataset.py          # add --force to recreate the split
python scripts/03_preprocess_images.py
python scripts/04_segment_defects.py
python scripts/05_augmentation_preview.py
python scripts/06_train_resnet.py
python scripts/07_evaluate_model.py
python scripts/08_cross_validation.py
python scripts/09_predict.py outputs/dataset_split/test/hole
```

## Method

**Classical pipeline (where is the defect?)**
resize to 256×256 → grayscale → Gaussian blur (σ = 2) → CLAHE →
background estimate with a 41×41 median blur → |image − background| > 25 →
ignore 12 px border → opening + closing (radius 2) → keep regions ≥ 60 px → red contours.
Finds at least one defect region in 94 of 100 images (median 2 regions per image).

**Deep learning (what type of defect?)**
- ResNet-18 pretrained on ImageNet; stem + `layer1` frozen; new head `Dropout(0.3) → Linear(512, 4)`
- Class-weighted cross-entropy, weights = N / (K · n_c): dent 2.19, hole 0.32, scratch 4.38, stain 4.38
- Train-only on-the-fly augmentation: horizontal/vertical flip, rotation ±10°, brightness/contrast ±20%
- AdamW (backbone LR 3e-4, head LR 3e-3, weight decay 1e-4), cosine LR schedule, batch size 8
- Up to 40 epochs, early stopping on validation macro-F1 (patience 12)
- Learning rate chosen from {1e-4, 3e-4, 1e-3}: 1e-4 underfit, 1e-3 overfit

## Results

**Stratified 5-fold cross-validation (all 100 images, each tested once) — main result**

| Metric | Value |
|---|---|
| Accuracy | 73.0% ± 9.3% |
| Macro-F1 | 0.44 ± 0.14 (pooled: 0.50) |
| F1 per class | hole 0.83 · stain 0.55 · scratch 0.31 · dent 0.30 |

**Single held-out test split (15 images)**

| Metric | Value |
|---|---|
| Accuracy | 93.3% (14/15) — majority baseline 73.3% |
| Macro-F1 | 0.74 |
| Weighted-F1 | 0.90 |
| Errors | the single stain test image was predicted as hole |

The test set has only 15 images (1 scratch, 1 stain), so one prediction moves accuracy
by ~7%. Cross-validation is the more reliable estimate.

## Limitations and next steps

- Very small dataset, especially dent / scratch / stain → collect more data
- No "good can" class: every image is forced into a defect class → add a normal class
  or an anomaly-detection stage
- Classification only → move to detection/segmentation (YOLO, U-Net) for multiple defects per can
- Add Grad-CAM to check the model looks at the defect, not the background
