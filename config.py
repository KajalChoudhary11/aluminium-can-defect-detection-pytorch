"""
Central configuration: paths, classes and hyperparameters.
Every script imports from here, so a value is changed in one place only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------- Classes ----------------
CLASSES = ["dent", "hole", "scratch", "stain"]
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# ---------------- Input data ----------------
RAW_DIR = ROOT / "raw_images"            # 100 original images
LABELED_DIR = ROOT / "labeled_dataset"   # same images, one folder per class

# ---------------- Generated outputs ----------------
OUT_DIR = ROOT / "outputs"
SPLIT_DIR = OUT_DIR / "dataset_split"            # 02: train / validation / test folders
PROCESSED_DIR = OUT_DIR / "processed_images"     # 03: blur + CLAHE images
MASK_DIR = OUT_DIR / "defect_masks"              # 04: binary defect masks
DETECTED_DIR = OUT_DIR / "detected_defects"      # 04: defect outlines drawn in red
AUG_PREVIEW_DIR = OUT_DIR / "augmentation_preview"  # 05: what augmentation does
MODEL_DIR = OUT_DIR / "models"                   # 06: trained weights
RESULTS_DIR = OUT_DIR / "results"                # reports, metrics, plots

# ---------------- Split ----------------
SEED = 42
VAL_TEST_FRACTION = 0.30   # 70% train, 30% held out ...
TEST_OF_HELD_OUT = 0.50    # ... split equally into 15% validation and 15% test

# ---------------- Classical preprocessing / segmentation ----------------
PREPROCESS_SIZE = 256
GAUSSIAN_SIGMA = 2
CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)
BG_KERNEL = 41             # median-blur size used to estimate the clean background (odd)
DIFF_THRESH = 25           # grey-level difference from background that counts as defect
BORDER_MARGIN = 12         # pixels ignored at the image edge (tile borders / frame)
MIN_DEFECT_AREA = 60       # pixels; smaller blobs are treated as noise
MORPH_RADIUS = 2

# ---------------- Model / training ----------------
IMG_SIZE = 224
BATCH_SIZE = 8
LEARNING_RATE = 3e-4       # chosen from {1e-4, 3e-4, 1e-3}
HEAD_LR_FACTOR = 10        # new classifier head learns 10x faster
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
EPOCHS = 40
PATIENCE = 12              # early stopping on validation macro-F1
CV_FOLDS = 5

# ImageNet-pretrained ResNet-18 weights (timm, hosted on GitHub releases)
WEIGHTS_URL = ("https://github.com/huggingface/pytorch-image-models/releases/"
               "download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")
