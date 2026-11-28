"""
STEP 9: PREDICT ON NEW IMAGES
Usage:
  python scripts/09_predict.py path/to/image.png
  python scripts/09_predict.py path/to/folder/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image

from config import CLASSES, IMG_EXT, MODEL_DIR
from src.model import build_model
from src.transforms import eval_tf

if len(sys.argv) < 2:
    sys.exit("Usage: python scripts/09_predict.py <image or folder>")

target = sys.argv[1]
files = ([os.path.join(target, f) for f in sorted(os.listdir(target))
          if f.lower().endswith(IMG_EXT)] if os.path.isdir(target) else [target])

ckpt = torch.load(MODEL_DIR / "best_model.pt", map_location="cpu")
model = build_model(len(CLASSES), pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()

with torch.no_grad():
    for f in files:
        x = eval_tf(Image.open(f).convert("RGB")).unsqueeze(0)   # add batch dimension
        probs = torch.softmax(model(x), 1)[0]
        top = int(probs.argmax())
        detail = "  ".join(f"{c}={p:.2f}" for c, p in zip(CLASSES, probs.tolist()))
        print(f"{os.path.basename(f):25s} -> {CLASSES[top]:8s} ({probs[top]:.2f}) | {detail}")
