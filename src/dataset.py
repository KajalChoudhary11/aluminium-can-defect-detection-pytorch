"""Loading image paths/labels from class folders and the PyTorch Dataset."""
import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from config import CLASSES, IMG_EXT


def list_images(root):
    """Read <root>/<class>/<image> and return (paths, integer labels)."""
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(root, cls)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(IMG_EXT):
                paths.append(os.path.join(folder, name))
                labels.append(idx)
    return np.array(paths), np.array(labels)


class DefectDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")  # grey images -> 3 channels
        return self.transform(img), int(self.labels[i])
