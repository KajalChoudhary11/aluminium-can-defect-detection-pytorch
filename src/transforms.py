"""Image transforms. Augmentation is applied to the TRAIN set only."""
from torchvision import transforms

from config import IMG_SIZE

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics

# Augmentations that keep the defect class unchanged
AUGMENTATIONS = [
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
]

# Used by 05_augmentation_preview.py (returns a PIL image, no normalisation)
preview_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), *AUGMENTATIONS])

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    *AUGMENTATIONS,
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_tf = transforms.Compose([           # validation / test / inference
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
