"""ResNet-18 transfer-learning model and class weights."""
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from config import DROPOUT, WEIGHTS_URL

_PRETRAINED = None  # cache so k-fold CV downloads/loads weights only once


def build_model(num_classes, pretrained=True):
    global _PRETRAINED
    model = models.resnet18(weights=None)
    if pretrained:
        if _PRETRAINED is None:
            _PRETRAINED = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu")
        model.load_state_dict(_PRETRAINED)

    # Freeze the stem + first residual stage (generic edge / texture filters)
    for name, p in model.named_parameters():
        if name.startswith(("conv1", "bn1", "layer1")):
            p.requires_grad = False

    # Replace the 1000-class ImageNet head with a new head for our classes
    model.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(model.fc.in_features, num_classes))
    return model


def class_weights(labels, num_classes):
    """'Balanced' weights N / (K * n_c): mistakes on rare classes cost more."""
    counts = np.bincount(labels, minlength=num_classes)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)
