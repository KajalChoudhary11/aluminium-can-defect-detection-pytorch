"""Training loop, evaluation and plotting shared by the scripts."""
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, CLASSES, EPOCHS, HEAD_LR_FACTOR, LEARNING_RATE,
                    PATIENCE, WEIGHT_DECAY)
from src.dataset import DefectDataset
from src.model import build_model, class_weights
from src.transforms import eval_tf, train_tf


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_epoch(model, loader, criterion, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred, probs = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            y_true += y.tolist()
            y_pred += out.argmax(1).tolist()
            probs += torch.softmax(out, 1).tolist()
    return dict(loss=total_loss / len(y_true),
                accuracy=accuracy_score(y_true, y_pred),
                macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
                y_true=y_true, y_pred=y_pred, probs=probs)


def train_model(tr_p, tr_y, va_p, va_y, seed, log=True):
    model = build_model(len(CLASSES))
    weights = class_weights(tr_y, len(CLASSES))
    criterion = nn.CrossEntropyLoss(weight=weights)

    # Differential learning rates: backbone fine-tunes slowly, new head learns fast
    head = list(model.fc.parameters())
    backbone = [p for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith("fc")]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": LEARNING_RATE},
        {"params": head, "lr": LEARNING_RATE * HEAD_LR_FACTOR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(DefectDataset(tr_p, tr_y, train_tf), batch_size=BATCH_SIZE,
                           shuffle=True, generator=g)
    va_loader = DataLoader(DefectDataset(va_p, va_y, eval_tf), batch_size=32)

    history, best_f1, best_state, wait = [], -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, tr_loader, criterion, optimizer)
        va = run_epoch(model, va_loader, criterion)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr["loss"], train_acc=tr["accuracy"],
                            val_loss=va["loss"], val_acc=va["accuracy"], val_f1=va["macro_f1"]))
        if log:
            print(f"epoch {epoch:2d} | train loss {tr['loss']:.3f} acc {tr['accuracy']:.3f} | "
                  f"val loss {va['loss']:.3f} acc {va['accuracy']:.3f} "
                  f"macro-F1 {va['macro_f1']:.3f}")

        # Early stopping: keep the weights with the best validation macro-F1
        if va["macro_f1"] > best_f1:
            best_f1, wait = va["macro_f1"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                if log:
                    print(f"early stopping at epoch {epoch} "
                          f"(best val macro-F1 {best_f1:.3f})")
                break

    model.load_state_dict(best_state)
    return model, weights, history


def evaluate(model, paths, labels, weights=None):
    criterion = nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(DefectDataset(paths, labels, eval_tf), batch_size=32)
    r = run_epoch(model, loader, criterion)
    r["weighted_f1"] = f1_score(r["y_true"], r["y_pred"], average="weighted", zero_division=0)
    return r


# ---------------- Plots ----------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_history(history, path):
    plt = _plt()
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train acc")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val acc")
    ax[1].plot(ep, [h["val_f1"] for h in history], label="val macro-F1")
    ax[1].set_title("Accuracy / F1"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_confusion(cm, path, title="Confusion matrix"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
