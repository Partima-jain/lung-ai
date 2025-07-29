#!/usr/bin/env python

import argparse
import random
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

import torchvision.models as models
import torchvision.transforms as T

from preprocessing.ild_25d import ILD2_5D
from preprocessing.combined_loader import load_combined_datasets

IMG_SIZE    = 224
K_SLICES    = 1
NUM_WORKERS = 0


def get_transforms(train: bool):
    tfms = [T.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        tfms += [
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            RandomIntensityShift(max_shift=0.05),
        ]
    return T.Compose(tfms)


class RandomIntensityShift:
    """Shift intensity by a small random amount in [−max_shift,+max_shift]."""
    def __init__(self, max_shift: float = 0.05):
        self.max_shift = max_shift

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        delta = (random.random() * 2 - 1) * self.max_shift
        return torch.clamp(x + delta, 0.0, 1.0)


class ILDModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        backbone.conv1 = nn.Conv2d(K_SLICES, 64,
                                   kernel_size=7, stride=2, padding=3, bias=False)
        in_feats = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head     = nn.Linear(in_feats, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def mixup_data(x, y, alpha, device):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def train(
    ild_root, ild_label_file,
    osic_root, osic_label_file,
    epochs, batch_size, lr,
    checkpoint_path, mixup_alpha=0.0
):
    # 1) Load & merge
    pairs, file_map = load_combined_datasets(
        ild_root, ild_label_file,
        osic_root, osic_label_file
    )
    print(f"Loaded {len(pairs):,} labeled slices")

    # 2) Drop any “unknown” entries
    entries = [(pi, lbl) for (pi, lbl) in pairs if lbl.strip().lower() != "unknown"]
    if not entries:
        raise RuntimeError("No labeled images after filtering 'unknown'!")

    # 3) Build class list and mapping
    classes   = sorted({lbl for _, lbl in entries})
    label2idx = {lbl: i for i, lbl in enumerate(classes)}
    print("Training on classes:", classes)

    label_map = {pi: label2idx[lbl] for pi, lbl in entries}
    targets   = [label2idx[lbl] for _, lbl in entries]

    # 4) Split train/val (stratified if possible, else random 80/20)
    if min(Counter(targets).values()) < 2:
        print("Too few samples per class—using random 80/20 split")
        random.seed(42)
        random.shuffle(entries)
        cut = int(0.8 * len(entries))
        tr_entries = entries[:cut]
        va_entries = entries[cut:]
    else:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        ti, vi = next(sss.split(entries, targets))
        tr_entries = [entries[i] for i in ti]
        va_entries = [entries[i] for i in vi]

    print(f" → {len(tr_entries)} train / {len(va_entries)} val slices")
    print("   Train dist:", Counter(label2idx[l] for _, l in tr_entries))
    print("    Val dist:", Counter(label2idx[l] for _, l in va_entries))

    # 5) Datasets & loaders
    ds_tr = ILD2_5D([pi for pi, _ in tr_entries], label_map, file_map,
                    transforms=get_transforms(True),  k=K_SLICES)
    ds_va = ILD2_5D([pi for pi, _ in va_entries], label_map, file_map,
                    transforms=get_transforms(False), k=K_SLICES)

    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True)
    loader_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)

    # 6) Model, loss, optimizer
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model   = ILDModel(num_classes=len(classes)).to(device)

    # class weights for imbalance
    train_lbls = [label_map[pi] for pi, _ in tr_entries]
    cnts       = Counter(train_lbls)
    weights    = torch.tensor([max(cnts.values())/cnts[i] for i in range(len(classes))],
                              dtype=torch.float, device=device)
    criterion  = FocalLoss(alpha=weights)
    optimizer  = optim.AdamW(model.parameters(), lr=lr)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler     = GradScaler()

    best_acc, early, patience = 0.0, 0, 7

    # 7) Training loop
    for epoch in range(1, epochs+1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0

        for imgs, lbls in loader_tr:
            x, y = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()

            if mixup_alpha > 0:
                x_m, y_a, y_b, lam = mixup_data(x, y, mixup_alpha, device)
                with autocast():
                    logits = model(x_m)
                    loss   = lam*criterion(logits, y_a) + (1-lam)*criterion(logits, y_b)
            else:
                with autocast():
                    logits = model(x)
                    loss   = criterion(logits, y)
                correct += (logits.argmax(1)==y).sum().item()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            run_loss += loss.item()*bs
            total    += bs

        scheduler.step()
        train_loss = run_loss/total
        train_acc  = correct/total if mixup_alpha==0 else float('nan')

        # 8) Validation
        model.eval()
        val_loss, val_corr = 0.0, 0
        y_true, y_pred     = [], []
        with torch.no_grad():
            for imgs, lbls in loader_va:
                x, y = imgs.to(device), lbls.to(device)
                with autocast():
                    logits = model(x)
                    loss   = criterion(logits, y)
                val_loss += loss.item()*x.size(0)
                val_corr += (logits.argmax(1)==y).sum().item()
                y_true.extend(y.cpu().tolist())
                y_pred.extend(logits.argmax(1).cpu().tolist())

        val_loss /= len(ds_va)
        val_acc   = val_corr/len(ds_va)

        print(f"Epoch {epoch:2d}  train_loss={train_loss:.4f}  "
              f"train_acc={train_acc:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
        print(classification_report(
            y_true, y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        ))

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(xticks_rotation=45)
        plt.tight_layout()
        plt.savefig(f"confusion_epoch_{epoch}.png")
        plt.close()

        # early stopping / checkpoint
        if val_acc > best_acc:
            torch.save(model.state_dict(), checkpoint_path)
            best_acc, early = val_acc, 0
        else:
            early += 1
            if early >= patience:
                print("⏹ Early stopping.")
                break

    print(f"Best val_acc={best_acc:.4f} (saved to {checkpoint_path})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Train ILD+OSIC multiclass 2.5D ResNet18 @224px"
    )
    p.add_argument("--dicom-root",      required=True, help="ILD DICOM folder")
    p.add_argument("--label-file",      required=True, help="ILD labels CSV")
    p.add_argument("--osic-root",       default=None, help="OSIC DICOM folder")
    p.add_argument("--osic-label-file", default=None, help="OSIC labels CSV")
    p.add_argument("--epochs",      type=int,   default=30,     help="Training epochs")
    p.add_argument("--batch-size",  type=int,   default=16,     help="Batch size")
    p.add_argument("--lr",          type=float, default=1e-4,   help="Learning rate")
    p.add_argument("--mixup-alpha", type=float, default=0.0,
                   help="MixUp α (0 disables)")
    p.add_argument("--checkpoint",  default="model_best.pth",
                   help="Where to save best model")
    args = p.parse_args()

    train(
        args.dicom_root,     args.label_file,
        args.osic_root,      args.osic_label_file,
        args.epochs,         args.batch_size,
        args.lr,             args.checkpoint,
        args.mixup_alpha
    )