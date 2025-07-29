#!/usr/bin/env python
"""
K-Fold Cross-Validation with ResNet-50 & 2.5D ILD + OSIC slices
Usage example:
  python cv.py \
    --dicom-root data/ild/ILD_DB_talismanTestSuite \
    --label-file data/ild/clinicalParameters.csv \
    --osic-root data/osic/train \
    --osic-label-file data/osic/train_labeled.csv \
    --k-slices 3 \
    --mixup-alpha 0.4 \
    --epochs 20 \
    --batch-size 4 \
    --lr 1e-4 \
    --folds 5 \
    --num-workers 2 \
    --device cuda \
    --checkpoint-prefix cv_resnet50
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn

from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights

# use combined loader for ILD + OSIC
from preprocessing.combined_loader import load_combined_datasets
from preprocessing.ild_25d import ILD2_5D
from preprocessing.load_dicom import IMG_SIZE

# Defaults
DEFAULT_K_SLICES    = 3
DEFAULT_NUM_WORKERS = 2

class ILDModel(nn.Module):
    def __init__(self, num_classes: int, k_slices: int):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        backbone.conv1 = nn.Conv2d(k_slices, 64,
                                   kernel_size=7, stride=2, padding=3, bias=False)
        in_feats = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head     = nn.Linear(in_feats, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

# MixUp & CutMix utilities

def rand_bbox(W, H, lam):
    cut_rat = np.sqrt(1 - lam)
    cut_w   = int(W * cut_rat)
    cut_h   = int(H * cut_rat)
    cx      = np.random.randint(W)
    cy      = np.random.randint(H)
    x1      = np.clip(cx - cut_w//2, 0, W)
    y1      = np.clip(cy - cut_h//2, 0, H)
    x2      = np.clip(x1 + cut_w, 0, W)
    y2      = np.clip(y1 + cut_h, 0, H)
    return x1, y1, x2, y2

def mixup_data(x, y, alpha):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1-lam) * x[idx], y, y[idx], lam

def cutmix_data(x, y, alpha):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(3), x.size(2), lam)
    x[:, :, bby1:bby2, bbx1:bbx2] = x[idx, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(2) * x.size(3)))
    return x, y, y[idx], lam

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight= weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1-pt)**self.gamma) * ce).mean()


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y   = x.to(device), y.to(device)
            preds  = model(x).argmax(dim=1)
            correct+= (preds == y).sum().item()
            total  += y.size(0)
    return correct / total


def run_fold(fold, train_entries, val_entries, file_map, args):
    print(f"\n=== Fold {fold} ===")
    labels = sorted({lbl for _, lbl in train_entries + val_entries})
    label2idx = {l: i for i, l in enumerate(labels)}
    print("Classes:", labels)

    train_pairs = [p for p, _ in train_entries]
    val_pairs   = [p for p, _ in val_entries]
    label_map   = {p: label2idx[lbl] for p, lbl in train_entries + val_entries}

    y_train = [label_map[p] for p in train_pairs]
    present = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=present, y=y_train)
    w_all = np.ones(len(labels), dtype=np.float32)
    w_all[present] = cw
    sampler = WeightedRandomSampler(
        weights=[w_all[y] for y in y_train],
        num_samples=len(y_train),
        replacement=True
    )

    train_tf = T.Compose([
        T.RandomResizedCrop((IMG_SIZE, IMG_SIZE), scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.RandomAffine(0, translate=(0.1, 0.1))
    ])
    val_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE))])

    ds_tr = ILD2_5D(train_pairs, label_map, file_map, transforms=train_tf, k=args.k_slices)
    ds_va = ILD2_5D(val_pairs,   label_map, file_map, transforms=val_tf,   k=args.k_slices)

    loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler,
                           num_workers=args.num_workers, pin_memory=True)
    loader_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True)

    device = torch.device(args.device)
    model  = ILDModel(len(labels), args.k_slices).to(device)
    criterion = FocalLoss(weight=torch.from_numpy(w_all).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    total_steps = args.epochs * len(loader_tr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps,
        pct_start=0.1, anneal_strategy="cos"
    )

    best_acc = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in loader_tr:
            x, y = x.to(device), y.to(device)
            if np.random.rand() < 0.5:
                x, y_a, y_b, lam = mixup_data(x, y, args.mixup_alpha)
            else:
                x, y_a, y_b, lam = cutmix_data(x, y, args.mixup_alpha)
            optimizer.zero_grad()
            logits = model(x)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            scheduler.step()

        acc = evaluate(model, loader_va, device)
        print(f"Epoch {ep}/{args.epochs} → val_acc: {acc:.3f}")
        if acc > best_acc:
            torch.save(model.state_dict(), f"{args.checkpoint_prefix}_fold{fold}.pth")
            best_acc = acc
    print(f"Fold {fold} best val_acc: {best_acc:.3f}")


def main():
    parser = argparse.ArgumentParser("K-Fold CV w/ ResNet50 & 2.5D slices")
    parser.add_argument("--dicom-root", required=True, help="ILD DICOM folder")
    parser.add_argument("--label-file", required=True, help="ILD labels CSV")
    parser.add_argument("--osic-root", dest="osic_root", default=None, help="OSIC DICOM root")
    parser.add_argument("--osic-label-file", dest="osic_label_file", default=None, help="OSIC labels CSV")
    parser.add_argument("--k-slices", type=int, default=DEFAULT_K_SLICES, help="Contiguous slices per input")
    parser.add_argument("--mixup-alpha", type=float, default=0.4, help="MixUp/CutMix α")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per fold")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--checkpoint-prefix", required=True)
    args = parser.parse_args()

    # load combined ILD+OSIC dataset
    entries, file_map = load_combined_datasets(
        args.dicom_root, args.label_file,
        args.osic_root,  args.osic_label_file
    )
    entries = [e for e in entries if e[1].lower() != "unknown"]

    patients = [pid for ((pid,_),_) in entries]
    gkf = GroupKFold(n_splits=args.folds)
    for fold, (ti, vi) in enumerate(gkf.split(entries, groups=patients)):
        tr = [entries[i] for i in ti]
        va = [entries[i] for i in vi]
        run_fold(fold, tr, va, file_map, args)

if __name__ == "__main__":
    main()