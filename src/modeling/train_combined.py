# src/modeling/train_combined.py
"""
Train on combined ILD and OSIC datasets using a unified loader.
"""
import os
import argparse
import random
import csv
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torchvision.models as models
import torchvision.transforms as T

from preprocessing.ild_25d import ILD2_5D
from preprocessing.combined_loader import load_combined_datasets

# Constants
IMG_SIZE = 224
K_SLICES = 1
NUM_WORKERS = 0  # set to 0 if you encounter multiprocessing issues

class ILDModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        backbone.conv1 = nn.Conv2d(K_SLICES, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_feats = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Linear(in_feats, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


def get_transforms(train=True):
    if train:
        return T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(contrast=0.2)
        ])
    return T.Compose([T.Resize((IMG_SIZE, IMG_SIZE))])

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


def train(ild_root, ild_label_file, osic_root, osic_label_file, epochs, batch_size, lr, checkpoint_path, max_patients=None):
    # load both datasets
    pairs, file_map = load_combined_datasets(ild_root, ild_label_file, osic_root, osic_label_file)

    # optionally limit patients
    if max_patients:
        keep = sorted({pid for pid, _ in pairs})[:max_patients]
        pairs = [p for p in pairs if p[0][0] in keep]
        file_map = {k: v for k, v in file_map.items() if k[0] in keep]

    # filter out unknown labels
    entries = [(pair, lbl) for pair, lbl in pairs if lbl.strip().lower() != 'unknown']
    if not entries:
        raise RuntimeError("No labeled entries found after filtering.")

    # build label indices
    labels = sorted({lbl for _, lbl in entries})
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    print("Training on classes:", labels)

    label_map = {pair: idx_map[lbl] for pair, lbl in entries}
    y_all = [idx_map[lbl] for _, lbl in entries]

    # split train/val
    if min(Counter(y_all).values()) < 2:
        random.seed(42)
        random.shuffle(entries)
        cut = int(0.8 * len(entries))
        tr, va = entries[:cut], entries[cut:]
    else:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.33, random_state=42)
        tr, va = [], []
        for ti, vi in sss.split(entries, y_all):
            tr = [entries[i] for i in ti]
            va = [entries[i] for i in vi]
            break

    print(f"→ {len(tr)} train / {len(va)} val slices")
    print("Train dist:", Counter([label_map[p] for p, _ in tr]))
    print("Val dist:", Counter([label_map[p] for p, _ in va]))

    # datasets & loaders
    ds_tr = ILD2_5D([p for p, _ in tr], label_map, file_map, transforms=get_transforms(True), k=K_SLICES)
    ds_va = ILD2_5D([p for p, _ in va], label_map, file_map, transforms=get_transforms(False), k=K_SLICES)
    ld_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    ld_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ILDModel(len(labels)).to(device)
    counts = [sum(1 for _, lbl in tr if lbl == labels[i]) for i in range(len(labels))]
    alpha = torch.tensor([max(counts)/c for c in counts], dtype=torch.float).to(device)
    loss_fn = FocalLoss(alpha=alpha)
    opt = optim.AdamW(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = GradScaler()

    best_acc, hist = 0, {'epoch':[], 't_loss':[], 't_acc':[], 'v_loss':[], 'v_acc':[]}
    for e in range(1, epochs+1):
        # training
        model.train()
        tl, tc = 0, 0
        for x, y in ld_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with autocast():
                logits = model(x)
                l = loss_fn(logits, y)
            scaler.scale(l).backward()
            scaler.step(opt); scaler.update()
            tl += l.item()*x.size(0)
            tc += (logits.argmax(1)==y).sum().item()
        sched.step()

        tr_loss, tr_acc = tl/len(ds_tr), tc/len(ds_tr)
        # validation
        model.eval()
        vl, vc, y_t, y_p = 0,0,[],[]
        with torch.no_grad():
            for x, y in ld_va:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                l = loss_fn(logits, y)
                vl += l.item()*x.size(0)
                vc += (logits.argmax(1)==y).sum().item()
                y_t.extend(y.cpu().tolist()); y_p.extend(logits.argmax(1).cpu().tolist())
        va_loss, va_acc = vl/len(ds_va), vc/len(ds_va)
        hist['epoch'].append(e); hist['t_loss'].append(tr_loss); hist['t_acc'].append(tr_acc)
        hist['v_loss'].append(va_loss); hist['v_acc'].append(va_acc)

        print(f"Epoch {e}/{epochs}: t_loss={tr_loss:.4f} t_acc={tr_acc:.3f} | v_loss={va_loss:.4f} v_acc={va_acc:.3f}")
        if va_acc>best_acc:
            torch.save(model.state_dict(), checkpoint_path)
            best_acc=va_acc
            print("Saved best checkpoint.")
        if e-best_acc>=7: break
        # report
        if y_p:
            print(classification_report(y_t, y_p, target_names=labels, zero_division=0))

    print(f"Done. Best val_acc: {best_acc:.3f}")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dicom-root', required=True)
    p.add_argument('--label-file', required=True)
    p.add_argument('--osic-root', required=True)
    p.add_argument('--osic-label-file', required=True)
    p.add_argument('--epochs',    type=int, default=30)
    p.add_argument('--batch-size',type=int, default=16)
    p.add_argument('--lr',        type=float, default=1e-4)
    p.add_argument('--checkpoint',default='model_combined.pth')
    p.add_argument('--max-patients',type=int, default=None)
    args=p.parse_args()
    train(
        args.dicom_root, args.label_file,
        args.osic_root, args.osic_label_file,
        args.epochs, args.batch_size,
        args.lr, args.checkpoint,
        args.max_patients
    )