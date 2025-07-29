#!/usr/bin/env python
import os
import csv
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
import torchxrayvision as xrv

import pydicom
from torchvision.transforms import Resize

def load_model(checkpoint: str, classes: list[str], device: str = "cpu"):
    # 1) instantiate the base DenseNet
    model = xrv.models.DenseNet(weights="densenet121-res224-chex")
    num_feats = model.classifier.in_features
    model.classifier = torch.nn.Linear(num_feats, len(classes))

    # 2) override forward to skip torchxrayvision's op_norm
    def forward_no_op(self, x):
        feats  = self.features(x)
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).view(feats.size(0), -1)
        return self.classifier(pooled)
    model.forward = forward_no_op.__get__(model, type(model))

    # 3) load checkpoint & strip any op_thresh entries
    state = torch.load(checkpoint, map_location=device)
    for k in list(state):
        if k.startswith("op_thresh"):
            state.pop(k)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    # 4) build label encoder
    le = LabelEncoder()
    le.classes_ = np.array(classes, dtype=object)
    return model, le

def predict_folder(
    dicom_dir: str,
    model: torch.nn.Module,
    le: LabelEncoder,
    device: str = "cpu"
) -> list[dict]:
    """
    Walks `dicom_dir`, reads every .dcm (recursively), normalizes, resizes
    to 224×224, and runs a forward pass.  Returns a list of dicts:
      [{"file": relative_path, "label": pred, "confidence": prob}, ...]
    """
    # collect all .dcm paths
    dicom_paths = []
    for root, _, files in os.walk(dicom_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".dcm"):
                dicom_paths.append(os.path.join(root, fn))

    transform = Resize((224, 224))
    results = []
    with torch.no_grad():
        for path in dicom_paths:
            # 1) load pixel array
            ds  = pydicom.dcmread(path)
            arr = ds.pixel_array.astype(np.float32)

            # 2) normalize to [0,1]
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)

            # 3) to torch tensor, shape [1,1,H,W]
            t   = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            t   = transform(t)           # now [1,1,224,224]
            t   = t.to(device)

            # 4) forward
            logits = model(t)
            probs  = F.softmax(logits, dim=1).cpu().numpy()[0]
            idx    = int(probs.argmax())

            # 5) record
            results.append({
                "file":       os.path.relpath(path, dicom_dir),
                "label":      le.inverse_transform([idx])[0],
                "confidence": float(probs[idx]),
            })

    return results

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run inference on a folder of DICOMs")
    p.add_argument("dicom_dir", help="Path to folder of .dcm files (or root containing them)")
    p.add_argument("-c", "--classes", nargs="+", required=True,
                   help="Class names in training order")
    p.add_argument("-k", "--checkpoint", required=True,
                   help="Path to your trained .pth model")
    p.add_argument("-o", "--out", default="predictions.csv",
                   help="Where to write predictions.csv")
    p.add_argument("-d", "--device", default="cpu",
                   help="Torch device, e.g. cpu or cuda")
    args = p.parse_args()

    # load
    model, le = load_model(
        checkpoint=args.checkpoint,
        classes=args.classes,
        device=args.device
    )

    # predict
    preds = predict_folder(
        dicom_dir=args.dicom_dir,
        model=model,
        le=le,
        device=args.device
    )

    # write CSV
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "confidence"])
        w.writeheader()
        w.writerows(preds)

    print(f"Wrote {len(preds)} rows to {args.out}")