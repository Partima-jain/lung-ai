#!/usr/bin/env python3
# src/modeling/classify_and_summarize.py

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

from preprocessing.load_dicom import load_dicom_folder
from torch import nn
import torchvision.models as models

# Constants
K_SLICES = 1

# Disease summaries
disease_summaries = {
    'idiopathic_pulmonary_fibrosis': (
        "UIP is characterized by a heterogeneous, patchy, and irregular pattern with "
        "honeycombing and traction bronchiectasis, especially in the lower lobes and periphery."
    ),
    'nonspecific_interstitial_pneumonia': (
        "NSIP typically shows a more homogeneous distribution of ground-glass opacities "
        "and reticular opacities, often with traction bronchiectasis, but less honeycombing."
    )
}


def load_model(checkpoint: str, classes: list[str], device: torch.device):
    # 1) instantiate ResNet18 backbone-matching train_classifier
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    backbone.conv1 = nn.Conv2d(K_SLICES, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = backbone.fc.in_features
    backbone.fc = nn.Identity()
    model = nn.Sequential(backbone, nn.Linear(in_feats, len(classes)))

    # 2) load checkpoint
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    # 3) label encoder
    le = LabelEncoder()
    le.classes_ = np.array(classes, dtype=object)
    return model, le


def predict_folder(
    dicom_dir: str,
    model: nn.Module,
    le: LabelEncoder,
    device: torch.device
) -> list[dict]:
    """
    Predict each slice in dicom_dir; return list of {"file":...,"label":...,"confidence":...}
    """
    tensors, fnames = load_dicom_folder(dicom_dir)
    results = []

    with torch.no_grad():
        for tensor, fname in zip(tensors, fnames):
            inp = tensor.to(device)  # [1,1,H,W]
            logits = model(inp)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            idx = int(probs.argmax())
            results.append({
                'file': fname,
                'label': le.inverse_transform([idx])[0],
                'confidence': float(probs[idx])
            })
    return results


def aggregate_case(slice_preds: list[dict]) -> tuple[str, float]:
    """
    From slice-level predictions, compute case-level prediction by averaging confidences.
    Returns (predicted_label, avg_confidence).
    """
    by_label = {}
    for entry in slice_preds:
        lbl = entry['label']
        by_label.setdefault(lbl, []).append(entry['confidence'])
    avg_conf = {lbl: float(np.mean(vals)) for lbl, vals in by_label.items()}
    pred = max(avg_conf.items(), key=lambda x: x[1])[0]
    return pred, avg_conf[pred]


def main():
    p = argparse.ArgumentParser(
        description="Classify a DICOM folder as IPF vs NSIP, and generate a summary"
    )
    p.add_argument(
        "dicom_dir", help="Path to folder of .dcm files for one case (all slices)"
    )
    p.add_argument(
        "--checkpoint", required=True,
        help="Path to trained model .pth"
    )
    p.add_argument(
        "--classes", nargs=2, required=True,
        help="Two class names: idiopathic_pulmonary_fibrosis nonspecific_interstitial_pneumonia"
    )
    p.add_argument(
        "--device", default=None,
        help="Torch device (cpu or cuda)"
    )
    args = p.parse_args()

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, le = load_model(args.checkpoint, args.classes, device)
    slice_preds = predict_folder(args.dicom_dir, model, le, device)
    pred, conf = aggregate_case(slice_preds)
    summary = disease_summaries.get(pred, "")

    output = {
        'case_id': Path(args.dicom_dir).name,
        'prediction': pred,
        'confidence': conf,
        'summary': summary
    }
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
