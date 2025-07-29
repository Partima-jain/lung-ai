import os
import pydicom
import torch
import torch.nn.functional as F
from collections import Counter

from modeling.train_classifier import ILDModel
from modeling.calibration    import TemperatureScaling
from preprocessing.load_dicom import load_dicom_folder
from preprocessing.ild_25d    import ILD2_5D

# 1) Paths to your saved model & scaler
CHECKPOINT = "model_ild_best_25d.pth"
SCALERFILE = "temp_scaler.pth"
ROOT       = "data/ild/lungai_shashank"

# 2) Load model + scaler
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = ILDModel(num_classes=9).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()
scaler = TemperatureScaling().to(device)
scaler.load_state_dict(torch.load(SCALERFILE, map_location=device))
scaler.eval()

# 3) Build file_map for all slices under ROOT
paths, pids, idxs = load_dicom_folder(ROOT)
file_map = { (pid,idx): path for path,pid,idx in zip(paths,pids,idxs) }

def infer_patient(pid: str):
    # collect all slice indices
    slices = sorted([idx for (p,idx) in file_map.keys() if p==pid])
    # prepare dataset
    pairs = [(pid, idx) for idx in slices]
    dummy_map = {pair: 0 for pair in pairs}  # labels not used
    ds = ILD2_5D(pairs, dummy_map, file_map, transforms=None)
    loader = torch.utils.data.DataLoader(ds, batch_size=1)

    slice_preds = []
    with torch.no_grad():
        for img, _ in loader:
            img = img.to(device)
            logits = model(img)
            logits = scaler(logits)
            probs  = F.softmax(logits, dim=1)[0]
            slice_preds.append(int(probs.argmax().item()))

    # majority vote
    vote = Counter(slice_preds).most_common(1)[0][0]
    return slice_preds, vote

if __name__=="__main__":
    # find unique patient IDs
    uids = sorted(set(pids))
    print("Found patients:", uids)

    for uid in uids:
        slices, vote = infer_patient(uid)
        print(f"\nPatient {uid}: {len(slices)} slices")
        print(" First 10 slice preds:", slices[:10], "…")
        print(" Majority vote (patient-level):", vote)
