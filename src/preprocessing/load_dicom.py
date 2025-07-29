import os
import re
import numpy as np
import pandas as pd
import pydicom
from PIL import Image
import torch
import torch.nn.functional as F

try:
    import nibabel as nib
    _HAS_NIB = True
except ImportError:
    _HAS_NIB = False

IMG_SIZE = 512
WINDOW_MIN = -1000
WINDOW_MAX = 400

def normalize_img(hu_arr: np.ndarray) -> torch.Tensor:
    hu = np.clip(hu_arr, WINDOW_MIN, WINDOW_MAX).astype(np.float32)
    hu = (hu - WINDOW_MIN) / (WINDOW_MAX - WINDOW_MIN)
    t = torch.from_numpy(hu).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    return t.squeeze(0)

def load_dicom_folder(dicom_dir: str):
    file_map = {}
    for root, _, files in os.walk(dicom_dir):
        for fname in sorted(files):
            path = os.path.join(root, fname)
            ext = os.path.splitext(fname)[1].lower()

            hu_arr = None
            pid = None
            idx = None

            try:
                if ext in (".nii", ".nii.gz"):
                    if not _HAS_NIB:
                        raise RuntimeError("pip install nibabel for NIfTI support")
                    vol = nib.load(path).get_fdata().astype(np.float32)
                    pid = os.path.splitext(os.path.basename(path))[0].strip().upper()
                    for z in range(vol.shape[-1]):
                        file_map[(pid, z)] = vol[..., z]
                    continue

                if ext in (".dcm", ""):
                    ds = pydicom.dcmread(path)
                    raw = ds.pixel_array.astype(np.float32)
                    slope = float(getattr(ds, "RescaleSlope", 1.0))
                    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
                    hu_arr = raw * slope + intercept
                    pid = str(getattr(ds, "PatientID", ds.get("StudyID", "unknown"))).strip().upper()
                    idx = getattr(ds, "InstanceNumber", None)

                elif ext in (".tif", ".tiff"):
                    img = Image.open(path).convert("L")
                    hu_arr = np.array(img).astype(np.float32)
                    m1 = re.search(r"patient[-_]?(\d+)", fname, re.IGNORECASE)
                    pid = m1.group(1).strip().upper() if m1 else "UNKNOWN"
                    m2 = re.search(r"(\d+)(?=\.\w+$)", fname)
                    idx = int(m2.group(1)) if m2 else None

                else:
                    ds = pydicom.dcmread(path, force=True)
                    raw = ds.pixel_array.astype(np.float32)
                    slope = float(getattr(ds, "RescaleSlope", 1.0))
                    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
                    hu_arr = raw * slope + intercept
                    pid = str(getattr(ds, "PatientID", ds.get("StudyID", "unknown"))).strip().upper()
                    idx = getattr(ds, "InstanceNumber", None)

            except Exception:
                continue

            if hu_arr is None or pid is None:
                continue

            if idx is None:
                digs = re.findall(r"\d+", os.path.splitext(fname)[0])
                idx = int(digs[-1]) if digs else 0

            file_map[(pid, int(idx))] = path

    if not file_map:
        raise FileNotFoundError(f"No supported files under {dicom_dir!r}")
    return file_map

def load_dicom_with_labels(dicom_root: str, label_file: str):
    print(f"Loading slices from: {dicom_root!r}")
    file_map = load_dicom_folder(dicom_root)
    print(f"Found {len(file_map)} slices from {len({p for p, _ in file_map})} patients.")

    if label_file.lower().endswith(".csv"):
        df = pd.read_csv(label_file, dtype=str)
    else:
        df = pd.read_excel(label_file, engine="openpyxl", dtype=str)

    # Sanitize label file
    df = df.dropna(subset=[df.columns[0], df.columns[1]])
    df = df[df[df.columns[0]].str.lower().str.strip() != 'id']

    if df.empty:
        raise ValueError("Label file has no valid entries after removing empty/header rows.")

    id_col = df.columns[0]
    diag_col = df.columns[1]

    label_map = {
        str(pid).strip().upper(): str(diag).strip()
        for pid, diag in zip(df[id_col], df[diag_col])
    }

    pairs = []
    unknown = 0
    for (pid, slc) in file_map:
        lbl = label_map.get(pid, "Unknown")
        if lbl.lower() == "unknown":
            unknown += 1
        else:
            pairs.append(((pid, slc), lbl))

    print(f"Labeled {len(pairs)}/{len(file_map)} slices; {unknown} Unknown.")
    return pairs, file_map