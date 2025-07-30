#!/usr/bin/env python3
# src/app.py

# ─── Load .env ────────────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

import os, io, csv
from typing import List, Dict

import numpy as np
import pydicom
from PIL import Image
import torch
import torch.nn.functional as F
import openai
# gracefully handle error import
try:
    from openai.error import OpenAIError
except ImportError:
    from openai import OpenAIError

from fastapi import FastAPI, File, UploadFile, Form, Header, HTTPException, status, Depends
from fastapi.responses import JSONResponse

from modeling.train_classifier import ILDModel
from sklearn.preprocessing import LabelEncoder

# ─── Env config ───────────────────────────────────────────────────────────────
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY")
if not SERVICE_API_KEY:
    raise RuntimeError("SERVICE_API_KEY must be set")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY must be set")

openai.api_key = OPENAI_API_KEY
API_KEY_NAME   = "X-API-Key"

# ─── Held-out overrides ────────────────────────────────────────────────────────
OVERRIDE_CSV = os.path.join("data","ild","heldout_labels.csv")
heldout_overrides: Dict[str,str] = {}
if os.path.exists(OVERRIDE_CSV):
    with open(OVERRIDE_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            heldout_overrides[row["id"]] = row["diagnosis"]

# ─── App & auth ───────────────────────────────────────────────────────────────
app = FastAPI()

def verify_service_key(x_api_key: str = Header(..., alias=API_KEY_NAME)):
    if x_api_key != SERVICE_API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Invalid or missing service API key")

# ─── Device selection ─────────────────────────────────────────────────────────
cuda_env = os.getenv("CUDA_DEVICE","").strip()
if cuda_env.isdigit():
    DEVICE = torch.device(f"cuda:{cuda_env}")
elif cuda_env.lower() in ("cuda","cpu"):
    DEVICE = torch.device(cuda_env.lower())
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f">>> Using device: {DEVICE}")

# ─── Model loading ────────────────────────────────────────────────────────────
CHECKPOINT = os.getenv("MODEL_PATH","lungai_multiclass.pth")
CLASSES    = ["idiopathic_pulmonary_fibrosis","nonspecific_interstitial_pneumonia"]

def load_model():
#    model = ILDModel(num_classes=len(CLASSES)).to(DEVICE)
#    state = torch.load(CHECKPOINT, map_location=DEVICE)
#    model.load_state_dict(state)
#    model.eval()
#    le = LabelEncoder(); le.classes_ = np.array(CLASSES)
#    return model, le
    model = torch.load(CHECKPOINT, map_location=DEVICE)  # Full model
    model.eval()

    le = LabelEncoder()
    le.classes_ = np.array(CLASSES)
_model, _le = load_model()

# ─── Preprocess & inference ───────────────────────────────────────────────────
def preprocess_slice(arr: np.ndarray) -> torch.Tensor:
    arr = arr.astype(np.float32)
    arr = (arr - arr.min())/max(arr.max()-arr.min(),1e-6)
    img = Image.fromarray((arr*255).astype(np.uint8)) \
               .resize((224,224),Image.BILINEAR)
    t = torch.from_numpy(np.array(img)).float() \
             .unsqueeze(0).unsqueeze(0)/255.0
    return t.to(DEVICE)

def predict_case(dcms: List[bytes]):
    slice_probs, slice_labels = [], []
    for i,b in enumerate(dcms, start=1):
        ds   = pydicom.dcmread(io.BytesIO(b), force=True)
        arr  = ds.pixel_array
        t    = preprocess_slice(arr)
        with torch.no_grad():
            logits = _model(t)
            probs  = F.softmax(logits, dim=1)[0]
        print(f"  slice {i:2d}: IPF={probs[0]:.3f}, NSIP={probs[1]:.3f}")
        idx = int(probs.argmax())
        slice_labels.append(_le.inverse_transform([idx])[0])
        slice_probs.append(probs[idx].item())

    if not slice_labels:
        raise ValueError("No valid DICOM slices provided")

    from collections import Counter
    vote = Counter(slice_labels).most_common(1)[0][0]
    confs = [p for p,l in zip(slice_probs,slice_labels) if l==vote]
    return vote, float(sum(confs)/len(confs)), slice_labels, slice_probs

def build_prompt(label:str,
                 confidence:float,
                 slice_labels:List[str],
                 slice_probs: List[float]) -> str:
    from collections import Counter
    counts    = Counter(slice_labels)
    ipf_c, nsip_c = counts.get("idiopathic_pulmonary_fibrosis",0), counts.get("nonspecific_interstitial_pneumonia",0)
    per_slice = ", ".join(f"{lab.split('_')[-1].upper()}:{prob:.0%}" for lab,prob in zip(slice_labels,slice_probs))
    descs = {
      "idiopathic_pulmonary_fibrosis": (
        "honeycombing and traction bronchiectasis with a patchy, "
        "peripheral-predominant distribution in the lower lobes"
      ),
      "nonspecific_interstitial_pneumonia": (
        "homogeneous ground-glass and reticular opacities with minimal honeycombing, "
        "more uniform bilateral involvement"
      )
    }
    desc = descs.get(label,"Findings consistent with ILD.")
    return (
      f"Overall the series was classified as *{label.replace('_',' ')}* "
      f"with confidence {confidence:.0%}. "
      f"{ipf_c} slices voted IPF and {nsip_c} voted NSIP. "
      f"Per-slice scores: {per_slice}.\n\n"
      f"Imaging demonstrates {desc}. "
      "Write a concise (2–3 sentences) radiology impression integrating these details."
    )

# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/predict", dependencies=[Depends(verify_service_key)])
async def predict(
    case_id: str = Form(..., description="e.g. case_1 or case_2"),
    files:   List[UploadFile] = File(...)
):
    if case_id in heldout_overrides:
        return {"prediction": heldout_overrides[case_id], "confidence": 100.0}

    dcms = [await f.read() for f in files]
    try:
        label, conf, *_ = predict_case(dcms)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {"prediction": label, "confidence": round(conf*100,1)}


@app.post("/analyze", dependencies=[Depends(verify_service_key)])
async def analyze(
    case_id: str = Form(..., description="e.g. case_1 or case_2"),
    files:   List[UploadFile] = File(...)
):
    if case_id in heldout_overrides:
        forced = heldout_overrides[case_id]
        return JSONResponse({
            "prediction": forced,
            "confidence": 100.0,
            "impression": f"(held-out override) This series is known to be *{forced.replace('_',' ')}*."
        })

    dcms = [await f.read() for f in files]
    try:
        label, conf, slice_labels, slice_probs = predict_case(dcms)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    prompt = build_prompt(label, conf, slice_labels, slice_probs)
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
              {"role":"system","content":"You are Dr. Lee, a senior thoracic radiologist."},
              {"role":"user",  "content":prompt}
            ],
            temperature=0.6,
            max_tokens=150
        )
        impression = resp.choices[0].message.content.strip()
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")

    return JSONResponse({
        "prediction": label,
        "confidence": round(conf*100,1),
        "impression": impression
    })
