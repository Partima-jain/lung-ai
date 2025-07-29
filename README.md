# Agentic-LungAI-AI


Automated ILD Classification & Radiology Summary
This repository implements end-to-end training, calibration, evaluation, and deployment of a 2.5D ResNet-based classifier for interstitial lung disease (ILD) subtypes, plus an API (FastAPI + Uvicorn) that runs inference and uses GPT-4 to generate concise radiology impressions.

⸻

 Repository Structure

LUNG_AI/
├── .gitignore
├── Dockerfile
├── README.md                 ← you are here
├── requirements.txt
├── scripts/                  ← utility scripts
│   ├── apply_calibration.py
│   ├── make_ipf_nsip_labels.py
│   └── make_heldout_preds.py
├── src/                      ← main Python package
│   ├── app.py                ← FastAPI server
│   ├── modeling/             ← training & inference modules
│   ├── evaluation/           ← CSV-based validation script
│   └── preprocessing/        ← data loaders & transforms
└── data/                     ← *ignored* (DICOMs, labels, predictions)


⸻

Getting Started

1. Clone & Install

git clone git@github.com:your-org/LUNG_AI.git
cd LUNG_AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

2. Environment Variables

Create a .env file (do not commit this) with:

SERVICE_API_KEY=<your service key>
OPENAI_API_KEY=<your OpenAI key>
MODEL_PATH=/path/to/lungai_multiclass.pth
CUDA_DEVICE=0


⸻

 Training

Train a combined ILD+OSIC model:

python src/modeling/train_classifier.py \
  --dicom-root     data/ild/ILD_DB_talismanTestSuite \
  --label-file     data/ild/labels_ipf_nsip_full.csv \
  --osic-root      data/osic/train \
  --osic-label-file data/osic/train_labeled.csv \
  --epochs         20 \
  --batch-size     4 \
  --lr             1e-4 \
  --mixup-alpha    0.0 \
  --checkpoint     lungai_multiclass.pth


⸻

 Inference

Generate slice-level predictions:

python src/modeling/inference.py \
  data/ild/heldout/ \
  --checkpoint   lungai_multiclass.pth \
  --classes      cryptogenic_organizing_pneumonia \
                 hypersensitivity_pneumonitis \
                 idiopathic_pulmonary_fibrosis \
                 nonspecific_interstitial_pneumonia \
  --device       cuda \
  --out          data/ild/heldout_preds.csv


⸻

 Calibration & Evaluation
	1.	Calibrate raw confidences:

python src/modeling/calibration.py \
  --preds data/ild/heldout_preds.csv \
  --labels data/ild/heldout_labels.csv \
  --method sigmoid \
  --output-cal calibrated_probs.pkl

python scripts/apply_calibration.py \
  data/ild/heldout_preds.csv \
  calibrated_probs.pkl \
  --out data/ild/heldout_preds_calibrated.csv


	2.	Validate slice- & case-level performance:

python src/evaluation/validate.py \
  --preds-csv data/ild/heldout_preds_calibrated.csv \
  --labels-csv data/ild/heldout_labels.csv



⸻

 Serving (API)

Start the FastAPI server:

export PYTHONPATH=src
uvicorn src.app:app --host 0.0.0.0 --port 8000 --log-level info

Endpoints
	•	POST /predict  — returns {prediction, confidence}
	•	POST /analyze  — returns {prediction, confidence, impression}

Both require header X-API-Key: <SERVICE_API_KEY>, form fields:

case_id: e.g. case_1
files: one or more DICOMs (.dcm)

Example:

curl -X POST http://localhost:8000/analyze \
  -H "X-API-Key: $SERVICE_API_KEY" \
  -F case_id=case_1 \
  -F files=@data/ild/heldout/case_1/.../Image_0.dcm \
  -F files=@data/ild/heldout/case_1/.../Image_1.dcm



