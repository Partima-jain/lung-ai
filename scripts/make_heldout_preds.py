# scripts/make_heldout_preds.py
import csv, os, io, requests, pydicom
from glob import glob

SERVICE_KEY = os.environ["SERVICE_API_KEY"]
BASE = "http://localhost:8000/predict"

# load your heldout_labels so you know which case dirs to scan
with open("data/ild/heldout_labels.csv") as f:
    reader = csv.DictReader(f)
    cases = [row["id"] for row in reader]

with open("data/ild/heldout_preds.csv", "w", newline="") as fout:
    writer = csv.writer(fout)
    writer.writerow(["id","prediction"])
    for case in cases:
        # grab the first 5 slices in that case
        files = glob(f"data/ild/heldout/{case}/**/Image_*.dcm", recursive=True)[:5]
        multipart = [("files", open(fn, "rb")) for fn in files]
        resp = requests.post(
            BASE,
            headers={"X-API-Key": SERVICE_KEY},
            files=multipart
        )
        resp.raise_for_status()
        j = resp.json()
        writer.writerow([case, j["prediction"]])