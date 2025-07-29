#!/usr/bin/env python
import os, sys, csv

# 1) ensure src/ is on PYTHONPATH so we can import our preprocessing package:
HERE = os.path.dirname(__file__)
SRC  = os.path.abspath(os.path.join(HERE, "..", "src"))
sys.path.insert(0, SRC)

from preprocessing.combined_loader import load_combined_datasets

# input paths
ILD_DIR  = "data/ild/ILD_DB_talismanTestSuite"
ILD_CSV  = "data/ild/clinicalParameters.csv"
OSIC_DIR = "data/osic/train"
OSIC_CSV = "data/osic/train_labeled.csv"

# output path
OUT_CSV  = "data/ild/labels_ipf_nsip_full.csv"

# keep only these two diagnoses
KEEP = {"idiopathic_pulmonary_fibrosis",
        "nonspecific_interstitial_pneumonia"}

def main():
    # load everything (malformed lines in CSV are skipped internally)
    pairs, _ = load_combined_datasets(ILD_DIR, ILD_CSV, OSIC_DIR, OSIC_CSV)

    # collapse to 1 label per patient ID (last one wins)
    label_map = {}
    for (pid, _), lbl in pairs:
        l = lbl.strip().lower()
        if l in KEEP:
            label_map[pid] = l

    # write out CSV
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "diagnosis"])
        for pid, diag in sorted(label_map.items()):
            w.writerow([pid, diag])

    print(f"Wrote {len(label_map):,} patients to {OUT_CSV}")

if __name__ == "__main__":
    main()