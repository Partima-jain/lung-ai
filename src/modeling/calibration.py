#!/usr/bin/env python
# src/modeling/calibration.py

import argparse
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


def _find_col(cols, candidates, override):
    """
    Pick the first column in `cols` matching any keyword in `candidates` (case-insensitive),
    unless `override` is given, in which case we verify it's present.
    """
    if override:
        if override not in cols:
            raise KeyError(f"Override '{override}' not found in columns: {list(cols)}")
        return override
    for kw in candidates:
        for c in cols:
            if kw.lower() in c.lower():
                return c
    raise KeyError(f"Could not find any of {candidates} in columns: {list(cols)}")


def main():
    p = argparse.ArgumentParser(
        description="Calibrate raw slice-level confidence vs. correctness"
    )
    p.add_argument("--preds",       required=True,
                   help="CSV of raw preds; needs file-ID, predicted-label & score columns")
    p.add_argument("--labels",      required=True,
                   help="CSV of ground-truth; needs file-ID & true-label columns")
    p.add_argument("--file-col",    dest="file_col",       default=None,
                   help="Override the file-ID column name")
    p.add_argument("--pred-label-col", dest="pred_label_col", default=None,
                   help="Override the predicted-label column name")
    p.add_argument("--pred-score-col", dest="pred_score_col", default=None,
                   help="Override the raw-score (confidence) column name")
    p.add_argument("--true-label-col", dest="true_label_col", default=None,
                   help="Override the ground-truth label column name")
    p.add_argument("--method",      choices=["sigmoid","isotonic"],
                   default="sigmoid",
                   help="sigmoid=Platt scaling; isotonic=isotonic regression")
    p.add_argument("--output-cal",  required=True,
                   help="Where to write the fitted calibrator (joblib file)")
    args = p.parse_args()

    # 1) Load data
    single_file = (args.preds == args.labels)
    if single_file:
        df = pd.read_csv(args.preds, dtype=str)
    else:
        dfp = pd.read_csv(args.preds, dtype=str)
        dfl = pd.read_csv(args.labels, dtype=str)
        # detect file-ID in both
        file_col_p = _find_col(dfp.columns, ["file","id","slice"], args.file_col)
        file_col_l = _find_col(dfl.columns, ["file","id","slice"], args.file_col)
        df = pd.merge(
            dfp, dfl,
            left_on=file_col_p,
            right_on=file_col_l,
            how="inner"
        )
        if df.empty:
            sys.exit("No rows after merging preds & labels on file-ID")

    # 2) Auto-detect columns on merged df
    cols = df.columns
    file_col     = _find_col(cols, ["file","id","slice"], args.file_col)
    pred_label_col = _find_col(cols, ["label","pred","prediction"], args.pred_label_col)
    score_col      = _find_col(cols, ["confidence","prob","score"], args.pred_score_col)
    true_label_col = _find_col(cols, ["label_true","diagnosis","label"], args.true_label_col)

    # 3) Build arrays
    y_prob = df[score_col].astype(float).to_numpy()
    y_true = (df[pred_label_col] == df[true_label_col]).astype(int).to_numpy()

    # 4) If only one class in y_true, save identity
    if np.unique(y_true).size < 2:
        print("⚠️ Only one class in y_true; cannot fit calibrator. Saving identity.")
        joblib.dump({"method":"identity"}, args.output_cal)
        print(f"Saved identity calibrator to {args.output_cal}")
        return

    # 5) Fit requested calibrator
    if args.method == "sigmoid":
        model = LogisticRegression(solver="lbfgs", max_iter=1000)
        model.fit(y_prob.reshape(-1,1), y_true)
        dump = {"method":"sigmoid", "model":model}
    else:
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(y_prob, y_true)
        dump = {"method":"isotonic", "model":model}

    # 6) Save
    joblib.dump(dump, args.output_cal)
    print(f"Fitted {args.method} calibrator on {len(y_true)} samples; saved to {args.output_cal}")


if __name__ == "__main__":
    main()
