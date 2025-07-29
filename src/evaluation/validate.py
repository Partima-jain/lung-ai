#!/usr/bin/env python
# src/evaluation/validate.py

import argparse
import sys

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def csv_mode(preds_csv: str, labels_csv: str):
    # 1) Load your two CSVs
    pred_df = pd.read_csv(preds_csv, dtype=str)
    lab_df  = pd.read_csv(labels_csv, dtype=str)

    # 2) Sanity-check required columns in preds
    for c in ("file","label","confidence"):  # raw preds refer to 'file'
        if c not in pred_df.columns:
            print(f"'{c}' not in predictions CSV columns {list(pred_df.columns)}")
            sys.exit(1)

    # 3) Sanity-check required columns in labels
    if "id" not in lab_df.columns or "diagnosis" not in lab_df.columns:
        print(f"need 'id' and 'diagnosis' in labels CSV columns {list(lab_df.columns)}")
        sys.exit(1)

    # 4) Rename your ground-truth column to 'true_label'
    lab_df = lab_df.rename(columns={"diagnosis":"true_label"})

    # 5) Decide merge key: slice-level vs case-level
    # If labels id values look like full paths (contain '/'), assume slice-level
    sample_ids = lab_df['id'].dropna().astype(str)
    slice_level = sample_ids.str.contains('/').any()

    if slice_level:
        # merge on the entire path
        pred_df['id'] = pred_df['file']
    else:
        # extract the case_id (first path component)
        pred_df['id'] = pred_df['file'].str.split('/', n=1).str[0]

    # 6) Merge on id
    df = pred_df.merge(lab_df, on='id', how='inner')
    if df.empty:
        print("Merge produced 0 rows – check your file paths and merge key!")
        sys.exit(1)
    print(f"Merged to {len(df):,} slice‐rows")

    # 7) Slice-level metrics
    y_true = df['true_label'].values
    y_pred = df['label'].values
    classes = sorted(np.unique(np.concatenate([y_true, y_pred])))

    print("\n=== Slice-level report ===")
    print(classification_report(
        y_true, y_pred,
        labels=classes, target_names=classes, zero_division=0
    ))
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    print("Confusion matrix (counts):")
    print(pd.DataFrame(cm, index=classes, columns=classes))

    # 8) Case-level majority vote (always use case-level labels)
    df['case_id'] = df['id'].str.split('/', n=1).str[0] if slice_level else df['id']
    case_rows = []
    for case, sub in df.groupby('case_id'):
        gt   = sub['true_label'].iloc[0]
        pred = sub['label'].mode()[0]
        case_rows.append((gt, pred))

    y_ct = [t for t, _ in case_rows]
    y_cp = [p for _, p in case_rows]

    print("\n=== Case-level report ===")
    print(classification_report(
        y_ct, y_cp,
        labels=classes, target_names=classes, zero_division=0
    ))
    cm2 = confusion_matrix(y_ct, y_cp, labels=classes)
    print("Confusion matrix (counts):")
    print(pd.DataFrame(cm2, index=classes, columns=classes))


def main():
    parser = argparse.ArgumentParser(
        description="CSV-only validation for ILD slices & cases"
    )
    parser.add_argument(
        "--preds-csv", required=True,
        help="Slice‐level predictions CSV (columns: file,label,confidence)"
    )
    parser.add_argument(
        "--labels-csv", required=True,
        help="Labels CSV: case-level (id,diagnosis) or slice-level (id,path-style,diagnosis)"
    )
    args = parser.parse_args()

    csv_mode(args.preds_csv, args.labels_csv)


if __name__ == "__main__":
    main()
