#!/usr/bin/env python3
import argparse
import joblib
import pandas as pd

def main():
    p = argparse.ArgumentParser(
        description="Apply a fitted calibration model to raw prediction CSV"
    )
    p.add_argument("preds_csv", help="Input CSV of raw predictions (must include 'file','label','confidence')")
    p.add_argument("calib_model", help="Path to joblib file with fitted calibrator")
    p.add_argument("-o", "--out", required=True, help="Output CSV with added 'confidence_cal' column")
    args = p.parse_args()

    # 1) Load raw predictions
    df = pd.read_csv(args.preds_csv, dtype=str)
    if 'confidence' not in df.columns:
        raise KeyError("Input CSV must have a 'confidence' column")
    df['confidence'] = df['confidence'].astype(float)

    # 2) Load calibrator
    cal = joblib.load(args.calib_model)
    method = cal.get('method')
    model = cal.get('model', None)

    # 3) Apply calibration
    def calibrate(raw_score):
        if method == 'sigmoid' and model is not None:
            return model.predict_proba([[raw_score]])[0,1]
        elif method == 'isotonic' and model is not None:
            # sklearn IsotonicRegression expects 1d array
            return float(model.transform([raw_score])[0])
        else:
            # identity or unknown method
            return raw_score

    df['confidence_cal'] = df['confidence'].apply(calibrate)

    # 4) Write out
    df.to_csv(args.out, index=False)
    print(f"Wrote calibrated predictions to {args.out}")

if __name__ == "__main__":
    main()
