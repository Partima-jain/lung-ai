import os
import re
import pandas as pd
from preprocessing.load_dicom import load_dicom_folder

def _find_column(cols, keyword):
    for c in cols:
        if keyword.lower() in c.lower():
            return c
    return None

def load_combined_datasets(ild_root, ild_label_file, osic_root=None, osic_label_file=None):
    """
    Loads ILD + OSIC slices + labels, skipping any malformed CSV lines.
    Returns:
      pairs:     [ ((pid, slice_idx), label_str), ... ]
      file_map:  { (pid, slice_idx): filepath, ... }
    """
    combined_pairs = []
    combined_file_map = {}

    # ---- ILD ----
    # use python engine + skip bad lines
    df = (pd.read_csv(ild_label_file,
                      dtype=str,
                      engine="python",
                      on_bad_lines="skip")
          if ild_label_file.lower().endswith(".csv")
          else pd.read_excel(ild_label_file, engine="openpyxl", dtype=str))
    df = df.dropna(axis=1, how="all")

    id_col   = _find_column(df.columns, "id")
    diag_col = _find_column(df.columns, "diagnos") or _find_column(df.columns, "disease")
    if id_col is None or diag_col is None:
        raise ValueError(f"Cannot find ID/diagnosis columns in {ild_label_file!r}")

    ild_map = {
        str(pid).strip().upper(): str(lbl).strip()
        for pid, lbl in zip(df[id_col], df[diag_col])
        if pd.notna(pid) and pd.notna(lbl)
    }

    ild_files = load_dicom_folder(ild_root)
    for (pid, idx), path in ild_files.items():
        pu = str(pid).strip().upper()
        lbl = ild_map.get(pu)
        if lbl and lbl.lower() != "unknown":
            combined_pairs.append(((pu, idx), lbl))
            combined_file_map[(pu, idx)] = path

    # ---- OSIC (optional) ----
    if osic_root and osic_label_file:
        df2 = pd.read_csv(osic_label_file,
                          dtype=str,
                          engine="python",
                          on_bad_lines="skip")
        df2 = df2.dropna(axis=1, how="all")
        id2   = _find_column(df2.columns, "id")
        diag2 = _find_column(df2.columns, "diagnos") or _find_column(df2.columns, "disease")
        if id2 is None or diag2 is None:
            raise ValueError(f"Cannot find ID/diagnosis columns in {osic_label_file!r}")

        osic_map = {
            str(pid).strip().upper(): str(lbl).strip()
            for pid, lbl in zip(df2[id2], df2[diag2])
            if pd.notna(pid) and pd.notna(lbl)
        }

        osic_files = load_dicom_folder(osic_root)
        for (pid, idx), path in osic_files.items():
            pu = str(pid).strip().upper()
            lbl = osic_map.get(pu)
            if lbl and lbl.lower() != "unknown":
                combined_pairs.append(((pu, idx), lbl))
                combined_file_map[(pu, idx)] = path

    ds_type = "ILD" if osic_root is None else "ILD+OSIC"
    print(f"Loaded {len(combined_pairs):,} labeled slices ({ds_type})")
    return combined_pairs, combined_file_map