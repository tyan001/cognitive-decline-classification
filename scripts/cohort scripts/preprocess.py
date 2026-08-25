"""
Preprocess the raw BEAM cohort export into a modeling-ready table.

Port of scripts/archive/preprocess.ipynb.

Steps:
  1. Drop participants whose PTID starts with "A".
  2. Build a combined MMSE from FL_MMSE (999/-4 treated as missing), falling
     back to NACCMMSE.
  3. Keep the feature subset, drop rows with missing values (NACCETPR exempt).
  4. Keep the earliest visit per participant.
  5. Drop visits with a p-tau217 assay CV above the QC threshold.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RENAMES = {
    "COMBINED_NE4S": "APOE4S",
    "PTAU_217_CONCNTRTN": "PTAU217",
    "COMBINED_MMSE": "MMSE",
}

FEATURES = [
    "PTID", "VISITYR", "NACCAGE", "SEX", "EDUC", "MMSE", "CDRSUM", "CDRGLOB",
    "HVLT_DR", "APOE4S", "LASSI_A_CR2", "LASSI_B_CR1", "LASSI_B_CR2",
    "PTAU217", "PTAU_217_CV", "FL_UDSD", "NACCETPR",
]

MAX_PTAU_217_CV = 0.2


def preprocess(df: pd.DataFrame, max_cv: float = MAX_PTAU_217_CV) -> pd.DataFrame:
    df = df[~df["PTID"].astype(str).str.startswith("A", na=False)].copy()

    df["COMBINED_MMSE"] = df["FL_MMSE"].replace([999, -4], np.nan)
    df["COMBINED_MMSE"] = df["COMBINED_MMSE"].fillna(df["NACCMMSE"])

    df = df.rename(columns=RENAMES)

    df = df[FEATURES].copy()
    df = df[df["MMSE"] != -1]
    df = df.dropna(subset=[c for c in df.columns if c != "NACCETPR"])

    # earliest visit per participant
    df_first = (
        df.sort_values("VISITYR")
        .drop_duplicates(subset="PTID", keep="first")
        .reset_index(drop=True)
    )

    df_first["PTID"] = df_first["PTID"].astype(int)
    df_first = df_first.sort_values("PTID")

    df_first = df_first[df_first["PTAU_217_CV"] <= max_cv]
    df_first = df_first.drop(columns=["PTAU_217_CV", "NACCETPR"])

    return df_first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "december2025.csv")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "preprocess.csv")
    parser.add_argument("--max-cv", type=float, default=MAX_PTAU_217_CV,
                        help="Maximum allowed PTAU_217_CV (default: %(default)s)")
    args = parser.parse_args()

    df = pd.read_csv(args.input, dtype={"PTID": str}, low_memory=False)
    df_first = preprocess(df, max_cv=args.max_cv)

    print(f"{len(df_first)} participants after preprocessing")
    print(df_first["FL_UDSD"].value_counts())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df_first.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
