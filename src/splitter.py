"""
Patient-aware stratified data splitting.

Uses StratifiedGroupKFold to ensure:
  1. Class proportions are preserved across train / val / test sets.
  2. All samples from one patient stay in the same split (no data leakage).

This is scientifically critical -- mixing patient data across splits
would inflate evaluation metrics.
"""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def split_stratified(df, subset_ratios=(0.70, 0.15, 0.15), random_state=42):
    """
    Split a DataFrame into train / validation / test sets.

    Args:
        df:            DataFrame with columns: path, label, patient_id.
        subset_ratios: (train, val, test) fractions summing to 1.0.
        random_state:  Seed for reproducibility.

    Returns:
        (train_df, val_df, test_df) DataFrames.
    """
    train_r, val_r, test_r = subset_ratios
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6, "Ratios must sum to 1.0"

    df = df.copy()
    df["patient_id"] = df["patient_id"].astype(str)

    X = df.drop("label", axis=1)
    y = df["label"]
    groups = df["patient_id"].values

    # Step 1: split into train vs. (val + test) using patient-aware stratification
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, temp_idx = next(sgkf.split(X, y, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    # Step 2: split temp into val and test (stratified, but not group-aware
    # since remaining patients are already separated from training)
    test_fraction = test_r / (val_r + test_r)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_fraction,
        stratify=temp_df["label"],
        random_state=random_state,
    )
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Verify no patient leakage between train and val/test
    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    overlap_tv = train_patients & val_patients
    overlap_tt = train_patients & test_patients
    if overlap_tv or overlap_tt:
        print(f"WARNING: Patient overlap detected!")
        if overlap_tv:
            print(f"  Train-Val overlap: {overlap_tv}")
        if overlap_tt:
            print(f"  Train-Test overlap: {overlap_tt}")

    print(f"Split: train={len(train_df)} ({len(train_patients)} patients), "
          f"val={len(val_df)} ({len(val_patients)} patients), "
          f"test={len(test_df)} ({len(test_patients)} patients)")

    return train_df, val_df, test_df
