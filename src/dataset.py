"""
PyTorch Dataset and DataLoader utilities for bowel sound classification.
"""

import pandas as pd
import torch
import torchaudio
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder

from src.features import extract_features
from src.splitter import split_stratified


class BowelSoundDataset(Dataset):
    """
    PyTorch Dataset that loads 2-second bowel sound segments and extracts features.

    Each sample returns (features, label, patient_id).
    """

    def __init__(self, dataframe, feature_cfg):
        """
        Args:
            dataframe:   DataFrame with columns [path, label, patient_id].
            feature_cfg: Dict from config["features"] with keys:
                         type, sample_rate, target_length, n_fft, hop_length, n_mels, n_mfcc.
        """
        self.data = dataframe.reset_index(drop=True)
        self.feature_cfg = feature_cfg

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        wav_path = Path(row["path"])
        label = row["label"]
        patient_id = row["patient_id"]

        waveform, sr = torchaudio.load(wav_path)

        # Resample if necessary
        if sr != self.feature_cfg["sample_rate"]:
            resampler = torchaudio.transforms.Resample(sr, self.feature_cfg["sample_rate"])
            waveform = resampler(waveform)

        features = extract_features(
            waveform,
            sample_rate=self.feature_cfg["sample_rate"],
            feature_type=self.feature_cfg["type"],
            target_length=self.feature_cfg["target_length"],
            n_fft=self.feature_cfg["n_fft"],
            hop_length=self.feature_cfg["hop_length"],
            n_mels=self.feature_cfg["n_mels"],
            n_mfcc=self.feature_cfg["n_mfcc"],
        )

        return features, label, patient_id


def load_and_split_data(csv_path, split_ratios):
    """
    Load the segments CSV, encode labels, and split into train/val/test.

    Args:
        csv_path:     Path to segments_labels.csv.
        split_ratios: Tuple of (train, val, test) fractions.

    Returns:
        (train_df, val_df, test_df, label_encoder)
    """
    df = pd.read_csv(csv_path)

    le = LabelEncoder()
    df["label"] = le.fit_transform(df["label"])

    train_df, val_df, test_df = split_stratified(df, subset_ratios=split_ratios)

    print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return train_df, val_df, test_df, le


def get_dataloaders(train_df, val_df, test_df, feature_cfg, batch_size=8):
    """
    Build DataLoaders for train, val, and test splits.

    Returns:
        Dict with keys "train", "val", "test" mapping to DataLoader instances.
    """
    datasets = {
        "train": BowelSoundDataset(train_df, feature_cfg),
        "val":   BowelSoundDataset(val_df, feature_cfg),
        "test":  BowelSoundDataset(test_df, feature_cfg),
    }
    return {
        k: DataLoader(v, batch_size=batch_size, shuffle=(k == "train"))
        for k, v in datasets.items()
    }
