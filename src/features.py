"""
Unified feature extraction for bowel sound classification.

Supports multiple spectrogram representations as described in Mansour et al. (2026):
  - MFCC (Mel-Frequency Cepstral Coefficients)
  - Mel spectrogram
  - Log-Mel spectrogram
  - Standard spectrogram (STFT power)
  - Original waveform (pass-through)

This module is the single source of truth for feature extraction, used by
both the training dataset (src/dataset.py) and the inference server (demo/server.py).
"""

import torch
import torchaudio.transforms as T


def extract_features(waveform, sample_rate, feature_type,
                     target_length=32000, n_fft=512, hop_length=256,
                     n_mels=64, n_mfcc=13):
    """
    Extract audio features from a waveform tensor.

    Args:
        waveform:      Tensor of shape (1, num_samples) or (num_samples,).
        sample_rate:   Sample rate in Hz.
        feature_type:  One of "mfcc", "mel", "log-mel", "spectrogram", "original".
        target_length: Desired number of samples (pad/truncate waveform first).
        n_fft:         FFT window size.
        hop_length:    Hop length for STFT.
        n_mels:        Number of Mel filter banks.
        n_mfcc:        Number of MFCC coefficients.

    Returns:
        Tensor suitable for model input. Shape depends on feature_type.
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    # Pad or truncate to target length
    if waveform.shape[1] < target_length:
        padding = target_length - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))
    else:
        waveform = waveform[:, :target_length]

    ft = feature_type.lower()

    if ft == "mfcc":
        transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": n_mels},
        )
        return transform(waveform)

    elif ft == "mel":
        transform = T.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft,
            hop_length=hop_length, n_mels=n_mels,
        )
        return transform(waveform)

    elif ft == "log-mel":
        transform = T.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft,
            hop_length=hop_length, n_mels=n_mels,
        )
        return torch.log1p(transform(waveform))

    elif ft == "spectrogram":
        transform = T.Spectrogram(n_fft=n_fft, hop_length=hop_length)
        return transform(waveform)

    elif ft == "original":
        return waveform

    else:
        raise ValueError(
            f"Unknown feature_type '{feature_type}'. "
            "Choose from: mfcc, mel, log-mel, spectrogram, original"
        )
