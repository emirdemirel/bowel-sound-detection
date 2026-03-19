"""
Preprocess raw bowel sound recordings into fixed-length segments.

Follows the methodology from Mansour et al. (2026):
  - 2-second sliding window with 1-second stride (50% overlap)
  - Each window is labeled by the dominant annotated pattern
  - Windows with no bowel sound events are labeled "NONE"

Input:  data/raw/  (WAV recordings + TXT annotation files)
Output: data/segments/          (individual 2-second WAV files)
        data/segments_labels.csv (path, label, patient_id)
"""

import os
import csv
import yaml
import numpy as np
import librosa
import soundfile as sf
from collections import Counter


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_annotations(txt_path):
    """
    Parse a tab-separated annotation file.

    Expected format per line:  start_time<TAB>end_time<TAB>label
    Returns list of (start, end, label) tuples sorted by start time.
    """
    segments = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                start = float(parts[0])
                end = float(parts[1])
                label = parts[2].strip()
                segments.append((start, end, label))
    segments.sort(key=lambda x: x[0])
    return segments


def dominant_label(window_start, window_end, annotations):
    """
    Determine the dominant bowel sound pattern within a time window.

    For each annotated event overlapping the window, compute the fraction of
    the window it occupies.  The pattern with the largest total fraction wins.
    If no events overlap, return "NONE".
    """
    durations = Counter()
    window_len = window_end - window_start

    for seg_start, seg_end, label in annotations:
        overlap_start = max(window_start, seg_start)
        overlap_end = min(window_end, seg_end)
        overlap = max(0.0, overlap_end - overlap_start)
        if overlap > 0:
            durations[label] += overlap / window_len

    if not durations:
        return "NONE"
    return durations.most_common(1)[0][0]


def segment_recording(wav_path, txt_path, patient_id, rec_id,
                      output_dir, window_sec, stride_sec):
    """
    Segment one recording into overlapping windows and assign labels.

    Returns list of (output_path, label, patient_id) tuples.
    """
    audio, sr = librosa.load(wav_path, sr=None)
    duration = len(audio) / sr
    annotations = parse_annotations(txt_path)

    window_samples = int(window_sec * sr)
    stride_samples = int(stride_sec * sr)

    rows = []
    seg_idx = 0

    start_sample = 0
    while start_sample + window_samples <= len(audio):
        end_sample = start_sample + window_samples
        t_start = start_sample / sr
        t_end = end_sample / sr

        label = dominant_label(t_start, t_end, annotations)
        segment = audio[start_sample:end_sample]

        seg_idx += 1
        filename = f"{patient_id}_{rec_id}_seg{seg_idx:04d}.wav"
        out_path = os.path.join(output_dir, filename)
        sf.write(out_path, segment, sr)

        rows.append((out_path, label, patient_id))
        start_sample += stride_samples

    return rows


def run_preprocessing(config):
    raw_dir = config["data"]["raw_dir"]
    seg_dir = config["data"]["segments_dir"]
    csv_path = config["data"]["segments_csv"]
    window_sec = config["preprocessing"]["window_size_sec"]
    stride_sec = config["preprocessing"]["stride_sec"]

    os.makedirs(seg_dir, exist_ok=True)

    # Discover recording pairs: WAV + TXT with matching names
    wav_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".wav"))

    all_rows = []
    for wav_file in wav_files:
        txt_file = wav_file.replace(".wav", ".txt")
        txt_path = os.path.join(raw_dir, txt_file)
        wav_path = os.path.join(raw_dir, wav_file)

        if not os.path.exists(txt_path):
            print(f"  Skipping {wav_file} (no matching annotation file)")
            continue

        # Extract patient_id and rec_id from filename: record_{patient}_{rec}.wav
        base = wav_file.replace(".wav", "")
        parts = base.split("_")
        patient_id = parts[1] if len(parts) >= 2 else "unknown"
        rec_id = parts[2] if len(parts) >= 3 else "0"

        print(f"  Processing {wav_file} (patient={patient_id}, rec={rec_id})")
        rows = segment_recording(
            wav_path, txt_path, patient_id, rec_id,
            seg_dir, window_sec, stride_sec,
        )
        all_rows.extend(rows)

    # Write CSV manifest
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "patient_id"])
        writer.writerows(all_rows)

    # Print summary
    labels = [r[1] for r in all_rows]
    label_counts = Counter(labels)
    total = len(labels)

    print(f"\nPreprocessing complete.")
    print(f"  Total segments: {total}")
    print(f"  CSV saved to:   {csv_path}")
    print(f"\n  Class distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"    {label:6s}: {count:5d}  ({100 * count / total:.1f}%)")


if __name__ == "__main__":
    config = load_config()
    print("Segmenting audio recordings...")
    run_preprocessing(config)
