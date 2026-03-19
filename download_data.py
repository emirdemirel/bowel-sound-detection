"""
Download the public bowel sound dataset from figshare.

Dataset: Bowel sounds signal (4 subjects from PIUS Hospital, Oldenburg)
Source:  https://doi.org/10.6084/m9.figshare.28595741.v1
Paper:   Mansour et al. (2026), PLOS ONE, DOI: 10.1371/journal.pone.0338911
"""

import os
import zipfile
import urllib.request
import yaml


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def download_dataset(url, raw_dir):
    """Download and extract the figshare dataset archive."""
    os.makedirs(raw_dir, exist_ok=True)

    # Check if data already exists
    existing = [f for f in os.listdir(raw_dir) if f.endswith((".wav", ".txt"))]
    if existing:
        print(f"Data already present in {raw_dir}/ ({len(existing)} files). Skipping download.")
        return

    zip_path = os.path.join(raw_dir, "bowel_sounds.zip")

    print(f"Downloading dataset from figshare...")
    print(f"  URL: {url}")
    print(f"  Destination: {zip_path}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb = downloaded / (1024 * 1024)
            print(f"\r  Progress: {pct:.1f}% ({mb:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, zip_path, reporthook=_progress)
    print("\n  Download complete.")

    print(f"Extracting to {raw_dir}/ ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    os.remove(zip_path)

    # Flatten: if extraction created a single subdirectory, move contents up
    subdirs = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    if len(subdirs) == 1:
        nested = os.path.join(raw_dir, subdirs[0])
        for item in os.listdir(nested):
            os.rename(os.path.join(nested, item), os.path.join(raw_dir, item))
        os.rmdir(nested)

    print("  Extraction complete.")


def summarize(raw_dir):
    """Print a summary of the downloaded data."""
    wav_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".wav"))
    txt_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".txt"))

    patient_ids = set()
    for f in wav_files:
        parts = f.replace(".wav", "").split("_")
        if len(parts) >= 2:
            patient_ids.add(parts[1])

    print(f"\nDataset summary:")
    print(f"  Audio files:      {len(wav_files)}")
    print(f"  Annotation files: {len(txt_files)}")
    print(f"  Patients:         {len(patient_ids)}")

    if wav_files:
        import librosa
        total_dur = 0.0
        for wf in wav_files:
            dur = librosa.get_duration(path=os.path.join(raw_dir, wf))
            total_dur += dur
        print(f"  Total duration:   {total_dur:.1f}s ({total_dur / 60:.1f} min)")


if __name__ == "__main__":
    config = load_config()
    url = config["data"]["figshare_url"]
    raw_dir = config["data"]["raw_dir"]

    download_dataset(url, raw_dir)
    summarize(raw_dir)
