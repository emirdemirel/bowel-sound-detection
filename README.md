# Real-time Bowel Sound Detection

A reproducible pipeline for **bowel sound pattern classification** using deep learning, with a real-time streaming demo powered by Gradio and FastAPI.

This repository implements the methodology described in:

> Mansour Z, Uslar VN, Weyhe D, Hollosi D, Strodthoff N (2026)
> _Benchmarking machine learning for bowel sound pattern classification — From tabular features to pretrained models._
> PLoS ONE 21(1): e0338911.
> [https://doi.org/10.1371/journal.pone.0338911](https://doi.org/10.1371/journal.pone.0338911)
> (arXiv preprint: [arXiv:2502.15607](https://arxiv.org/abs/2502.15607))

---

## Problem

Bowel sound (BS) auscultation is a non-invasive technique for assessing gastrointestinal motility. Traditional auscultation is subjective and time-consuming. This project automates the detection and classification of BS patterns from audio recorded by wearable auscultation sensors, enabling continuous, data-driven GI monitoring.

The system classifies 2-second audio windows into **5 classes** — four bowel sound patterns plus a background class:

| Class | Name | Description | Typical duration |
|-------|------|-------------|-----------------|
| **SB** | Single Burst | Damped sinusoidal pulse, peak ~400 Hz. Small GI contractions. | 10–30 ms |
| **MB** | Multiple Burst | Repeated clicks with short silent gaps. Mixing food and gas. | 40–1500 ms |
| **CRS** | Continuous Random Sound | Rumbling/crepitating sound, 500–1700 Hz. Fluid pushed through intestine. | 200–4000 ms |
| **HS** | Harmonic Sound | Piping notes with clear harmonics, fundamental ~200 Hz. Stenosis or gastric activity. | 50–1500 ms |
| **NONE** | Non-BS | Background noise, silence, or non-digestive sounds. | — |

Class distribution is heavily imbalanced: SB dominates (~58% of BS events), HS is the rarest (~2.5%).

## Architecture

```
                  ┌──────────────────────────────────────────────┐
                  │                TRAINING PIPELINE              │
                  │                                              │
  figshare ──►  download_data.py  ──►  data/raw/ (.wav + .txt)  │
                                           │                     │
                                      preprocess.py              │
                                           │                     │
                                    data/segments/ + CSV         │
                                           │                     │
                                       train.py                  │
                                           │                     │
                                    checkpoints/*.pth            │
                  └──────────────────────────────────────────────┘

                  ┌──────────────────────────────────────────────┐
                  │              REAL-TIME INFERENCE              │
                  │                                              │
  Microphone ──►  demo/app.py (Gradio, port 7860)               │
                      │  audio chunks via WebSocket              │
                      ▼                                          │
                  demo/server.py (FastAPI, port 8000)            │
                      │  2s window ──► MFCC ──► ResNet50         │
                      ▼                                          │
                  prediction: "1.00: SB"                         │
                  └──────────────────────────────────────────────┘
```

## Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/<your-username>/bowel-sound-detection.git
cd bowel-sound-detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Download the public dataset (4 subjects from figshare)
python download_data.py

# 3. Preprocess: segment audio into 2s overlapping windows
python preprocess.py

# 4. Train (default: ResNet50 with MFCC features)
python train.py

# 5. Run the real-time demo
uvicorn demo.server:app --host 0.0.0.0 --port 8000   # Terminal 1
python -m demo.app                                     # Terminal 2
# Open http://localhost:7860
```

## Dataset

The dataset was recorded from 16 healthy subjects at PIUS Hospital in Oldenburg, Germany, using auscultation sensors placed at the umbilical region. Four subjects consented to make their data publicly available.

**Download:** [https://doi.org/10.6084/m9.figshare.28595741.v1](https://doi.org/10.6084/m9.figshare.28595741.v1)

The raw data consists of WAV recordings paired with tab-separated annotation files containing timestamped bowel sound events.

### Preprocessing

Following the paper's methodology, raw recordings are segmented using a **2-second sliding window with 1-second stride** (50% overlap). Each window is labeled by the **dominant pattern** — the annotated class occupying the largest fraction of the window. Windows with no annotated events are labeled `NONE`.

```bash
python preprocess.py
```

This produces `data/segments/` (individual WAV files) and `data/segments_labels.csv`.

## Training

The default configuration trains a **ResNet50** model (pretrained on ImageNet, adapted for single-channel MFCC spectrograms) with cross-entropy loss and Adam optimizer.

```bash
python train.py                        # defaults from config.yaml
python train.py --model vgg            # VGG16 instead
python train.py --model cnn-lstm       # custom CNN-LSTM
python train.py --resume checkpoint.pth  # resume training
```

Supported models: `resnet`, `vgg`, `alexnet`, `cnn-lstm`.

Data is split 70/15/15 (train/val/test) with **patient-level stratification** via `StratifiedGroupKFold` — samples from the same patient never appear in different splits, preventing data leakage.

## Real-time Demo

The demo consists of two components that run in separate terminals:

### 1. Inference Server

```bash
uvicorn demo.server:app --host 0.0.0.0 --port 8000
```

A FastAPI WebSocket server that:
- Receives raw audio bytes from clients
- Buffers audio into 2-second overlapping windows
- Extracts MFCC features and runs the trained model
- Returns `"time: label"` predictions

### 2. Gradio Client

```bash
python -m demo.app
```

A browser-based UI (http://localhost:7860) that:
- Captures microphone audio via `sounddevice`
- Streams audio chunks to the server over WebSocket
- Displays live waveform, spectrogram (0–2000 Hz), and a prediction timeline
- Color-codes predictions: **red** = bowel sound detected, **gray** = NONE

### Testing Without a Microphone

Stream a pre-recorded WAV file to the server:

```bash
python -m demo.stream_from_file samples/test.wav
```

## Project Structure

```
bowel-sound-detection/
├── README.md               # This file
├── LICENSE                  # MIT License
├── requirements.txt         # Python dependencies
├── config.yaml              # All configurable parameters
├── download_data.py         # Download dataset from figshare
├── preprocess.py            # Audio segmentation pipeline
├── train.py                 # Model training
├── src/
│   ├── models.py            # CNN-LSTM + ResNet/VGG/AlexNet factory
│   ├── dataset.py           # BowelSoundDataset + dataloaders
│   ├── features.py          # Unified feature extraction (MFCC, Mel, etc.)
│   ├── splitter.py          # Patient-aware stratified splitting
│   └── metrics.py           # Evaluation metrics (AUC, accuracy, reports)
├── demo/
│   ├── server.py            # FastAPI WebSocket inference server
│   ├── app.py               # Gradio streaming interface
│   └── stream_from_file.py  # CLI: stream a WAV file to the server
└── samples/                 # Place sample audio files here
```

## Configuration

All parameters are centralized in [`config.yaml`](config.yaml):

| Section | Key parameters |
|---------|---------------|
| `data` | figshare URL, raw/segments directories, CSV path |
| `preprocessing` | Window size (2s), stride (1s) |
| `splitting` | Train/val/test ratios (70/15/15) |
| `model` | Architecture type, number of classes |
| `features` | Feature type (MFCC), FFT params, target length |
| `training` | Learning rate, batch size, epochs, checkpoint dir |
| `demo` | Checkpoint path, server port, Gradio port |

## Citation

If you use this code in your research, please cite the original paper:

```bibtex
@article{mansour2026benchmarking,
  title     = {Benchmarking machine learning for bowel sound pattern
               classification---From tabular features to pretrained models},
  author    = {Mansour, Zaid and Uslar, Verena Nicole and Weyhe, Dirk
               and Hollosi, Dávid and Strodthoff, Nils},
  journal   = {PLoS ONE},
  volume    = {21},
  number    = {1},
  pages     = {e0338911},
  year      = {2026},
  doi       = {10.1371/journal.pone.0338911}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Author

Dr. Emir Demirel
