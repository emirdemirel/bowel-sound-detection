"""
FastAPI WebSocket server for real-time bowel sound inference.

Receives audio chunks over a WebSocket connection, buffers them into
overlapping windows, extracts features, and returns predictions.

Usage:
    uvicorn demo.server:app --host 0.0.0.0 --port 8000
"""

import os
import json
import yaml
import torch
import numpy as np
from datetime import datetime
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from src.models import create_model
from src.features import extract_features

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

_config = _load_config()
_demo_cfg = _config["demo"]
_feat_cfg = _config["features"]
_model_cfg = _config["model"]

CLASS_NAMES = {0: "CRS", 1: "HS", 2: "MB", 3: "NONE", 4: "SB"}

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_model():
    model = create_model(_model_cfg["type"], num_classes=_model_cfg["num_classes"])
    ckpt_path = _demo_cfg["checkpoint_path"]

    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        print(f"Loaded checkpoint: {ckpt_path}")

        if "label_encoder_classes" in state:
            classes = state["label_encoder_classes"]
            global CLASS_NAMES
            CLASS_NAMES = {i: c for i, c in enumerate(classes)}
            print(f"Class mapping: {CLASS_NAMES}")
    else:
        print(f"WARNING: Checkpoint not found at {ckpt_path}. Using untrained model.")

    model.eval()
    return model

_model = _load_model()

# ---------------------------------------------------------------------------
# Audio stream processor
# ---------------------------------------------------------------------------

class AudioStreamProcessor:
    """
    Sliding-window audio processor for streaming inference.

    Buffers incoming audio, extracts features from 2-second windows
    with 1-second stride, and returns predictions.
    """

    def __init__(self, model, sample_rate, window_sec, step_sec, feature_cfg):
        self.model = model
        self.sample_rate = sample_rate
        self.window_size = int(window_sec * sample_rate)
        self.step_size = int(step_sec * sample_rate)
        self.feature_cfg = feature_cfg
        self.reset()

    def reset(self):
        self.buffer = torch.zeros(0)
        self.position = 0.0

    def process_chunk(self, audio_bytes):
        """
        Feed raw audio bytes into the buffer and return a prediction
        if enough data has accumulated for a full window.
        """
        if len(audio_bytes) == 0:
            return None

        # Decode bytes -> float32 tensor
        try:
            audio_np = np.frombuffer(audio_bytes, dtype=np.float32)
        except ValueError:
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        new_samples = torch.from_numpy(audio_np)
        self.buffer = torch.cat([self.buffer, new_samples])

        # Process all available complete windows
        result = None
        while self.buffer.shape[0] >= self.window_size:
            window = self.buffer[:self.window_size].unsqueeze(0)  # (1, samples)

            features = extract_features(
                window,
                sample_rate=self.sample_rate,
                feature_type=self.feature_cfg["type"],
                target_length=self.feature_cfg["target_length"],
                n_fft=self.feature_cfg["n_fft"],
                hop_length=self.feature_cfg["hop_length"],
                n_mels=self.feature_cfg["n_mels"],
                n_mfcc=self.feature_cfg["n_mfcc"],
            )

            with torch.no_grad():
                output = self.model(features.unsqueeze(0))
                _, predicted = torch.max(output, 1)

            result = {"prediction": predicted.item(), "time": self.position}
            self.position += self.step_size / self.sample_rate
            self.buffer = self.buffer[self.step_size:]

        return result

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Bowel Sound Detection Server")


@app.websocket("/ws/audio")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    try:
        # First message: configuration (JSON with output_file, or plain string)
        config_msg = await websocket.receive_text()
        try:
            client_cfg = json.loads(config_msg)
            output_file = client_cfg.get("output_file", "predictions.txt")
        except json.JSONDecodeError:
            output_file = config_msg

        processor = AudioStreamProcessor(
            model=_model,
            sample_rate=_demo_cfg["sample_rate"],
            window_sec=_demo_cfg["window_size_sec"],
            step_sec=_demo_cfg["step_size_sec"],
            feature_cfg=_feat_cfg,
        )

        with open(output_file, "w") as f:
            f.write(f"# Bowel Sound Detection -- {datetime.now():%Y-%m-%d %H:%M:%S}\n")

            while True:
                data = await websocket.receive_bytes()

                if len(data) == 0:
                    break

                result = processor.process_chunk(data)

                if result:
                    label = CLASS_NAMES.get(result["prediction"], "UNK")
                    onset = result["time"]
                    f.write(f"{onset:.2f}: {label}\n")
                    f.flush()
                    await websocket.send_text(f"{onset:.2f}: {label}")

    except WebSocketDisconnect:
        pass
