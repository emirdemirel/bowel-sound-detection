"""
Gradio streaming interface for real-time bowel sound detection.

Captures audio from a local microphone, streams it to the FastAPI WebSocket
inference server, and displays a live waveform, spectrogram, and prediction
timeline.

Usage:
    # First start the inference server in another terminal:
    #   uvicorn demo.server:app --host 0.0.0.0 --port 8000
    python -m demo.app
"""

import numpy as np
import sounddevice as sd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import asyncio
import websockets
import threading
import time
import queue
import json
import traceback
import yaml
import gradio as gr
from collections import deque
from scipy import signal as scipy_signal


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

_cfg = _load_config()
_demo = _cfg["demo"]

SAMPLE_RATE   = _demo["sample_rate"]
WINDOW_SEC    = _demo["window_size_sec"]
STEP_SEC      = _demo["step_size_sec"]
DISPLAY_SEC   = 10          # seconds of audio shown in the plot
BUFFER_MAX_S  = 30          # max seconds held in memory
WS_URI        = f"ws://localhost:{_demo['ws_port']}/ws/audio"
OUTPUT_FILE   = "mic_predictions.txt"


# ---------------------------------------------------------------------------
# Global streaming state
# ---------------------------------------------------------------------------

class _State:
    """Mutable singleton that holds all streaming state."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.predictions  = deque(maxlen=100)
        self.audio_buffer = np.array([], dtype=np.float32)
        self.audio_queue  = queue.Queue()
        self.streaming    = False
        self.status       = "Ready"
        self.total_preds  = 0
        self.error_count  = 0
        self.start_time   = None

_state = _State()


# ---------------------------------------------------------------------------
# Audio capture (runs in a thread)
# ---------------------------------------------------------------------------

def _audio_callback(indata, _frames, _time_info, status):
    if status:
        print(f"[audio] {status}")
    chunk = indata[:, 0].astype(np.float32)
    peak = np.max(np.abs(chunk))
    if peak > 0:
        chunk = chunk / max(peak, 1.0)
    _state.audio_queue.put(chunk)


def _audio_thread(device_id):
    try:
        info = sd.query_devices(device_id)
        _state.status = f"Streaming from: {info['name']}"
        with sd.InputStream(
            device=device_id,
            channels=1,
            samplerate=SAMPLE_RATE,
            callback=_audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1),
        ):
            while _state.streaming:
                time.sleep(0.1)
    except Exception as exc:
        _state.status = f"Audio error: {exc}"
        _state.streaming = False


# ---------------------------------------------------------------------------
# WebSocket sender (runs in a thread with its own event loop)
# ---------------------------------------------------------------------------

class _WSHandler:
    """Thin wrapper around a WebSocket connection."""

    def __init__(self, uri, output_file):
        self.uri = uri
        self.output_file = output_file
        self.ws = None

    async def connect(self):
        self.ws = await asyncio.wait_for(websockets.connect(self.uri), timeout=5)
        await self.ws.send(json.dumps({"output_file": self.output_file}))

    async def send_recv(self, audio_np):
        await self.ws.send(audio_np.tobytes())
        return await asyncio.wait_for(self.ws.recv(), timeout=2.0)

    async def close(self):
        if self.ws:
            try:
                await self.ws.send(bytes(0))
                await self.ws.close()
            except Exception:
                pass


async def _stream_loop():
    """Main coroutine: drain audio queue, send to server, collect predictions."""
    handler = _WSHandler(WS_URI, OUTPUT_FILE)
    try:
        await handler.connect()
    except Exception as exc:
        _state.status = f"Cannot connect to server: {exc}"
        _state.streaming = False
        return

    _state.start_time = time.time()
    accumulated = np.array([], dtype=np.float32)
    window_samples = int(WINDOW_SEC * SAMPLE_RATE)
    step_samples   = int(STEP_SEC * SAMPLE_RATE)

    try:
        while _state.streaming:
            # Drain the audio queue
            chunks = []
            deadline = time.time() + 0.05
            while time.time() < deadline:
                try:
                    chunks.append(_state.audio_queue.get_nowait())
                except queue.Empty:
                    await asyncio.sleep(0.01)

            if not chunks:
                await asyncio.sleep(0.05)
                continue

            new_audio = np.concatenate(chunks)
            accumulated = np.append(accumulated, new_audio)

            # Keep display buffer bounded
            _state.audio_buffer = np.append(_state.audio_buffer, new_audio)
            max_samples = BUFFER_MAX_S * SAMPLE_RATE
            if len(_state.audio_buffer) > max_samples:
                _state.audio_buffer = _state.audio_buffer[-max_samples:]

            # Send complete windows to the server
            while len(accumulated) >= window_samples:
                window = accumulated[:window_samples]
                try:
                    response = await handler.send_recv(window)
                    onset_str, label = response.split(": ")
                    actual_time = time.time() - _state.start_time
                    _state.predictions.append({
                        "time": actual_time,
                        "label": label.strip(),
                    })
                    _state.total_preds += 1
                except asyncio.TimeoutError:
                    pass
                except Exception:
                    _state.error_count += 1
                accumulated = accumulated[step_samples:]

    except Exception:
        traceback.print_exc()
    finally:
        await handler.close()
        _state.status = "Stopped"


def _ws_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(_stream_loop())
    loop.close()


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _create_plot():
    """Build a matplotlib figure with waveform, spectrogram, and prediction timeline."""
    fig, (ax_wave, ax_spec, ax_pred) = plt.subplots(
        3, 1, figsize=(12, 10), height_ratios=[2, 2, 1],
    )

    has_audio = len(_state.audio_buffer) > 0

    if has_audio:
        current_sec = len(_state.audio_buffer) / SAMPLE_RATE
        start_sec   = max(0, current_sec - DISPLAY_SEC)
        start_idx   = max(0, len(_state.audio_buffer) - DISPLAY_SEC * SAMPLE_RATE)
        display     = _state.audio_buffer[start_idx:]
        t_axis      = np.arange(len(display)) / SAMPLE_RATE + start_sec

        # --- Waveform ---
        ax_wave.plot(t_axis, display, color="#1f77b4", linewidth=0.5, alpha=0.8)
        ax_wave.set_xlim(start_sec, current_sec)
        ax_wave.set_ylim(-1.1, 1.1)

        # Overlay prediction markers
        for p in _state.predictions:
            if start_sec <= p["time"] <= current_sec:
                color = "red" if p["label"] != "NONE" else "gray"
                ax_wave.axvline(p["time"], color=color, ls="--", alpha=0.7, lw=1.5)
                ax_wave.text(
                    p["time"], 0.9, p["label"],
                    rotation=45, fontsize=8, color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
                )

        # --- Spectrogram ---
        if len(display) > 512:
            f, t, Sxx = scipy_signal.spectrogram(
                display, fs=SAMPLE_RATE, window="hann",
                nperseg=512, noverlap=256, nfft=512,
            )
            Sxx_db = 10 * np.log10(Sxx + 1e-10)
            freq_mask = f <= 2000
            ax_spec.pcolormesh(
                t + start_sec, f[freq_mask], Sxx_db[freq_mask],
                shading="gouraud", cmap="viridis",
            )
            ax_spec.set_xlim(start_sec, current_sec)
            for p in _state.predictions:
                if start_sec <= p["time"] <= current_sec:
                    c = "red" if p["label"] != "NONE" else "white"
                    ax_spec.axvline(p["time"], color=c, ls="--", alpha=0.7, lw=1)
        else:
            ax_spec.text(0.5, 0.5, "Accumulating audio...",
                         ha="center", va="center", transform=ax_spec.transAxes,
                         fontsize=12, color="gray")
    else:
        ax_wave.text(0.5, 0.5, "Waiting for audio...",
                     ha="center", va="center", transform=ax_wave.transAxes,
                     fontsize=14, color="gray")
        ax_spec.text(0.5, 0.5, "Waiting for audio...",
                     ha="center", va="center", transform=ax_spec.transAxes,
                     fontsize=12, color="gray")

    ax_wave.set_ylabel("Amplitude")
    title = "Audio Waveform"
    if _state.streaming:
        title += "  [LIVE]"
    ax_wave.set_title(title, fontweight="bold")
    ax_wave.grid(True, alpha=0.3)

    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_title("Spectrogram (0 -- 2000 Hz)", fontweight="bold")

    # --- Prediction timeline ---
    recent = list(_state.predictions)[-20:]
    if recent:
        for i, p in enumerate(recent):
            color = "red" if p["label"] != "NONE" else "lightgray"
            ax_pred.barh(0, 1, left=i, height=0.8, color=color,
                         edgecolor="black", linewidth=0.5)
            ax_pred.text(i + 0.5, 0, p["label"][:3],
                         ha="center", va="center", fontsize=7)
        ax_pred.set_xlim(0, 20)
    else:
        ax_pred.text(0.5, 0, "No predictions yet",
                     ha="center", va="center", transform=ax_pred.transAxes,
                     fontsize=11, color="gray")

    ax_pred.set_ylim(-0.5, 0.5)
    ax_pred.set_yticks([])
    ax_pred.set_xlabel("Recent predictions (newest ->)")
    ax_pred.set_title("Classification Timeline", fontweight="bold")

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------

def _get_audio_devices():
    devices = sd.query_devices()
    result = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            result.append((f"{i}: {d['name']}", i))
    return result or [("Default", -1)]


def _start(device_id):
    if _state.streaming:
        return "Already streaming", _create_plot(), gr.update(active=True)
    _state.reset()
    _state.streaming = True
    threading.Thread(target=_audio_thread, args=(int(device_id),), daemon=True).start()
    threading.Thread(target=_ws_thread, daemon=True).start()
    return "Starting...", _create_plot(), gr.update(active=True)


def _stop():
    _state.streaming = False
    time.sleep(0.3)
    summary = f"Stopped. Predictions: {_state.total_preds}"
    if _state.start_time:
        summary += f", Duration: {time.time() - _state.start_time:.1f}s"
    _state.status = summary
    return summary, _create_plot(), gr.update(active=False)


def _tick():
    return (
        _state.status,
        _create_plot(),
        _state.total_preds,
        _state.error_count,
    )


# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------

def create_interface():
    devices = _get_audio_devices()

    with gr.Blocks(title="Bowel Sound Detection", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Real-time Bowel Sound Detection\n"
            "Captures audio from your microphone and classifies bowel sound patterns "
            "(SB, MB, CRS, HS) using a trained deep-learning model served over WebSocket.\n\n"
            "**Make sure the inference server is running** "
            "(`uvicorn demo.server:app --host 0.0.0.0 --port 8000`)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                device_dd = gr.Dropdown(
                    choices=devices,
                    value=devices[0][1],
                    label="Input Device",
                )
                start_btn = gr.Button("Start Streaming", variant="primary", size="lg")
                stop_btn  = gr.Button("Stop Streaming",  variant="stop",    size="lg")
                status_tb = gr.Textbox(label="Status", value="Ready", interactive=False)
                with gr.Row():
                    n_preds = gr.Number(label="Predictions", value=0, interactive=False)
                    n_errs  = gr.Number(label="Errors",      value=0, interactive=False)

            with gr.Column(scale=3):
                plot = gr.Plot(label="Live Visualization")

        gr.Markdown(
            "### How it works\n"
            "1. Select your audio input device and click **Start Streaming**.\n"
            "2. Audio is captured in 100 ms blocks and sent to the server.\n"
            "3. The server classifies each 2-second window (1 s stride) and returns a label.\n"
            "4. **Red** markers = detected bowel sound, **gray** = NONE (background).\n"
            "5. Click **Stop Streaming** to end the session."
        )

        timer = gr.Timer(value=0.25, active=False)

        start_btn.click(
            fn=_start,
            inputs=[device_dd],
            outputs=[status_tb, plot, timer],
        )
        stop_btn.click(
            fn=_stop,
            outputs=[status_tb, plot, timer],
        )
        timer.tick(
            fn=_tick,
            outputs=[status_tb, plot, n_preds, n_errs],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 50)
    print("Bowel Sound Detection -- Gradio Client")
    print(f"  Server:      {WS_URI}")
    print(f"  Sample rate: {SAMPLE_RATE} Hz")
    print(f"  Window:      {WINDOW_SEC}s,  Stride: {STEP_SEC}s")
    print("=" * 50)

    ui = create_interface()
    ui.queue()
    ui.launch(server_name="0.0.0.0", server_port=_demo["gradio_port"])
