"""
Stream a WAV file to the inference server and print predictions.

Useful for testing the full pipeline without a physical microphone.

Usage:
    python -m demo.stream_from_file samples/test.wav
    python -m demo.stream_from_file path/to/recording.wav --sr 16000
"""

import argparse
import asyncio
import json
import sys

import numpy as np
import torchaudio
import websockets
import yaml


def _load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


async def stream_file(filepath, ws_uri, sample_rate, chunk_sec=1.0):
    """Load a WAV file and stream it to the server in real-time-sized chunks."""
    waveform, file_sr = torchaudio.load(filepath)

    if file_sr != sample_rate:
        resampler = torchaudio.transforms.Resample(file_sr, sample_rate)
        waveform = resampler(waveform)

    audio = waveform[0].numpy().astype(np.float32)
    duration = len(audio) / sample_rate
    chunk_samples = int(chunk_sec * sample_rate)

    print(f"File:        {filepath}")
    print(f"Duration:    {duration:.2f}s  ({len(audio)} samples @ {sample_rate} Hz)")
    print(f"Chunk size:  {chunk_sec}s  ({chunk_samples} samples)")
    print(f"Server:      {ws_uri}")
    print("-" * 50)

    async with websockets.connect(ws_uri) as ws:
        await ws.send(json.dumps({"output_file": "file_predictions.txt"}))

        predictions = []
        for i in range(0, len(audio), chunk_samples):
            chunk = audio[i : i + chunk_samples]
            await ws.send(chunk.tobytes())

            try:
                response = await asyncio.wait_for(ws.recv(), timeout=3.0)
                onset, label = response.split(": ")
                predictions.append((float(onset), label.strip()))
                progress = min(100, (i + chunk_samples) / len(audio) * 100)
                print(f"  [{progress:5.1f}%]  {onset}s : {label.strip()}")
            except asyncio.TimeoutError:
                pass

            await asyncio.sleep(chunk_sec * 0.5)

        # Signal end of stream
        await ws.send(bytes(0))

    print("-" * 50)
    print(f"Done. {len(predictions)} predictions received.")
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Stream a WAV file to the BS detection server")
    parser.add_argument("file", help="Path to a WAV audio file")
    parser.add_argument("--sr", type=int, default=None, help="Target sample rate (from config if omitted)")
    parser.add_argument("--port", type=int, default=None, help="Server port (from config if omitted)")
    args = parser.parse_args()

    cfg = _load_config()
    sr   = args.sr   or cfg["demo"]["sample_rate"]
    port = args.port or cfg["demo"]["ws_port"]
    uri  = f"ws://localhost:{port}/ws/audio"

    asyncio.run(stream_file(args.file, uri, sr))


if __name__ == "__main__":
    main()
