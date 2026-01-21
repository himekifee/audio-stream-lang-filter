#!/usr/bin/env python3
"""Stream a WAV file through the `/ws/windowed` endpoint.

Example:
  uv run python scripts/ws_windowed_client.py \
    --wav tests/test.wav \
    --target zh \
    --window 6 \
    --threshold 0.5 \
    --chunk-ms 100 \
    --stats \
    --out tests/test_ws_windowed_out.wav

This client is meant for debugging/validation. It streams fixed-size PCM s16le
chunks and (optionally) prints per-window language stats returned by the server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torchaudio
import websockets

TARGET_SR = 16000


def load_wav_int16(path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    wav, sr = torchaudio.load(str(path))

    # Mix to mono.
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # Resample.
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(wav)

    wav = wav.clamp(-1.0, 1.0)
    samples = wav.squeeze(0).cpu().numpy()
    return cast(np.ndarray, (samples * 32767.0).astype(np.int16))


async def stream_wav(args: argparse.Namespace) -> None:
    wav_path = Path(args.wav)
    if not wav_path.exists():
        raise SystemExit(f"WAV not found: {wav_path}")

    audio = load_wav_int16(wav_path)

    chunk_samples = int(args.chunk_ms * TARGET_SR / 1000.0)
    if chunk_samples <= 0:
        raise SystemExit("--chunk-ms too small")

    url = args.url

    handshake = {
        "target_language": args.target,
        "window_size_s": float(args.window),
        "threshold": float(args.threshold),
        "send_stats": bool(args.stats),
        # 0 => stats per chunk (for debugging).
        "stats_every_s": 0.0,
    }

    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps(handshake))
        ready = json.loads(await ws.recv())
        print("ready:", ready)

        out = bytearray()

        steps_per_sec = max(1, int(round(1000.0 / args.chunk_ms)))
        start_t = time.perf_counter()
        next_send_t = start_t

        for idx, i in enumerate(range(0, len(audio), chunk_samples)):
            chunk = audio[i : i + chunk_samples]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode="constant")

            await ws.send(chunk.tobytes())

            msg = await ws.recv()
            if isinstance(msg, str):
                raise RuntimeError(f"Expected bytes, got text: {msg[:80]}")
            out.extend(msg)

            stats = None
            if args.stats:
                stats_msg = await ws.recv()
                if not isinstance(stats_msg, str):
                    raise RuntimeError("Expected stats JSON message")
                stats = json.loads(stats_msg)

            if idx % steps_per_sec == 0:
                sec = i / TARGET_SR
                if stats:
                    top = stats.get("top")
                    top_p = stats.get("top_p")
                    p = stats.get("p")
                    gate = stats.get("gate")
                    print(f"{sec:6.1f}s p={p:.3f} top={top}({top_p:.3f}) gate={gate}")
                else:
                    print(f"{sec:6.1f}s streamed")

            if args.realtime:
                next_send_t += chunk_samples / TARGET_SR
                sleep_s = next_send_t - time.perf_counter()
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

    if args.out:
        out_path = Path(args.out)
        out_np = np.frombuffer(bytes(out), dtype=np.int16)
        out_tensor = torch.from_numpy(out_np.astype(np.float32) / 32768.0).unsqueeze(0)
        torchaudio.save(str(out_path), out_tensor, sample_rate=TARGET_SR)
        print("wrote:", out_path, "dur_s", len(out_np) / TARGET_SR)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://localhost:8000/ws/windowed")
    p.add_argument("--wav", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--target", default="zh")
    p.add_argument("--window", type=float, default=6.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--chunk-ms", dest="chunk_ms", type=float, default=100.0)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--stats", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(stream_wav(args))


if __name__ == "__main__":
    main()
