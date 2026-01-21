import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import signal
from scipy.io import wavfile

# Ensure project root is on PYTHONPATH for `import app...`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app.services.filter as filter_mod
from app.core import config
from app.main import app

TEST_WAV_PATH = os.path.join(os.path.dirname(__file__), "test.wav")
TARGET_SAMPLE_RATE = 16000


def load_and_resample_wav(path: str) -> tuple[np.ndarray, int, float]:
    """
    Load a WAV file, resample to 16kHz if needed, and return:
      - audio_np_16k: int16 mono samples at 16kHz
      - sample_rate: 16000
      - duration_sec
    """
    sample_rate, audio = wavfile.read(path)

    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Convert to float for resampling
    if audio.dtype == np.int16:
        audio_float = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio_float = audio.astype(np.float32) / 2147483648.0
    else:
        audio_float = audio.astype(np.float32)

    if sample_rate != TARGET_SAMPLE_RATE:
        num_samples = int(len(audio_float) * TARGET_SAMPLE_RATE / sample_rate)
        audio_float = signal.resample(audio_float, num_samples)
        sample_rate = TARGET_SAMPLE_RATE

    audio_np = (audio_float * 32767).astype(np.int16)
    duration_sec = len(audio_np) / sample_rate
    return audio_np, sample_rate, duration_sec


def test_websocket_stream_filters_test_wav(monkeypatch):
    """
    End-to-end-ish check of `/ws/stream` using the real `tests/test.wav` sample.

    This verifies we are not "always muted" and that stable regions are passed/muted
    as expected (away from boundary transitions).
    """
    if not os.path.exists(TEST_WAV_PATH):
        pytest.skip(f"Test WAV file not found: {TEST_WAV_PATH}")

    # Disable minimum duration filtering for this fast-running test
    monkeypatch.setattr(config, "MIN_STATE_DURATION_S", 0.0)

    audio_np, sample_rate, duration = load_and_resample_wav(TEST_WAV_PATH)
    assert sample_rate == 16000
    assert duration >= 25
    audio_bytes = audio_np.tobytes()

    # Avoid sleeping in real-time: force inference on every chunk.
    # (Patching time.time is unsafe here because it affects the entire process.)
    monkeypatch.setattr(
        filter_mod.StreamingFilter, "should_run_inference", lambda _self: True
    )

    chunk_s = 0.5
    chunk_bytes = int(chunk_s * sample_rate * 2)  # int16 mono => 2 bytes/sample

    out = bytearray()

    with TestClient(app) as client, client.websocket_connect("/ws/stream") as websocket:
        websocket.send_json(
            {
                "target_language": "zh",
                # Use the same default as the server (and allow users to override it).
                "tolerance": config.SMOOTHING_ALPHA,
            }
        )
        ready = websocket.receive_json()
        assert ready["status"] == "ready"
        assert ready["sample_rate"] == 16000

        for i in range(0, len(audio_bytes), chunk_bytes):
            chunk = audio_bytes[i : i + chunk_bytes]
            if len(chunk) < chunk_bytes:
                chunk = chunk + b"\x00" * (chunk_bytes - len(chunk))

            websocket.send_bytes(chunk)
            out.extend(websocket.receive_bytes())

    processed = np.frombuffer(bytes(out[: len(audio_bytes)]), dtype=np.int16)

    def non_zero_ratio(start_s: float, end_s: float) -> float:
        start_idx = int(start_s * sample_rate)
        end_idx = int(end_s * sample_rate)
        segment = processed[start_idx:end_idx]
        return float(np.count_nonzero(segment)) / len(segment)

    # Stable regions away from boundaries (see `tests/test_language_switching.py`).
    assert non_zero_ratio(1.0, 4.0) > 0.9  # ZH
    assert non_zero_ratio(7.0, 11.0) < 0.1  # EN
    assert non_zero_ratio(15.0, 17.0) > 0.9  # ZH (avoid the en->zh transition)
    assert non_zero_ratio(20.5, 23.0) < 0.1  # EN (avoid the zh->en transition)
    assert non_zero_ratio(27.0, 28.0) > 0.9  # ZH (avoid the en->zh transition)
