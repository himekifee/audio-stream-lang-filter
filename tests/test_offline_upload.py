import io
import wave

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def create_dummy_wav(duration_s=1.0, sr=16000):
    """Create a dummy WAV file in memory."""
    # simple sine wave or silence
    import numpy as np

    t = np.linspace(0, duration_s, int(sr * duration_s), False)
    # 440Hz sine
    sig = 0.5 * np.sin(2 * np.pi * 440 * t)
    sig_int16 = (sig * 32767).astype(np.int16)

    byte_io = io.BytesIO()
    with wave.open(byte_io, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(sig_int16.tobytes())

    byte_io.seek(0)
    return byte_io


def test_upload_endpoint():
    wav_file = create_dummy_wav(duration_s=0.5)

    with TestClient(app) as client:
        response = client.post(
            "/upload",
            files={"file": ("test.wav", wav_file, "audio/wav")},
            data={"target_lang": "en", "threshold": 0.5, "window_size_s": 1.0},
        )

        if response.status_code == 503:
            pytest.skip("Models not loaded or unavailable")

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert len(response.content) > 0
