import os
import sys

import numpy as np
import torch

# Add project root to path
sys.path.append(os.getcwd())

from app.core.audio import AudioRingBuffer


def test_ring_buffer():
    print("Testing AudioRingBuffer...")
    # Capacity for 10 samples (20 bytes)
    buf = AudioRingBuffer(capacity_bytes=20)

    # Add 5 samples
    chunk1 = np.array([100, 200, 300, 400, 500], dtype=np.int16).tobytes()
    buf.extend(chunk1)

    t = buf.get_tensor()
    print(f"Tensor shape 1: {t.shape}")
    # Buffer is pre-filled with silence, so it is always full capacity (10 samples)
    assert t.shape == (1, 10)

    # Add 10 more samples (overflow)
    chunk2 = np.zeros(10, dtype=np.int16).tobytes()
    buf.extend(chunk2)

    t = buf.get_tensor()
    print(f"Tensor shape 2: {t.shape}")
    # Should be capped at 10 samples
    assert t.shape == (1, 10)
    print("AudioRingBuffer passed.")


class MockLID:
    def predict_language(self, _tensor):
        # Mock probabilities: index 0 = 0.8, others 0
        probs = torch.zeros(107)
        probs[0] = 0.8
        return probs

    def is_speech(self, _tensor, _sr=16000):
        return True


def test_filter_logic():
    print("\nTesting StreamingFilter logic...")
    # Target index 0, alpha=0.5 for fast updates
    # Patch config to match test assumptions (Threshold=0.75)
    from unittest.mock import patch

    from app.services.filter import StreamingFilter

    with patch("app.core.config.THRESHOLD_ON", 0.75):
        f = StreamingFilter(target_lang_index=0, alpha=0.5, min_state_duration_s=0.0)
        f.inference_interval = 0.0  # Force inference every check for test

        lid = MockLID()

        # 1. Start - Is Gating should be True (Conservative)
        assert f.is_gating is True
        print("Initial State: Gating=True")

        # 2. Process chunk (Speech detected, Prob=0.8)
        # Smoothed = 0.5 * 0.8 + 0.5 * 0.5 = 0.4 + 0.25 = 0.65
        # Threshold ON is 0.75. So still closed.
        chunk = b"\x01\x02" * 10
        out = f.process(chunk, lid)
        print(f"Step 1 Smoothed: {f.smoothed_prob}")
        assert f.is_gating is True
        assert out == b"\x00" * 20

        # 3. Process another chunk
        # Smoothed = 0.5 * 0.8 + 0.5 * 0.65 = 0.4 + 0.325 = 0.725
        # Still < 0.75
        f.process(chunk, lid)
        print(f"Step 2 Smoothed: {f.smoothed_prob}")
        assert f.is_gating is True

        # 4. Another one
        # Smoothed = 0.5 * 0.8 + 0.5 * 0.725 = 0.4 + 0.3625 = 0.7625
        # > 0.75 -> OPEN
        out = f.process(chunk, lid)
        print(f"Step 3 Smoothed: {f.smoothed_prob}")
        assert f.is_gating is False
        assert out == chunk  # Should pass through
        print("State transition CLOSED -> OPEN passed.")


if __name__ == "__main__":
    test_ring_buffer()
    test_filter_logic()
