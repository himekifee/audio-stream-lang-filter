"""
Audio buffer utilities for streaming audio processing.

This module provides the AudioRingBuffer class, a memory-efficient circular buffer
optimized for real-time audio streaming applications.

Key Features:
    - O(1) append operations using bytearray slice assignment
    - Pre-allocated memory to avoid dynamic allocation during streaming
    - Direct conversion to PyTorch tensors for neural network inference
    - Automatic int16 to float32 normalization

Usage Example::

    buffer = AudioRingBuffer(capacity_bytes=64000)  # 2 seconds at 16kHz
    buffer.extend(audio_chunk)  # Add incoming audio
    tensor = buffer.get_tensor()  # Get normalized tensor for inference
"""

import numpy as np
import torch


class AudioRingBuffer:
    """
    Fixed-size circular buffer for streaming audio data.

    Stores raw PCM bytes and provides conversion to PyTorch tensors
    for neural network inference. The buffer is pre-filled with silence
    and maintains a fixed capacity, dropping oldest samples when full.

    Attributes:
        maxlen: Maximum buffer capacity in bytes.
        buffer: Pre-allocated bytearray storage.

    Example::

        # Create a 2-second buffer at 16kHz mono (16-bit)
        buf = AudioRingBuffer(capacity_bytes=16000 * 2 * 2)
        buf.extend(incoming_audio_bytes)
        tensor = buf.get_tensor()  # Shape: (1, 32000)
    """

    def __init__(self, capacity_bytes: int):
        """
        Initialize the ring buffer with a fixed capacity.

        Args:
            capacity_bytes: Maximum buffer size in bytes.
                For 16-bit PCM at 16kHz, use (seconds * 16000 * 2).
        """
        self.maxlen = capacity_bytes
        # Pre-fill with silence (zeros) to ensure buffer is always "full"
        self.buffer = bytearray(capacity_bytes)

    def extend(self, chunk: bytes) -> None:
        """
        Append new audio bytes, dropping oldest data if buffer is full.

        Uses efficient in-place slice assignment (memmove) to shift existing
        data and append new bytes without reallocating the buffer.

        Args:
            chunk: Raw PCM audio bytes to append (16-bit signed integers).
        """
        chunk_len = len(chunk)
        if chunk_len >= self.maxlen:
            # Chunk larger than buffer: keep only the most recent samples
            self.buffer[:] = chunk[-self.maxlen :]
        else:
            # Shift existing data left and append new chunk at the end
            self.buffer[:-chunk_len] = self.buffer[chunk_len:]
            self.buffer[-chunk_len:] = chunk

    def get_tensor(self) -> torch.Tensor:
        """
        Convert the entire buffer to a normalized PyTorch tensor.

        Performs int16 to float32 conversion with normalization to [-1.0, 1.0].

        Returns:
            Tensor of shape (1, N) where N = capacity_bytes / 2.
            Values are normalized float32 in range [-1.0, 1.0].
        """
        # Create a copy to ensure the tensor owns its data
        arr = np.frombuffer(bytes(self.buffer), dtype=np.int16).copy()
        # Normalize int16 range [-32768, 32767] to float32 range [-1.0, 1.0]
        tensor = torch.from_numpy(arr).float().div_(32768.0)
        return tensor.unsqueeze(0)

    def get_recent_tensor(self, num_samples: int = 512) -> torch.Tensor:
        """
        Extract the most recent N samples as a normalized tensor.

        Useful for Voice Activity Detection (VAD) which typically requires
        small fixed-size windows (e.g., 512 samples for Silero VAD).

        Args:
            num_samples: Number of audio samples to retrieve.
                Silero VAD expects 512 samples at 16kHz (32ms).

        Returns:
            Tensor of shape (1, num_samples) with normalized float32 values.
        """
        num_bytes = num_samples * 2  # 2 bytes per int16 sample
        if len(self.buffer) < num_bytes:
            b_data = bytes(self.buffer)
        else:
            b_data = bytes(self.buffer[-num_bytes:])

        arr = np.frombuffer(b_data, dtype=np.int16).copy()
        tensor = torch.from_numpy(arr).float().div_(32768.0)
        return tensor.unsqueeze(0)
