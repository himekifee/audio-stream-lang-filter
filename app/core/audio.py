
"""
Audio processing utilities for the Real-Time Language Filtering Service.

This module implements:
1. AudioRingBuffer: A circular buffer for storing audio samples using `collections.deque`.
   - Supports O(1) append/pop.
   - Handles byte-level storage and conversion to PyTorch tensors.
   - Manages floating-point normalization (int16 -> float32 [-1.0, 1.0]).

2. Helper functions for raw byte manipulation if needed.
"""

import collections
import numpy as np
import torch

class AudioRingBuffer:
    """
    A persistent ring buffer for streaming audio data.
    
    Attributes:
        maxlen (int): Maximum size of the buffer in bytes.
        buffer (bytearray): The underlying storage mechanism.
    """
    def __init__(self, capacity_bytes: int):
        self.maxlen = capacity_bytes
        # Pre-fill with silence
        self.buffer = bytearray(capacity_bytes)

    def extend(self, chunk: bytes):
        """
        Add new audio bytes to the buffer. Oldest bytes are dropped if full.
        """
        # Optimized for bytearray: slice and extend
        chunk_len = len(chunk)
        if chunk_len >= self.maxlen:
            self.buffer[:] = chunk[-self.maxlen:]
        else:
            # Shift left by chunk_len
            # In-place slice assignment is efficient in Python for bytearrays 
            # (memmove under the hood)
            self.buffer[:-chunk_len] = self.buffer[chunk_len:]
            self.buffer[-chunk_len:] = chunk

    def get_tensor(self) -> torch.Tensor:
        """
        Convert buffer to PyTorch tensor.
        Returns:
            torch.Tensor: Shape (1, N) normalized float32.
        """
        # frombuffer requires a bytes-like object; bytearray works but we need
        # to copy for torch ownership. Using .copy() ensures the array owns its data.
        arr = np.frombuffer(bytes(self.buffer), dtype=np.int16).copy()
        # In-place conversion to float and normalization
        tensor = torch.from_numpy(arr).float().div_(32768.0)
        return tensor.unsqueeze(0)

    def get_recent_tensor(self, num_samples: int = 512) -> torch.Tensor:
        """
        Get the last N samples as a tensor for VAD.
        Args:
            num_samples: Number of samples to retrieve (e.g. 512 for Silero)
        """
        num_bytes = num_samples * 2
        # Slice the bytearray - bytes() creates an immutable copy
        if len(self.buffer) < num_bytes:
            b_data = bytes(self.buffer)
        else:
            b_data = bytes(self.buffer[-num_bytes:])
        
        arr = np.frombuffer(b_data, dtype=np.int16).copy()
        tensor = torch.from_numpy(arr).float().div_(32768.0)
        return tensor.unsqueeze(0)
