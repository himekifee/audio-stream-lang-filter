
"""
Environment configuration and constants for the Real-Time Language Filtering Service.

This module loads environment variables and defines system-wide constants such as:
- Model file paths (SpeechBrain ECAPA-TDNN, Silero VAD)
- Audio settings (Sample rate, Chunk size)
- Filtering thresholds (Hysteresis Turn-ON/OFF, Smoothing Alpha)
"""

import os

# --- Audio Configuration ---
SAMPLE_RATE = 16000
CHANNELS = 1
# Bytes per sample for 16-bit PCM
BYTES_PER_SAMPLE = 2 

# --- Model Configuration ---
# Path to local cache for models to avoid repeated downloads
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "./app/models")

# --- Filtering Logic Constants ---
# Exponential Moving Average smoothing factor (0.0 - 1.0)
# Lower = smoother/slower, Higher = responsive/choppy
# Pdf Recommendation: 0.15 - 0.2
SMOOTHING_ALPHA = float(os.getenv("SMOOTHING_ALPHA", "0.15"))

# Schmitt Trigger / Hysteresis Thresholds
# Probability required to OPEN the gate (pass audio)
THRESHOLD_ON = float(os.getenv("THRESHOLD_ON", "0.75"))
# Probability required to CLOSE the gate (mute audio)
THRESHOLD_OFF = float(os.getenv("THRESHOLD_OFF", "0.30"))

# Validation to ensure logic soundness
assert THRESHOLD_ON > THRESHOLD_OFF, "Turn-ON threshold must be higher than Turn-OFF"
