"""
Configuration constants for the Real-Time Language Filtering Service.

This module centralizes all tunable parameters and environment variables.
All values can be overridden via environment variables for deployment flexibility.

Sections:
    - Audio Configuration: Sample rate, channels, byte format
    - Model Configuration: Cache paths for neural network weights
    - Filtering Logic: EMA smoothing and hysteresis thresholds
    - VAD Configuration: Voice Activity Detection parameters
    - Streaming Settings: Window sizes and latency trade-offs
    - Minimum Duration: Debouncing for state transitions

Example:
    Override defaults via environment::

        export SMOOTHING_ALPHA=0.3
        export THRESHOLD_ON=0.7
        uv run uvicorn app.main:app
"""

import os

# =============================================================================
# Audio Configuration
# =============================================================================
# Standard sample rate for all audio processing (models expect 16kHz)
SAMPLE_RATE = 16000
# Mono audio only
CHANNELS = 1
# 16-bit PCM = 2 bytes per sample
BYTES_PER_SAMPLE = 2

# =============================================================================
# Model Configuration
# =============================================================================
# Directory for caching downloaded model weights (SpeechBrain ECAPA-TDNN, Silero VAD)
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "./app/models")

# =============================================================================
# Filtering Logic Constants
# =============================================================================
# Exponential Moving Average (EMA) smoothing factor for probability scores.
# Range: 0.0 to 1.0
#   - Lower values (e.g., 0.2): Smoother output, slower response to language changes
#   - Higher values (e.g., 0.7): More responsive, but may be choppy with noise
SMOOTHING_ALPHA = float(os.getenv("SMOOTHING_ALPHA", "0.5"))

# Schmitt Trigger / Hysteresis Thresholds
# Using two thresholds prevents rapid toggling when probability hovers near a single value.
#
#   THRESHOLD_ON (0.6): Smoothed probability must exceed this to OPEN the gate (pass audio)
#   THRESHOLD_OFF (0.45): Smoothed probability must fall below this to CLOSE the gate (mute)
#
# The gap between thresholds (hysteresis band) provides stability.
THRESHOLD_ON = float(os.getenv("THRESHOLD_ON", "0.6"))
THRESHOLD_OFF = float(os.getenv("THRESHOLD_OFF", "0.45"))

# =============================================================================
# VAD (Voice Activity Detection) Configuration
# =============================================================================
# Silero VAD probability threshold to classify a segment as "speech".
# Audio below this threshold is considered silence and skips LID inference (optimization).
VAD_SPEECH_THRESHOLD = float(os.getenv("VAD_SPEECH_THRESHOLD", "0.5"))

# Maximum samples to scan for VAD per chunk.
# Limits computation when upstream sources send large cumulative buffers.
# Default: 0.5 seconds of audio (8000 samples at 16kHz)
VAD_MAX_SAMPLES = int(os.getenv("VAD_MAX_SAMPLES", str(SAMPLE_RATE // 2)))

# =============================================================================
# Streaming Windowed Filter Settings
# =============================================================================
# Window size for the windowed streaming endpoint (/ws/windowed).
# Larger windows improve accuracy but increase latency (~window/2).
STREAM_WINDOW_SIZE_S = float(os.getenv("STREAM_WINDOW_SIZE_S", "4.0"))

# Hard threshold for windowed mode (no EMA smoothing).
# Audio is kept if target language probability exceeds this value.
STREAM_THRESHOLD = float(os.getenv("STREAM_THRESHOLD", "0.5"))

# Expected interval between incoming audio chunks (for timing calculations).
STREAM_EVERY_S = float(os.getenv("STREAM_EVERY_S", "0.5"))

# =============================================================================
# Minimum Duration Filtering (Debouncing)
# =============================================================================
# Minimum time (seconds) a state change must persist before being applied.
# Prevents rapid toggling from brief language switches or noise.
# Set to 0 to disable debouncing and apply state changes immediately.
MIN_STATE_DURATION_S = float(os.getenv("MIN_STATE_DURATION_S", "2.0"))

# =============================================================================
# Configuration Validation
# =============================================================================
assert THRESHOLD_ON > THRESHOLD_OFF, (
    "THRESHOLD_ON must be greater than THRESHOLD_OFF for hysteresis to work correctly"
)
assert MIN_STATE_DURATION_S >= 0, "MIN_STATE_DURATION_S cannot be negative"
