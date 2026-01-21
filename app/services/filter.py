"""
Stateful streaming filters for real-time language-based audio gating.

This module provides two filter implementations for different latency/accuracy trade-offs:

Classes:
    StreamingFilter: Low-latency filter with EMA smoothing and hysteresis.
        - Best for: Real-time applications requiring <500ms latency
        - Uses VAD to skip inference on silence
        - Applies EMA smoothing to prevent choppy output
        - Hysteresis prevents rapid state toggling

    WindowedStreamingFilter: High-accuracy filter with intentional delay.
        - Best for: Applications where accuracy > latency (video dubbing, transcription)
        - Uses fixed-size sliding windows
        - Applies hard threshold without smoothing
        - Latency equals window_size / 2

Key Concepts:
    - **Gating**: When is_gating=True, audio is muted (replaced with silence).
                  When is_gating=False, audio passes through unchanged.
    - **EMA Smoothing**: Exponential Moving Average prevents rapid probability changes
                         from causing choppy audio output.
    - **Hysteresis**: Using separate THRESHOLD_ON and THRESHOLD_OFF values prevents
                      oscillation when probability hovers near a single threshold.
    - **Minimum Duration**: State changes must persist for min_state_duration_s
                            before being applied, filtering out brief blips.
"""

import time

from app.core import config
from app.core.audio import AudioRingBuffer


class StreamingFilter:
    """
    Low-latency stateful filter for real-time audio streaming.

    Processes audio in chunks and decides whether to pass or mute each chunk
    based on language identification probability. Uses EMA smoothing and
    hysteresis for stable output.

    Processing Pipeline:
        1. Buffer incoming audio
        2. Check VAD (skip LID if silence)
        3. Run LID inference every 200ms
        4. Apply EMA smoothing to probability
        5. Apply hysteresis threshold logic
        6. Gate audio based on current state

    Attributes:
        smoothed_prob: Current EMA-smoothed probability of target language.
        is_gating: True if currently muting audio, False if passing.
        last_is_speech: Whether last processed chunk contained speech.
    """

    def __init__(
        self,
        target_lang_index: int,
        alpha: float = config.SMOOTHING_ALPHA,
        min_state_duration_s: float | None = None,
    ):
        """
        Initialize the streaming filter.

        Args:
            target_lang_index: Model index for the language to preserve.
                Obtain via LanguageIdentifier.get_language_index().
            alpha: EMA smoothing factor (0.0-1.0).
                Higher = more responsive but potentially choppy.
            min_state_duration_s: Debounce time for state changes.
                State must persist this long before being applied.
        """
        # Audio buffer holds 2 seconds of context (32000 samples × 2 bytes)
        self.buffer = AudioRingBuffer(capacity_bytes=64000)
        self.target_idx = target_lang_index
        self.alpha = alpha
        self.min_state_duration_s = (
            min_state_duration_s
            if min_state_duration_s is not None
            else config.MIN_STATE_DURATION_S
        )

        # Filter state
        self.smoothed_prob = 0.5  # Start neutral
        self.is_gating = True  # Start muted (conservative approach)
        self.last_is_speech = False
        self.last_inference_time = 0.0
        self.inference_interval = 0.2  # Run LID every 200ms

        # Debouncing state for minimum duration filtering
        self._pending_gating_state: bool | None = None
        self._pending_state_start_time: float = 0.0

    def process(self, chunk_bytes: bytes, lid_engine) -> bytes:
        """
        Process an audio chunk and return filtered output.

        This is the main entry point called for each incoming audio chunk.
        Updates internal state and returns either the original audio or silence.

        Args:
            chunk_bytes: Raw PCM s16le audio data.
            lid_engine: LanguageIdentifier instance for inference.

        Returns:
            Original audio bytes if target language detected (is_gating=False),
            or silence bytes of same length if muted (is_gating=True).
        """
        self.buffer.extend(chunk_bytes)

        # Run inference periodically (every 200ms)
        if self.should_run_inference():
            # Get full context
            context_tensor = self.buffer.get_tensor()

            # 1. VAD Check (Optimization)
            # Streams can arrive in variable chunk sizes (Gradio vs. WebSocket), so scan a
            # short recent window rather than only the last 32ms.
            buffer_capacity_samples = self.buffer.maxlen // 2
            recent_samples = max(
                512,
                min(
                    len(chunk_bytes) // 2,
                    config.VAD_MAX_SAMPLES,
                    buffer_capacity_samples,
                ),
            )
            vad_tensor = self.buffer.get_recent_tensor(recent_samples)
            is_speech = lid_engine.is_speech(vad_tensor)
            self.last_is_speech = is_speech

            if is_speech:
                probs = lid_engine.predict_language(context_tensor)
                current_prob = probs[self.target_idx].item()

                # 2. Smoothing (EMA)
                self.smoothed_prob = (self.alpha * current_prob) + (
                    (1 - self.alpha) * self.smoothed_prob
                )

                # 3. Hysteresis Decision with Minimum Duration Filtering
                # Similar to Silero VAD's min_silence_duration - state changes must
                # persist for min_state_duration_s before they are applied.
                now = time.time()
                desired_gating: bool | None = None

                if self.smoothed_prob > config.THRESHOLD_ON:
                    desired_gating = False  # Want to open
                elif self.smoothed_prob < config.THRESHOLD_OFF:
                    desired_gating = True  # Want to close/mute

                if desired_gating is not None and desired_gating != self.is_gating:
                    # State change is desired
                    if self._pending_gating_state == desired_gating:
                        # Same pending state - check if duration has passed
                        elapsed = now - self._pending_state_start_time
                        if elapsed >= self.min_state_duration_s:
                            # Duration met - apply the state change
                            self.is_gating = desired_gating
                            self._pending_gating_state = None
                    else:
                        # New pending state - start tracking
                        self._pending_gating_state = desired_gating
                        self._pending_state_start_time = now

                        # If min_state_duration_s is 0, apply immediately
                        if self.min_state_duration_s <= 0:
                            self.is_gating = desired_gating
                            self._pending_gating_state = None
                else:
                    # No state change desired or already in desired state - clear pending
                    self._pending_gating_state = None

            self.last_inference_time = time.time()

        # 4. Output
        if self.is_gating:
            # Return silence
            return b"\x00" * len(chunk_bytes)
        else:
            return chunk_bytes

    def should_run_inference(self) -> bool:
        """
        Check if enough time has elapsed to run LID inference.

        Returns:
            True if inference_interval has elapsed since last inference.
        """
        if self.inference_interval <= 0:
            return True

        now = time.time()
        return now - self.last_inference_time > self.inference_interval


class WindowedStreamingFilter:
    """
    High-accuracy windowed filter with intentional latency.

    Unlike StreamingFilter which optimizes for low latency, this filter
    prioritizes accuracy by using fixed-size analysis windows with lookahead.
    Audio is delayed by window_size/2 to allow the model to see future context.

    Use Cases:
        - Video dubbing where latency is acceptable
        - Transcription pipelines
        - Post-processing applications

    Processing Pipeline:
        1. Buffer incoming audio into fixed-size window
        2. Run LID on entire window (no VAD gating)
        3. Apply hard threshold to determine gate state
        4. Emit delayed audio with gating applied

    Attributes:
        smoothed_prob: Current target language probability (not smoothed).
        is_gating: Current gate state (True=muted, False=passing).
        delay_samples: Number of samples of intentional delay (window/2).
        last_top_idx: Index of highest probability language.
        last_top_prob: Probability of the top detected language.
    """

    def __init__(
        self,
        target_lang_index: int,
        window_size_s: float = config.STREAM_WINDOW_SIZE_S,
        threshold: float = config.STREAM_THRESHOLD,
        sample_rate: int = config.SAMPLE_RATE,
        min_state_duration_s: float | None = None,
    ):
        """
        Initialize the windowed streaming filter.

        Args:
            target_lang_index: Model index for the language to preserve.
            window_size_s: Analysis window size in seconds.
                Larger windows = more accuracy but higher latency.
            threshold: Probability threshold to keep audio.
                Audio is kept if target_prob > threshold.
            sample_rate: Expected audio sample rate (must be 16000).
            min_state_duration_s: Debounce time for state changes.

        Raises:
            ValueError: If window_size_s is not positive.
        """
        if window_size_s <= 0:
            raise ValueError("window_size_s must be > 0")

        self.target_idx = target_lang_index
        self.threshold = float(threshold)
        self.sample_rate = int(sample_rate)
        self.min_state_duration_s = (
            min_state_duration_s
            if min_state_duration_s is not None
            else config.MIN_STATE_DURATION_S
        )

        # Calculate buffer size ensuring int16 alignment
        capacity_bytes = int(window_size_s * self.sample_rate * config.BYTES_PER_SAMPLE)
        if capacity_bytes % 2:
            capacity_bytes += 1

        self.buffer = AudioRingBuffer(capacity_bytes=capacity_bytes)
        self.window_samples = capacity_bytes // config.BYTES_PER_SAMPLE
        self.delay_samples = self.window_samples // 2  # Lookahead delay

        # State exposed for UI/monitoring (compatible with StreamingFilter)
        self.smoothed_prob = 0.5
        self.is_gating = True
        self.last_is_speech = False
        self.last_top_idx: int | None = None  # Index of highest prob language
        self.last_top_prob: float | None = None  # Probability of top language

        # Bookkeeping for delay buffer
        self._total_samples = 0  # Total samples received
        self._emitted_samples = 0  # Total samples emitted

        # Debouncing state
        self._pending_gating_state: bool | None = None
        self._pending_state_start_time: float = 0.0

    def process(self, chunk_bytes: bytes, lid_engine) -> bytes:
        """
        Process an audio chunk with windowed analysis.

        Buffers audio, runs LID on the full window, and emits delayed output.
        During initial buffering (first window_size/2 of audio), silence is emitted.

        Args:
            chunk_bytes: Raw PCM s16le audio data.
            lid_engine: LanguageIdentifier instance for inference.

        Returns:
            Delayed audio bytes (either original or silence based on gating).
            May return empty bytes if still buffering initial lookahead.

        Raises:
            ValueError: If chunk_bytes length is not a multiple of 2 (int16).
        """
        if not chunk_bytes:
            return b""
        if len(chunk_bytes) % 2:
            raise ValueError("Expected PCM s16le bytes; length must be multiple of 2")

        chunk_samples = len(chunk_bytes) // config.BYTES_PER_SAMPLE
        self._total_samples += chunk_samples
        self.buffer.extend(chunk_bytes)

        # LID on the full window; no VAD gating.
        context_tensor = self.buffer.get_tensor()
        probs = lid_engine.predict_language(context_tensor)
        prob = float(probs[self.target_idx].item())
        self.smoothed_prob = prob

        try:
            top_idx = int(probs.argmax().item())
            self.last_top_idx = top_idx
            self.last_top_prob = float(probs[top_idx].item())
        except Exception:
            self.last_top_idx = None
            self.last_top_prob = None

        # Minimum Duration Filtering for gating decisions
        # Similar to Silero VAD's min_silence_duration - short probability blips are ignored.
        now = time.time()
        desired_gating = not (prob > self.threshold)  # keep = prob > threshold

        if desired_gating != self.is_gating:
            # State change is desired
            if self._pending_gating_state == desired_gating:
                # Same pending state - check if duration has passed
                elapsed = now - self._pending_state_start_time
                if elapsed >= self.min_state_duration_s:
                    self.is_gating = desired_gating
                    self._pending_gating_state = None
            else:
                # New pending state - start tracking
                self._pending_gating_state = desired_gating
                self._pending_state_start_time = now

                # If min_state_duration_s is 0, apply immediately
                if self.min_state_duration_s <= 0:
                    self.is_gating = desired_gating
                    self._pending_gating_state = None
        else:
            # Already in desired state - clear pending
            self._pending_gating_state = None

        keep = not self.is_gating

        # Emit samples once we have enough lookahead.
        desired_emitted = max(0, self._total_samples - self.delay_samples)
        to_emit = desired_emitted - self._emitted_samples
        if to_emit <= 0:
            return b""

        # Map the stream sample indices to offsets in the ring buffer.
        buffer_start_sample = self._total_samples - self.window_samples
        offset_start = self._emitted_samples - buffer_start_sample
        offset_end = offset_start + to_emit

        out = bytearray()

        if offset_start < 0:
            pad_samples = -offset_start
            out.extend(b"\x00" * (pad_samples * config.BYTES_PER_SAMPLE))
            offset_start = 0

        if offset_start < self.window_samples:
            start_b = offset_start * config.BYTES_PER_SAMPLE
            end_b = min(offset_end, self.window_samples) * config.BYTES_PER_SAMPLE
            out.extend(self.buffer.buffer[start_b:end_b])

        if len(out) < to_emit * config.BYTES_PER_SAMPLE:
            out.extend(b"\x00" * (to_emit * config.BYTES_PER_SAMPLE - len(out)))

        self._emitted_samples += to_emit

        if keep:
            return bytes(out)
        return b"\x00" * len(out)
