"""
Offline batch processing for audio files.

This module provides non-real-time processing of complete audio files using
sliding window language identification. Unlike the streaming filters, offline
processing can use non-causal (look-ahead) windows for improved accuracy.

Processing Steps:
    1. Convert audio to normalized float tensor
    2. Extract overlapping windows with padding for edge handling
    3. Batch inference on all windows (memory-efficient chunking)
    4. Generate binary mask based on probability threshold
    5. Apply minimum duration filtering to remove short blips
    6. Upsample mask to sample resolution and apply to audio

Use Cases:
    - File upload endpoint (/upload)
    - Batch processing pipelines
    - Accuracy-critical applications where latency is not a concern

Example::

    processed = process_audio_offline(
        audio_bytes=wav_data,
        sr=16000,
        lid_engine=engine,
        target_lang_index=engine.get_language_index("zh"),
        window_size_s=2.0,
        threshold=0.5
    )
"""

import numpy as np
import torch
import torch.nn.functional as F


def _apply_min_duration_filter(mask: np.ndarray, min_windows: int) -> np.ndarray:
    """
    Remove short runs from a binary mask (debouncing).

    Filters out state changes that persist for fewer than min_windows frames,
    replacing them with the value of the adjacent longer run.

    This is essential for clean output - without it, brief probability dips
    can cause distracting audio cuts.

    Args:
        mask: Binary mask array with values 0 (mute) or 1 (keep).
        min_windows: Minimum consecutive frames for a run to be kept.

    Returns:
        Filtered mask with short runs absorbed by neighbors.

    Example:
        Input:  [1,1,1,0,1,1,1] with min_windows=2
        Output: [1,1,1,1,1,1,1] (the single 0 is absorbed)
    """
    if min_windows <= 1 or len(mask) == 0:
        return mask

    filtered = mask.copy()
    n = len(mask)

    # Find runs (start_idx, length, value)
    runs = []
    i = 0
    while i < n:
        val = mask[i]
        start = i
        while i < n and mask[i] == val:
            i += 1
        runs.append((start, i - start, val))

    # Filter out runs shorter than min_windows by extending adjacent runs
    for idx, (start, length, _val) in enumerate(runs):
        if length < min_windows:
            # Determine what value to replace with
            # Prefer the previous run's value; if at the start, use the next run's
            if idx > 0:
                prev_val = runs[idx - 1][2]
                filtered[start : start + length] = prev_val
            elif idx < len(runs) - 1:
                next_val = runs[idx + 1][2]
                filtered[start : start + length] = next_val
            # else: single run, keep as is

    return filtered


def process_audio_offline(
    audio_bytes: bytes,
    sr: int,
    lid_engine,
    target_lang_index: int,
    window_size_s: float = 2.0,
    stride_s: float = 0.1,
    threshold: float = 0.5,
    min_state_duration_s: float | None = None,
) -> bytes:
    """
    Process a complete audio file using sliding window language identification.

    Uses non-causal processing (looks at future context) for maximum accuracy.
    Windows are centered at each stride position, with padding at boundaries.

    Args:
        audio_bytes: Raw PCM-16 (int16) audio data at 16kHz.
        sr: Sample rate (must be 16000 Hz).
        lid_engine: Initialized LanguageIdentifier instance.
        target_lang_index: Index of language to KEEP (others are silenced).
            Obtain via lid_engine.get_language_index("zh").
        window_size_s: Analysis window duration in seconds.
            Larger windows improve accuracy but reduce boundary precision.
        stride_s: Step size between windows in seconds.
            Smaller values give finer mask resolution but slower processing.
        threshold: Probability threshold for keeping audio.
            Segments where target_prob > threshold are kept.
        min_state_duration_s: Minimum duration for state changes.
            Runs shorter than this are filtered out. None uses config default.

    Returns:
        Processed PCM-16 audio bytes with non-target language silenced.

    Raises:
        ValueError: If sample rate is not 16000 Hz.

    Example::

        # Load audio file
        wav, sr = torchaudio.load("input.wav")
        audio_bytes = (wav.squeeze().numpy() * 32767).astype(np.int16).tobytes()

        # Process
        result = process_audio_offline(
            audio_bytes, sr=16000, lid_engine=engine,
            target_lang_index=engine.get_language_index("en"),
            threshold=0.5
        )
    """
    from app.core import config

    if min_state_duration_s is None:
        min_state_duration_s = config.MIN_STATE_DURATION_S

    if sr != 16000:
        raise ValueError("Sample rate must be 16000Hz")

    # 1. Convert to float32 tensor [samples]
    data_np = np.frombuffer(audio_bytes, dtype=np.int16)
    audio_len = len(data_np)

    # Normalize to [-1, 1]
    audio_float = data_np.astype(np.float32) / 32768.0
    full_audio_tensor = torch.from_numpy(audio_float)

    # 2. Prepare sliding windows
    # Pad audio by half-window on both sides so window i is centered at time (i * stride).
    window_samples = int(window_size_s * sr)
    stride_samples = int(stride_s * sr)

    windows = []
    pad_size = window_samples // 2
    padded_audio = F.pad(
        full_audio_tensor, (pad_size, pad_size), mode="constant", value=0.0
    )

    num_windows = int(np.ceil(audio_len / stride_samples))

    for i in range(num_windows):
        start = i * stride_samples
        end = start + window_samples
        chunk = padded_audio[start:end]
        if len(chunk) < window_samples:
            chunk = F.pad(chunk, (0, window_samples - len(chunk)))
        windows.append(chunk)

    if not windows:
        return audio_bytes

    # Stack into batch
    batch_tensor = torch.stack(windows)

    # 3. Model Inference (Batch)
    batch_size = 32  # Avoid OOM
    probs_list = []

    lid_engine.lid_model.eval()  # Ensure eval mode

    with torch.no_grad():
        for i in range(0, len(batch_tensor), batch_size):
            batch = batch_tensor[i : i + batch_size]
            # Move to device
            batch = batch.to(lid_engine.device)

            # Encode
            emb = lid_engine.lid_model.encode_batch(batch)
            out_prob = lid_engine.lid_model.mods.classifier(emb).squeeze(1)
            probs = torch.softmax(out_prob, dim=-1)

            # Get target prob
            target_probs = probs[:, target_lang_index].cpu().numpy()
            probs_list.append(target_probs)

    all_probs = np.concatenate(probs_list)

    # 4. Generate Mask
    # all_probs[i] is probability at time t = i * stride
    # We need to expand this to sample-level mask

    # Create mask at stride resolution
    raw_mask = (all_probs > threshold).astype(np.float32)

    # 5. Apply Minimum Duration Filtering
    # Similar to Silero VAD's min_silence_duration - short blips are filtered out.
    # A state change must persist for at least min_state_duration_s before taking effect.
    if min_state_duration_s > 0 and len(raw_mask) > 1:
        min_windows = max(1, int(np.ceil(min_state_duration_s / stride_s)))
        mask_low_res = _apply_min_duration_filter(raw_mask, min_windows)
    else:
        mask_low_res = raw_mask

    # Upsample to full audio length
    # Repeat each value stride_samples times
    mask_full = np.repeat(mask_low_res, stride_samples)

    # Trim or pad to match exact audio length
    if len(mask_full) > audio_len:
        mask_full = mask_full[:audio_len]
    elif len(mask_full) < audio_len:
        mask_full = np.pad(mask_full, (0, audio_len - len(mask_full)), mode="edge")

    # Apply gating mask to original audio (mask: 0=mute, 1=keep)
    processed_np = data_np * mask_full

    return bytes(processed_np.astype(np.int16).tobytes())
