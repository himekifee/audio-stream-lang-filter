"""
Neural network inference service for language identification and voice activity detection.

This module provides the LanguageIdentifier class which wraps two neural network models:

Models:
    1. **SpeechBrain ECAPA-TDNN** (VoxLingua107): Language identification supporting 107 languages.
       - Input: Normalized audio tensor [1, N] at 16kHz
       - Output: Probability distribution over 107 languages

    2. **Silero VAD**: Voice Activity Detection for filtering silence.
       - Input: Audio frames (512 samples at 16kHz)
       - Output: Speech probability [0.0, 1.0]

Thread Safety:
    All inference methods use `torch.no_grad()` and are safe for concurrent use
    via ThreadPoolExecutor. The models are loaded once at initialization.

Performance:
    - TensorCore acceleration enabled for NVIDIA Ampere+ GPUs (bf16/tf32)
    - Early exit in VAD when high confidence speech detected
    - Automatic device placement (CUDA if available)

Usage Example::

    engine = LanguageIdentifier(model_dir="./models")
    probs = engine.predict_language(audio_tensor)
    zh_prob = probs[engine.get_language_index("zh")].item()
"""

import torch
import torchaudio

# =============================================================================
# GPU Acceleration Settings
# =============================================================================
# Enable TensorCore acceleration for bfloat16/TF32 operations on Ampere+ GPUs.
# This significantly speeds up matrix operations with minimal precision loss.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("medium")

# =============================================================================
# SpeechBrain Compatibility Patch
# =============================================================================
# SpeechBrain < 1.0.x calls torchaudio.list_audio_backends() which was removed
# in newer torchaudio versions. This patch provides a mock implementation.
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

from speechbrain.inference.classifiers import EncoderClassifier  # noqa: E402

from app.core import config  # noqa: E402


class LanguageIdentifier:
    """
    Unified inference engine for language identification and voice activity detection.

    Loads and manages two neural network models:
        - ECAPA-TDNN for 107-language identification
        - Silero VAD for voice activity detection

    Attributes:
        device: Compute device ('cpu' or 'cuda').
        lid_model: SpeechBrain EncoderClassifier for language ID.
        vad_model: Silero VAD model for speech detection.
    """

    def __init__(self, device: str | None = None, model_dir: str = "app/models"):
        """
        Initialize models and load weights from cache or download.

        Args:
            device: Compute device ('cpu' or 'cuda'). If None, auto-detects CUDA.
            model_dir: Directory for caching downloaded model weights.
                Models are downloaded on first run and reused thereafter.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Initializing LanguageIdentifier on device: {device}")
        self.device = device

        # Load SpeechBrain ECAPA-TDNN model for 107-language identification
        # Source: https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa
        self.lid_model = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa",
            savedir=f"{model_dir}/lang-id-voxlingua107-ecapa",
            run_opts={"device": device},
            pymodule_file="",
        )
        self.lid_model.eval()

        # Load Silero VAD model from torch.hub
        # Source: https://github.com/snakers4/silero-vad
        self.vad_model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        # Unpack utility functions (kept for potential future use)
        (
            self.get_speech_timestamps,
            self.save_audio,
            self.read_audio,
            self.VADIterator,
            self.collect_chunks,
        ) = utils

        self.vad_model.to(device)
        self.vad_model.eval()

    def predict_language(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        """
        Run language identification inference on audio.

        Args:
            audio_tensor: Normalized audio waveform with shape [1, N].
                Values should be in range [-1.0, 1.0] at 16kHz sample rate.

        Returns:
            Probability tensor of shape [107] where each index corresponds
            to a language. Use get_language_index() to map language codes to indices.
        """
        target_device = torch.device(self.device)
        if audio_tensor.device != target_device:
            audio_tensor = audio_tensor.to(target_device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            # Extract speaker embeddings using ECAPA-TDNN encoder
            emb = self.lid_model.encode_batch(audio_tensor)
            # Pass through classifier head to get language scores
            out_prob = self.lid_model.mods.classifier(emb).squeeze(1)
            # Convert to probability distribution (softmax handles both logits and log-probs)
            probs = torch.softmax(out_prob, dim=-1)

        return probs[0]  # Return probabilities for single audio sample

    def get_language_index(self, target_lang_code: str) -> int:
        """
        Convert ISO 639-1 language code to model's internal index.

        The VoxLingua107 model uses labels like "en: English", "zh: Chinese", etc.
        This method finds the matching index for a given language code.

        Args:
            target_lang_code: Two-letter ISO 639-1 code (e.g., "en", "zh", "es").

        Returns:
            Integer index for use with predict_language() output tensor.

        Raises:
            ValueError: If the language code is not supported by the model.

        Example::

            idx = engine.get_language_index("zh")
            probs = engine.predict_language(audio)
            chinese_prob = probs[idx].item()
        """
        label_encoder = self.lid_model.hparams.label_encoder
        # VoxLingua107 labels are formatted as "code: Language Name"
        matching_key = next(
            (k for k in label_encoder.lab2ind if k.startswith(f"{target_lang_code}:")),
            None,
        )

        if not matching_key:
            matching_key = target_lang_code

        try:
            return int(label_encoder.encode_label(matching_key))
        except KeyError as e:
            raise ValueError(f"Invalid language code: {target_lang_code}") from e

    def speech_probability(
        self, audio_chunk_tensor: torch.Tensor, sr: int = 16000
    ) -> float:
        """
        Compute maximum speech probability across all frames in the audio chunk.

        Processes audio in fixed-size frames (512 samples for 16kHz) and returns
        the highest speech probability found. This handles variable-size chunks
        that may come from different streaming sources.

        Args:
            audio_chunk_tensor: Normalized audio tensor, shape [1, N] or [N].
            sr: Sample rate (16000 or 8000 Hz supported by Silero).

        Returns:
            Maximum speech probability in range [0.0, 1.0].
            Higher values indicate higher confidence of speech presence.
        """
        # Silero VAD expects 1D tensor [time]
        if audio_chunk_tensor.dim() > 1:
            audio_chunk_tensor = audio_chunk_tensor.squeeze()

        if audio_chunk_tensor.numel() == 0:
            return 0.0

        target_device = torch.device(self.device)
        if audio_chunk_tensor.device != target_device:
            audio_chunk_tensor = audio_chunk_tensor.to(target_device)

        # Silero requires specific frame sizes: 512 samples for 16kHz, 256 for 8kHz
        frame_samples = 512 if sr == 16000 else 256 if sr == 8000 else 512
        num_samples = int(audio_chunk_tensor.numel())
        num_frames = (num_samples + frame_samples - 1) // frame_samples

        max_prob = 0.0
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(num_frames):
                start = i * frame_samples
                frame = audio_chunk_tensor[start : start + frame_samples]

                # Pad incomplete frames with zeros
                if frame.numel() < frame_samples:
                    pad = torch.zeros(
                        frame_samples - frame.numel(),
                        device=frame.device,
                        dtype=frame.dtype,
                    )
                    frame = torch.cat([frame, pad], dim=0)

                prob = float(self.vad_model(frame, sr).item())
                if prob > max_prob:
                    max_prob = prob
                    # Early exit if we're confident speech is present
                    if max_prob >= 0.999:
                        break

        return max_prob

    def is_speech(self, audio_chunk_tensor: torch.Tensor, sr: int = 16000) -> bool:
        """
        Determine if audio chunk contains speech.

        Args:
            audio_chunk_tensor: Normalized audio tensor.
            sr: Sample rate in Hz.

        Returns:
            True if speech probability exceeds VAD_SPEECH_THRESHOLD (default 0.5).
        """
        return (
            self.speech_probability(audio_chunk_tensor, sr)
            > config.VAD_SPEECH_THRESHOLD
        )
