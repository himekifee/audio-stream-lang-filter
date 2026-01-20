
"""
Inference Service for Language Identification and Voice Activity Detection.

This module wraps the heavy neural network operations:
1. SpeechBrain ECAPA-TDNN: For Language Identification (LID).
2. Silero VAD: For Voice Activity Detection (Pre-filtering).

It handles:
- Model loading (cached).
- Thread-safe inference execution (using `torch.no_grad()`).
- Input tensor preparation.
"""

import torch
import torchaudio

# Monkeypatch for torchaudio compatibility with SpeechBrain < 1.0.x or newer torchaudio
# SpeechBrain calls list_audio_backends which was removed in recent torchaudio
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"] # Mock return

from speechbrain.inference.classifiers import EncoderClassifier

class LanguageIdentifier:
    """
    Wrapper for the ECAPA-TDNN language identification model.
    """
    def __init__(self, device="cpu", model_dir="app/models"):
        """
        Initialize the models.
        
        Args:
            device (str): 'cpu' or 'cuda'. Defaults to 'cpu'.
            model_dir (str): Directory to cache/load models.
        """
        self.device = device
        
        # Load SpeechBrain LID Model
        self.lid_model = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa",
            savedir=f"{model_dir}/lang-id-voxlingua107-ecapa",
            run_opts={"device": device},
            pymodule_file="",
        )
        
        # Load Silero VAD
        # Note: Using torch.hub.load might require internet access on first run
        # Ideally, we should vendor or pre-download this, but for now we follow the standard usage.
        self.vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True
        )
        (self.get_speech_timestamps, 
         self.save_audio, 
         self.read_audio, 
         self.VADIterator, 
         self.collect_chunks) = utils
        
        self.vad_model.to(device)

    def predict_language(self, audio_tensor: torch.Tensor):
        """
        Perform inference on the provided audio tensor.
        
        Args:
            audio_tensor (torch.Tensor): Normalized audio waveform [1, N].
            
        Returns:
            torch.Tensor: Log-probabilities or probabilities for each language.
        """
        # Ensure tensor is on correct device
        target_device = torch.device(self.device)
        if audio_tensor.device != target_device:
            audio_tensor = audio_tensor.to(target_device)
        
        with torch.no_grad():
            emb = self.lid_model.encode_batch(audio_tensor)
            out_prob = self.lid_model.mods.classifier(emb).squeeze(1)
            
            # Apply Softmax to get probabilities (0-1)
            probs = torch.exp(out_prob)
            
        return probs[0] # Return [107] probs for the first (only) item in batch

    def get_language_index(self, target_lang_code: str) -> int:
        """
        Resize language code to model index.
        """
        label_encoder = self.lid_model.hparams.label_encoder
        # Search for key starting with "code:"
        matching_key = next((k for k in label_encoder.lab2ind.keys() if k.startswith(f"{target_lang_code}:")), None)
        
        if not matching_key:
            matching_key = target_lang_code
            
        try:
             return label_encoder.encode_label(matching_key)
        except KeyError:
            # Return -1 or raise specific error
            raise ValueError(f"Invalid language code: {target_lang_code}")

    def is_speech(self, audio_chunk_tensor: torch.Tensor, sr: int = 16000) -> bool:
        """
        Check if the provided chunk contains speech using Silero VAD.
        
        Args:
            audio_chunk_tensor (torch.Tensor): Short audio chunk.
            sr (int): Sample rate.
            
        Returns:
            bool: True if speech is detected.
        """
        # Silero expects: [batch, time] or [time]
        # If input is [1, N], squeeze it to [N] for single processing
        if audio_chunk_tensor.dim() > 1:
            audio_chunk_tensor = audio_chunk_tensor.squeeze()
            
        target_device = torch.device(self.device)
        if audio_chunk_tensor.device != target_device:
            audio_chunk_tensor = audio_chunk_tensor.to(target_device)
            
        with torch.no_grad():
            speech_prob = self.vad_model(audio_chunk_tensor, sr).item()
            
        return speech_prob > 0.5
