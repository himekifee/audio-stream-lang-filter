
"""
Streaming Filter Logic Module.

This module implements the core business logic for the language filter:
1. StreamingFilter Class: Manages state for a single WebSocket session.
2. Filtering Logic:
   - VAD Pre-check (Optimization).
   - Periodic LID Inference.
   - Exponential Moving Average (EMA) Smoothing for probabilities.
   - Schmitt Trigger (Hysteresis) for Gating decisions.
   - Handling Code-Switching (e.g., loanwords).
"""

from app.core.audio import AudioRingBuffer
from app.core import config
import time

class StreamingFilter:
    """
    Stateful filter for a single audio stream.
    """
    def __init__(self, target_lang_index: int, alpha: float = 0.15):
        """
        Args:
            target_lang_index (int): The index/ID of the language to preserve.
            alpha (float): Smoothing factor for EMA.
        """
        # Buffer hold 2 seconds of audio (32000 samples * 2 bytes = 64000 bytes)
        self.buffer = AudioRingBuffer(capacity_bytes=64000) 
        self.target_idx = target_lang_index
        self.alpha = alpha
        
        # State
        self.smoothed_prob = 0.5
        self.is_gating = True # Start closed (conservative)
        self.last_inference_time = 0.0
        self.inference_interval = 0.2 # 200ms
        
    def process(self, chunk_bytes: bytes, lid_engine) -> bytes:
        """
        Process a chunk of raw audio.
        
        Args:
            chunk_bytes (bytes): Raw PCM audio chunk.
            lid_engine (LanguageIdentifier): Instance of the inference engine.
            
        Returns:
            bytes: The processed audio (same as input or zeroed).
        """
        self.buffer.extend(chunk_bytes)
        
        # 0. Check VAD on this small chunk to avoid heavy lifting if silence
        # We need to construct a mini-tensor for VAD
        # This is a bit inefficient to do every chunk, but VAD is fast.
        # Ideally we'd accumulate a bit more, but for now we follow the plan.
        # We can implement a helper in AudioRingBuffer or just do it here.
        # For simplicity/speed, we might skip full tensor conversion for VAD if possible,
        # but our interface is tensor-based.
        # Let's assume we can get the last chunk tensor easily.
        # But wait, audio.py only has get_tensor() for full buffer.
        # We'll need to manually parse just this chunk for VAD.
        
        # TODO: Optimize this. For now, we trust the plan's flow but need to call VAD.
        # Actually, let's update should_run_inference to handle time, checking VAD inside process.
        
        # 1. Run Inference (every 200ms)
        if self.should_run_inference():
            # Get full context
            context_tensor = self.buffer.get_tensor()
            
            # 1. VAD Check (Optimization)
            # Use recent context for VAD (must match Silero input requirements e.g. 512 samples)
            vad_tensor = self.buffer.get_recent_tensor(512)
            is_speech = lid_engine.is_speech(vad_tensor)
            # Optim: Check only the new part? No, context matters.
            # Let's check if the *recent* audio is speech.
            
            if is_speech:
                probs = lid_engine.predict_language(context_tensor)
                current_prob = probs[self.target_idx].item()
                
                # 2. Smoothing (EMA)
                self.smoothed_prob = (self.alpha * current_prob) + \
                                   ((1 - self.alpha) * self.smoothed_prob)
                
                # 3. Hysteresis Decision
                if self.smoothed_prob > config.THRESHOLD_ON:
                    self.is_gating = False # Open
                elif self.smoothed_prob < config.THRESHOLD_OFF:
                    self.is_gating = True # Close/Mute
            
            self.last_inference_time = time.time()

        # 4. Output
        if self.is_gating:
            # Return silence
            return b'\x00' * len(chunk_bytes)
        else:
            return chunk_bytes

    def should_run_inference(self) -> bool:
        """
        Determine if it's time to run the heavy LID model.
        """
        now = time.time()
        if now - self.last_inference_time > self.inference_interval:
            return True
        return False
