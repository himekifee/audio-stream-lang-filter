import pytest
from unittest.mock import MagicMock, patch
import numpy as np
import torch
import sys
import os

# Adds project root to python path
sys.path.append(os.getcwd())

# Mock the heavy dependencies BEFORE importing app.demo
with patch('app.services.inference.LanguageIdentifier') as MockLID:
    # Setup mock instance
    mock_lid_instance = MockLID.return_value
    mock_lid_instance.get_language_index.return_value = 0
    mock_lid_instance.is_speech.return_value = True
    # Return dummy probs
    mock_lid_instance.predict_language.return_value = torch.ones(107)
    
    # Import the module under test
    from app.demo import process_file, stream_audio, lid_engine

    # Ensure the global lid_engine is our mock
    # (It should be if the import happened after patch, but app.demo instantiates it at module level)
    # Since app.demo is already imported by this script if we are not careful...
    # Actually, we are inside the 'with patch', so if app.demo is imported HERE, it uses the mock.
    pass

# We need to manually patch the lid_engine in app.demo because it might be instantiated
# at import time. 
# However, if we run this via pytest, we might need a fixture to patch it properly.

@pytest.fixture(autouse=True)
def mock_dependencies():
    with patch('app.demo.lid_engine') as mock_engine:
        mock_engine.get_language_index.return_value = 0
        # Mocking methods used by StreamingFilter
        mock_engine.is_speech.return_value = True
        mock_engine.predict_language.return_value = torch.zeros(107) # index 0 is high?
        mock_engine.predict_language.return_value[0] = 1.0
        yield mock_engine

def test_stream_audio_basic(mock_dependencies):
    # Test basic 16k mono
    sr = 16000
    data = np.zeros(3200, dtype=np.int16) # 200ms silence
    
    state = {}
    (out_sr, out_data), new_state = stream_audio((sr, data), state, "en")
    
    assert out_sr == 16000
    assert len(out_data) == 3200
    assert "filter" in new_state

def test_stream_audio_resample(mock_dependencies):
    # Test 48k input
    sr = 48000
    # 48000 samples = 1 second. 
    # Output should be 16000 samples.
    data = np.random.uniform(-1, 1, 48000).astype(np.float32)
    
    state = {}
    (out_sr, out_data), new_state = stream_audio((sr, data), state, "en")
    
    assert out_sr == 16000
    # Resampling might not be exact sample count due to padding/filters, 
    # but close to 16000
    assert 15900 <= len(out_data) <= 16100 
    assert out_data.dtype == np.int16

def test_stream_audio_stereo(mock_dependencies):
    # Test stereo input
    sr = 16000
    # Stereo (Samples, 2)
    data = np.zeros((16000, 2), dtype=np.int16)
    
    state = {}
    (out_sr, out_data), new_state = stream_audio((sr, data), state, "en")
    
    assert out_sr == 16000
    # Output should be mono (Samples,)
    assert len(out_data.shape) == 1
    assert len(out_data) == 16000

@patch('app.demo.torchaudio.load')
def test_process_file(mock_load, mock_dependencies):
    # Mock torchaudio.load to return dummy audio
    # Returns (tensor, sample_rate)
    dummy_wav = torch.zeros((1, 16000)) # 1 second 16k mono
    mock_load.return_value = (dummy_wav, 16000)
    
    result = process_file("/dummy/path.wav", "en")
    
    assert result is not None
    out_sr, out_data = result
    assert out_sr == 16000
    assert len(out_data) == 16000
