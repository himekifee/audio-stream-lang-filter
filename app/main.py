"""
FastAPI application for the Real-Time Language Filtering Service.

This module provides HTTP and WebSocket endpoints for language-based audio filtering:

Endpoints:
    GET  /              Web UI demo page for testing the service
    POST /upload        Process uploaded audio files (offline batch mode)
    WS   /ws/stream     Low-latency real-time streaming with EMA smoothing
    WS   /ws/windowed   High-accuracy streaming with intentional delay

Architecture:
    - FastAPI handles async HTTP/WebSocket connections
    - Neural network inference runs in ThreadPoolExecutor (CPU-bound)
    - Models are loaded once at startup via lifespan context manager

WebSocket Protocol:
    1. Client connects and sends JSON handshake with configuration
    2. Server responds with "ready" status and audio format details
    3. Client streams binary PCM frames
    4. Server responds with filtered PCM frames

Running the Server::

    uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response

from app.core import config
from app.services.filter import StreamingFilter, WindowedStreamingFilter
from app.services.inference import LanguageIdentifier
from app.services.offline import process_audio_offline

# =============================================================================
# Logging Configuration
# =============================================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Global State
# =============================================================================
# Models are loaded once at startup and shared across all requests.
# Access via ml_models["lid_engine"]
ml_models: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Application lifespan manager for model loading and cleanup.

    Models are loaded once at startup to avoid per-request initialization overhead.
    The LanguageIdentifier downloads models on first run and caches them locally.
    """
    logger.info("Loading models...")
    ml_models["lid_engine"] = LanguageIdentifier(model_dir=config.MODEL_CACHE_DIR)
    logger.info("Models loaded successfully.")
    yield
    # Cleanup on shutdown
    ml_models.clear()


app = FastAPI(
    title="Real-Time Language Filtering Service",
    description="Filter streaming audio by language using ECAPA-TDNN and Silero VAD",
    lifespan=lifespan,
)


_DEMO_HTML_PATH = Path(__file__).resolve().parent / "web" / "demo.html"


# =============================================================================
# HTTP Endpoints
# =============================================================================


@app.get("/", response_class=HTMLResponse)
async def demo_page():
    """
    Serve the interactive web demo UI.

    The demo provides a browser-based interface for testing the service
    with microphone input and real-time audio playback.
    """
    try:
        return HTMLResponse(_DEMO_HTML_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return HTMLResponse(
            "Demo page not found. Expected: " + str(_DEMO_HTML_PATH), status_code=500
        )


@app.post("/upload")
async def handle_upload(
    file: UploadFile = File(...),
    target_lang: str = Form("en"),
    threshold: float = Form(0.5),
    window_size_s: float = Form(2.0),
):
    """
    Process an uploaded audio file and return filtered audio.

    Accepts audio files in any format supported by torchaudio (WAV, MP3, etc.).
    Returns a WAV file with non-target language segments silenced.

    Args:
        file: Audio file upload (any format supported by torchaudio).
        target_lang: ISO 639-1 language code to preserve (e.g., "en", "zh").
        threshold: Probability threshold for keeping audio (0.0-1.0).
        window_size_s: Analysis window size in seconds.

    Returns:
        WAV audio file with content-type audio/wav.
    """
    # Read file
    content = await file.read()

    # Load and resample using torchaudio
    # We need to save to a temp file or use a BytesIO wrapper that torchaudio supports.
    # Torchaudio load supports file-like objects.
    import io

    # Detect format or just try load
    try:
        # Note: torchaudio.load might require seekable, depending on backend.
        # BytesIO is seekable.
        buff = io.BytesIO(content)
        wav, sr = torchaudio.load(buff)
    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        return Response(content=f"Error loading audio: {str(e)}", status_code=400)

    # Resample if needed
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        wav = resampler(wav)
        sr = 16000

    # Mix to mono
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)

    # Convert to int16 bytes
    wav_np = (wav.squeeze().numpy() * 32767).astype(np.int16)
    audio_bytes = wav_np.tobytes()

    lid_engine = ml_models.get("lid_engine")
    if not lid_engine:
        return Response(content="Model not loaded", status_code=503)

    try:
        target_lang_index = lid_engine.get_language_index(target_lang)
    except ValueError:
        return Response(content=f"Invalid language: {target_lang}", status_code=400)

    # Process
    processed_bytes = process_audio_offline(
        audio_bytes=audio_bytes,
        sr=16000,
        lid_engine=lid_engine,
        target_lang_index=target_lang_index,
        window_size_s=window_size_s,
        threshold=threshold,
    )

    # Wrap in WAV container for browser playback
    # We use a temporary file because torchaudio's torchcodec backend requires a file extension
    # to determine the format and does not strictly support BytesIO with format="wav".
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        out_tensor = torch.from_numpy(
            np.frombuffer(processed_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        ).unsqueeze(0)

        torchaudio.save(tmp_path, out_tensor, 16000)

        with open(tmp_path, "rb") as f:
            wav_bytes = f.read()

        return Response(content=wav_bytes, media_type="audio/wav")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# =============================================================================
# WebSocket Endpoints
# =============================================================================


@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    Low-latency real-time streaming endpoint with EMA smoothing.

    Protocol:
        1. Client sends JSON: {"target_language": "zh", "tolerance": 0.5}
        2. Server responds: {"status": "ready", "sample_rate": 16000, ...}
        3. Client streams: Binary PCM s16le frames (16kHz, mono)
        4. Server responds: Filtered PCM frames (same format)

    The filter uses EMA smoothing and hysteresis for stable output.
    Typical latency is under 500ms.

    Close Codes:
        4000: Invalid configuration (bad language code, etc.)
        1011: Internal server error
    """
    await websocket.accept()

    try:
        # Phase 1: Handshake - receive configuration
        config_data = await websocket.receive_json()
        logger.info(f"Handshake received: {config_data}")

        target_lang_code = config_data.get("target_language", "en")

        lid_engine = ml_models["lid_engine"]

        try:
            target_lang_index = lid_engine.get_language_index(target_lang_code)
        except ValueError:
            logger.error(f"Invalid language code: {target_lang_code}")
            await websocket.close(code=4000, reason="Invalid language code")
            return

        tolerance = float(config_data.get("tolerance", config.SMOOTHING_ALPHA))

        # Initialize Filter State
        stream_filter = StreamingFilter(
            target_lang_index=target_lang_index, alpha=tolerance
        )

        # Send Ready
        await websocket.send_json(
            {
                "status": "ready",
                "sample_rate": config.SAMPLE_RATE,
                "channels": config.CHANNELS,
                "encoding": "pcm_s16le",
            }
        )

        # 2. Streaming Phase
        loop = asyncio.get_running_loop()

        while True:
            data = await websocket.receive_bytes()

            if not data:
                break

            # 3. Offload Processing
            # run_in_executor(None, ...) uses the default ThreadPoolExecutor
            processed_data = await loop.run_in_executor(
                None, stream_filter.process, data, lid_engine
            )

            # 4. Send Result
            await websocket.send_bytes(processed_data)

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Error in stream: {e}", exc_info=True)
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)  # Internal Error


@app.websocket("/ws/windowed")
async def websocket_windowed(websocket: WebSocket):
    """
    High-accuracy streaming endpoint with intentional delay for lookahead.

    This endpoint prioritizes accuracy over latency by using fixed-size
    analysis windows. The audio is delayed by window_size/2 to allow
    the model to see future context.

    Handshake JSON Fields:
        target_language (str): ISO 639-1 code (e.g., "zh", "en")
        window_size_s (float): Analysis window in seconds (default: 4.0)
        threshold (float): Probability threshold to keep audio (default: 0.5)
        input_sample_rate (int): Client's sample rate (auto-resampled to 16kHz)
        input_channels (int): Must be 1 (mono only)
        send_stats (bool): Enable JSON statistics messages
        stats_every_s (float): Stats emission interval (0 = every frame)

    Response includes "delay_s" indicating the intentional audio delay.

    Use Cases:
        - Video dubbing
        - Transcription preprocessing
        - Applications where accuracy > latency
    """
    await websocket.accept()

    try:
        config_data = await websocket.receive_json()
        logger.info(f"Windowed handshake received: {config_data}")

        target_lang_code = config_data.get("target_language", "en")
        window_size_s = float(
            config_data.get("window_size_s", config.STREAM_WINDOW_SIZE_S)
        )
        threshold = float(config_data.get("threshold", config.STREAM_THRESHOLD))
        input_sample_rate = int(
            config_data.get("input_sample_rate", config.SAMPLE_RATE)
        )
        input_channels = int(config_data.get("input_channels", config.CHANNELS))
        send_stats = bool(config_data.get("send_stats", False))
        stats_every_s = float(config_data.get("stats_every_s", 0.0))

        if input_channels != 1:
            await websocket.close(code=4000, reason="Only mono input supported")
            return
        if input_sample_rate <= 0:
            await websocket.close(code=4000, reason="input_sample_rate must be > 0")
            return

        if window_size_s <= 0:
            await websocket.close(code=4000, reason="window_size_s must be > 0")
            return

        lid_engine = ml_models["lid_engine"]

        try:
            target_lang_index = lid_engine.get_language_index(target_lang_code)
        except ValueError:
            logger.error(f"Invalid language code: {target_lang_code}")
            await websocket.close(code=4000, reason="Invalid language code")
            return

        stream_filter = WindowedStreamingFilter(
            target_lang_index=target_lang_index,
            window_size_s=window_size_s,
            threshold=threshold,
            sample_rate=config.SAMPLE_RATE,
        )

        delay_s = stream_filter.delay_samples / float(stream_filter.sample_rate)

        await websocket.send_json(
            {
                "status": "ready",
                "mode": "windowed",
                "sample_rate": config.SAMPLE_RATE,
                "channels": config.CHANNELS,
                "encoding": "pcm_s16le",
                "window_size_s": window_size_s,
                "threshold": threshold,
                "delay_s": delay_s,
                "input_sample_rate": input_sample_rate,
                "input_channels": input_channels,
            }
        )

        loop = asyncio.get_running_loop()
        last_stats_ts = 0.0

        resampler = None
        if input_sample_rate != config.SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(
                orig_freq=input_sample_rate, new_freq=config.SAMPLE_RATE
            )

        def _process_frame(raw_bytes: bytes) -> tuple[bytes, int]:
            if not raw_bytes:
                return b"", 0
            if len(raw_bytes) % 2:
                # Drop a trailing byte to keep s16 alignment.
                raw_bytes = raw_bytes[:-1]

            if resampler is None:
                resampled_bytes = raw_bytes
            else:
                audio_i16 = np.frombuffer(raw_bytes, dtype=np.int16)
                audio_f32 = audio_i16.astype(np.float32) / 32768.0
                audio_t = torch.from_numpy(audio_f32).unsqueeze(0)
                out_t = resampler(audio_t).squeeze(0)
                out_i16 = (
                    out_t.clamp(-1.0, 1.0).mul(32767.0).to(torch.int16).cpu().numpy()
                )
                resampled_bytes = out_i16.tobytes()

            processed = stream_filter.process(resampled_bytes, lid_engine)
            if not processed:
                processed = b"\x00" * len(resampled_bytes)
            return processed, len(resampled_bytes)

        while True:
            data = await websocket.receive_bytes()
            if not data:
                break

            processed_data, _in_len_16k = await loop.run_in_executor(
                None, _process_frame, data
            )
            await websocket.send_bytes(processed_data)

            if send_stats:
                now = loop.time()
                if stats_every_s <= 0 or (now - last_stats_ts) >= stats_every_s:
                    last_stats_ts = now

                    top_label = None
                    top_idx = getattr(stream_filter, "last_top_idx", None)
                    top_prob = getattr(stream_filter, "last_top_prob", None)
                    if isinstance(top_idx, int):
                        try:
                            enc = lid_engine.lid_model.hparams.label_encoder
                            top_label = enc.ind2lab[top_idx]
                        except Exception:
                            top_label = None

                    await websocket.send_json(
                        {
                            "p": float(getattr(stream_filter, "smoothed_prob", 0.0)),
                            "top": top_label,
                            "top_p": float(top_prob)
                            if isinstance(top_prob, float | int)
                            else None,
                            "gate": "MUTED" if stream_filter.is_gating else "PASS",
                            "total_samples": int(
                                getattr(stream_filter, "_total_samples", 0)
                            ),
                            "emitted_samples": int(
                                getattr(stream_filter, "_emitted_samples", 0)
                            ),
                            "delay_samples": int(
                                getattr(stream_filter, "delay_samples", 0)
                            ),
                        }
                    )

    except WebSocketDisconnect:
        logger.info("Client disconnected (windowed)")
    except Exception as e:
        logger.error(f"Error in windowed stream: {e}", exc_info=True)
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
