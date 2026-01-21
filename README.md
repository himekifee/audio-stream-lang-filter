# Audio Stream Lang Filter

[![CI](https://github.com/himekifee/audio-stream-lang-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/himekifee/audio-stream-lang-filter/actions/workflows/ci.yml)

A high-performance, real-time audio filtering service that selectively passes or mutes audio based on detected language. Built with **SpeechBrain ECAPA-TDNN** for language identification and **Silero VAD** for voice activity detection.

![Web UI](docs/webui.png)

## Features

- **Real-Time Streaming** — WebSocket-based filtering with <500ms latency
- **107 Languages** — Powered by [SpeechBrain lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa)
- **Code-Switching Support** — Intelligent EMA smoothing and hysteresis to preserve loanwords
- **Web Demo UI** — Built-in browser interface for live microphone and file upload testing
- **Offline Processing** — HTTP endpoint for batch file processing
- **GPU Accelerated** — Automatic CUDA detection for faster inference

---

## Quick Start

### Docker (Recommended)

```bash
# Build the image
docker build -t audio-stream-lang-filter:local .

# Run with GPU support
docker run -d --gpus all -p 8080:8000 audio-stream-lang-filter:local

# Run without GPU (CPU only)
docker run -d -p 8080:8000 audio-stream-lang-filter:local
```

Then open **http://localhost:8080** in your browser.

### Local Development

**Prerequisites:** Python 3.11+ and [uv](https://docs.astral.sh/uv/)

```bash
# Install dependencies
uv sync

# Run the server
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run with auto-reload for development
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Web Interface

The built-in demo UI at `/` provides:

| Feature | Description |
|---------|-------------|
| **Live Microphone** | Real-time filtering with language detection display |
| **Offline Upload** | Drag-and-drop WAV/MP3/FLAC processing |
| **Threshold Control** | Adjustable sensitivity for gate open/close |
| **Status Display** | Live gate state, detected language, and probability |

---

## API Reference

### WebSocket Endpoints

#### `GET /ws/stream` — Low-Latency Streaming

Real-time audio filtering with EMA smoothing. Best for live applications.

**Protocol:**
1. Connect to `ws://host:port/ws/stream`
2. Send JSON handshake: `{"target_language": "zh", "tolerance": 0.5}`
3. Receive ready response: `{"status": "ready", "sample_rate": 16000, ...}`
4. Stream raw PCM audio (16kHz, mono, int16) and receive filtered audio

```python
import asyncio
import websockets
import json

async def stream_audio():
    async with websockets.connect("ws://localhost:8000/ws/stream") as ws:
        await ws.send(json.dumps({"target_language": "zh", "tolerance": 0.5}))
        print(await ws.recv())  # Ready response

        # Send audio chunks, receive filtered audio
        await ws.send(audio_chunk)
        filtered = await ws.recv()

asyncio.run(stream_audio())
```

#### `GET /ws/windowed` — High-Accuracy Streaming

Fixed-window analysis with intentional delay for better accuracy. Best for transcription preprocessing.

**Protocol:** Same as `/ws/stream`, with additional `window_size` parameter.

---

### HTTP Endpoints

#### `POST /upload` — Batch Processing

Process entire audio files and return filtered output.

**Parameters:**
- `file`: Audio file (WAV, MP3, FLAC)
- `target_lang`: Target language code (default: `en`)
- `threshold`: Detection threshold (default: `0.5`)
- `window_size_s`: Analysis window in seconds (default: `2.0`)

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@audio.wav" \
  -F "target_lang=zh" \
  -F "threshold=0.5" \
  --output filtered.wav
```

#### `GET /` — Web Demo UI

Returns the interactive HTML demo page.

---

## Configuration

Environment variables for tuning:

| Variable | Default | Description |
|----------|---------|-------------|
| `SMOOTHING_ALPHA` | `0.5` | EMA smoothing factor (0-1, higher = more responsive) |
| `THRESHOLD_ON` | `0.6` | Probability to open gate and pass audio |
| `THRESHOLD_OFF` | `0.45` | Probability to close gate and mute audio |
| `MIN_STATE_DURATION_S` | `0.3` | Minimum duration before state change (debounce) |

---

## Project Structure

```
audio-stream-lang-filter/
├── app/
│   ├── main.py              # FastAPI endpoints (HTTP + WebSocket)
│   ├── core/
│   │   ├── config.py        # Configuration constants
│   │   └── audio.py         # RingBuffer for streaming
│   ├── services/
│   │   ├── inference.py     # SpeechBrain + Silero model wrappers
│   │   ├── filter.py        # EMA smoothing & hysteresis logic
│   │   └── offline.py       # Batch processing service
│   └── web/
│       └── demo.html        # Browser demo UI
├── tests/                   # Pytest test suite
├── Dockerfile               # Production container
└── pyproject.toml           # Dependencies (uv)
```

---

## Testing

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test
uv run pytest tests/test_ws_language_switching_endpoint.py -v
```

---

## Acknowledgments

This project uses the following open-source models:

- **[SpeechBrain lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa)** — ECAPA-TDNN model trained on VoxLingua107 for language identification (107 languages). Licensed under Apache 2.0.

  > *Valk, J., & Alumäe, T. (2021). VoxLingua107: A Dataset for Spoken Language Recognition. SLT 2021.*

- **[Silero VAD](https://github.com/snakers4/silero-vad)** — Voice Activity Detection model for efficient silence detection.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
