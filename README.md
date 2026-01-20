
# Real-Time Language Filtering Service

A high-performance, WebSocket-based service that filters streaming audio by language using **ECAPA-TDNN** and **Silero VAD**.

## Features

-   **Real-Time Filtering**: Low-latency inference (< 500ms) for live streams.
-   **Language Identification**: Supports 107 languages via `speechbrain/lang-id-voxlingua107-ecapa`.
-   **Code-Switching Support**: Intelligent smoothing (EMA) and hysteresis logic to preserve loanwords and technical terms.
-   **Efficient**: Uses Silero VAD to skip inference on silence.
-   **Modular**: Clean separation of concerns (Audio, Inference, Filtering Logic).

## Project Structure

```
/streaming-lid-service
├── app/
│   ├── main.py            # FastAPI entry point & WebSocket route
│   ├── core/
│   │   ├── config.py      # Configuration (Thresholds, Model paths)
│   │   └── audio.py       # RingBuffer implementation
│   ├── services/
│   │   ├── inference.py   # Model wrappers (SpeechBrain, Silero)
│   │   └── filter.py      # Smoothing & Hysteresis logic
│   └── models/            # Model weight cache
├── Dockerfile             # Production build definition
└── pyproject.toml         # Dependency management (uv)
```

## Getting Started

### Prerequisites

-   Python 3.9+
-   `uv` (for dependency management)

### Installation

```bash
uv sync
```

### Running Locally

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Configuration

Environment variables can be set to tune the system:

-   `SMOOTHING_ALPHA`: Controls responsiveness vs. stability (default: 0.15).
-   `THRESHOLD_ON`: Probability to start audio (default: 0.75).
-   `THRESHOLD_OFF`: Probability to stop audio (default: 0.30).
