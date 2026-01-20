
"""
Main application entry point for the Real-Time Language Filtering Service.

This module uses FastAPI to provide:
1. WebSocket Endpoint (`/ws/stream`): Handling real-time audio streaming.
2. Protocol Management:
   - Configuration Handshake (JSON).
   - Binary Data Streaming.
   - Connection Lifecycle.

It orchestrates the async event loop with the blocking inference logic using `run_in_executor`.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from app.services.inference import LanguageIdentifier
from app.services.filter import StreamingFilter
from app.core import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state for models
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models on startup and clean up on shutdown.
    """
    logger.info("Loading models...")
    # Load heavily models here (CPU bound)
    # We could offload this to a thread too if it blocks startup too long,
    # but startup is usually tolerant.
    ml_models["lid_engine"] = LanguageIdentifier(model_dir=config.MODEL_CACHE_DIR)
    logger.info("Models loaded.")
    yield
    # Clean up
    ml_models.clear()

app = FastAPI(title="Real-Time Language Filtering Service", lifespan=lifespan)

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    Handle WebSocket connection for audio streaming.
    
    Protocol:
    1. Receive Config JSON (Target Language, Tolerance).
    2. Enter Streaming Loop (Binary Frames).
    3. Process audio chunks asynchronously.
    4. Return filtered audio.
    """
    await websocket.accept()
    
    try:
        # 1. Handshake Phase
        # Expecting JSON: {"target_language": "zh", "tolerance": 0.15, ...}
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
        stream_filter = StreamingFilter(target_lang_index=target_lang_index, alpha=tolerance)
        
        # Send Ready
        await websocket.send_json({
            "status": "ready", 
            "sample_rate": config.SAMPLE_RATE, 
            "channels": config.CHANNELS,
            "encoding": "pcm_s16le"
        })
        
        # 2. Streaming Phase
        loop = asyncio.get_running_loop()
        # Create a thread pool for this connection? 
        # Or use a global one. The default executor is usually fine.
        
        while True:
            data = await websocket.receive_bytes()
            
            if not data:
                break
                
            # 3. Offload Processing
            # run_in_executor(None, ...) uses the default ThreadPoolExecutor
            processed_data = await loop.run_in_executor(
                None, 
                stream_filter.process, 
                data, 
                lid_engine
            )
            
            # 4. Send Result
            await websocket.send_bytes(processed_data)
            
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Error in stream: {e}", exc_info=True)
        try:
            await websocket.close(code=1011) # Internal Error
        except:
            pass
