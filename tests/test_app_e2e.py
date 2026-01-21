import os
import sys

from fastapi.testclient import TestClient

from app.main import app

# Add project root to path
sys.path.append(os.getcwd())


def test_websocket_handshake_and_stream():
    with TestClient(app) as client, client.websocket_connect("/ws/stream") as websocket:
        # 1. Send Handshake
        handshake_req = {"target_language": "en", "tolerance": 0.5}
        websocket.send_json(handshake_req)

        # 2. Expect Ready Response
        data = websocket.receive_json()
        assert data["status"] == "ready"
        assert data["sample_rate"] == 16000

        # 3. Send Binary Data
        # Send 10 chunks of silence (should be silenced or passed depending on state)
        # Initial state is CLOSED (Conservative), so we expect silence back.
        chunk = b"\x00" * 320  # 20ms of silence

        websocket.send_bytes(chunk)

        # 4. Receive Binary Data
        response = websocket.receive_bytes()
        assert len(response) == len(chunk)
        assert response == b"\x00" * 320  # Should be silence

        # 5. Send noise data to verify binary flow
        import numpy as np

        noise = np.random.randint(-1000, 1000, 160, dtype=np.int16).tobytes()
        websocket.send_bytes(noise)
        response_noise = websocket.receive_bytes()
        assert len(response_noise) == len(noise)

        print("E2E WebSocket Test Passed!")


if __name__ == "__main__":
    # Manually run without pytest for quick check if desired,
    # but TestClient is best used with pytest or direct invocation.
    try:
        test_websocket_handshake_and_stream()
    except Exception as e:
        print(f"Test Failed: {e}")
        if hasattr(e, "code"):
            print(f"Close Code: {e.code}")
        if hasattr(e, "reason"):
            print(f"Close Reason: {e.reason}")
        # Print valid languages if it failed on key error
        import traceback

        traceback.print_exc()
