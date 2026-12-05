"""Every accepted frame gets a reply so clients can apply backpressure."""
import asyncio
import time
from unittest.mock import AsyncMock, Mock

from app.domains.proctor import router


def test_fast_consecutive_frames_are_paced_without_losing_the_reply(monkeypatch):
    claims = {"purpose": "interview", "session_id": "session", "exp": time.time() + 60}
    websocket = Mock()
    websocket.headers = {}
    websocket.scope = {"state": {"ai_claims": claims}}
    websocket.accept = AsyncMock()
    websocket.receive = AsyncMock(side_effect=[
        {"type": "websocket.receive", "bytes": b"frame-1"},
        {"type": "websocket.receive", "bytes": b"frame-2"},
        {"type": "websocket.disconnect"},
    ])
    websocket.send_json = AsyncMock()
    websocket.close = AsyncMock()
    monkeypatch.setattr(router.ai_access, "require_media_access", AsyncMock())
    monkeypatch.setattr(router, "get_tracker", Mock(return_value=object()))
    monkeypatch.setattr(router, "get_engine", Mock())
    process = Mock(side_effect=lambda raw, tracker: {"frame": raw.decode()})
    monkeypatch.setattr(router, "process_image", process)
    monkeypatch.setattr(router, "save_tracker", Mock())

    asyncio.run(router.websocket_proctor_endpoint(websocket, "session", "interview"))

    assert [call.args[0] for call in websocket.send_json.await_args_list] == [
        {"frame": "frame-1"}, {"frame": "frame-2"},
    ]
    websocket.close.assert_not_awaited()
