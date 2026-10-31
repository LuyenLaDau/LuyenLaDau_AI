import asyncio
from unittest.mock import MagicMock
import pytest
from app.common.config import settings
from app.domains.interview.memory import RollingMemoryManager, build_hybrid_history, summarize_past_turns

def history(size):
    return [{"sender":"user" if i % 2 else "persona", "content":f"unique-message-{i}"} for i in range(size)]

def test_no_summary_means_no_history_is_silently_dropped():
    text, summary = build_hybrid_history(history(15), fallback_window=2)
    assert summary == ""
    assert all(f"unique-message-{i}" in text for i in range(15))

def test_summary_without_cursor_cannot_drop_messages():
    text, _ = build_hybrid_history(history(10), rolling_summary="unproven summary", recent_turns_count=4)
    assert "unique-message-0" in text

def test_pending_summary_preserves_every_uncovered_message():
    text, summary = build_hybrid_history(history(12), rolling_summary="covered through message 3", summarized_turn_count=4)
    assert summary == "covered through message 3"
    assert all(f"unique-message-{i}" in text for i in range(4, 12))
    assert "unique-message-0\n" not in text

def test_failed_summary_does_not_advance_cursor():
    manager = RollingMemoryManager()
    manager.set_summary("s1", "previous facts", 2)
    client = MagicMock()
    client.generate.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError):
        asyncio.run(manager.async_update_rolling_summary("s1", history(10), cloud_client=client))
    state = manager.get_or_create_session("s1")
    assert state.summarized_turn_count == 2
    assert state.rolling_summary == "previous facts"
    assert not state.is_summarizing

def test_successive_summary_compresses_only_new_delta():
    manager = RollingMemoryManager()
    manager.set_summary("s1", "existing summary", 2)
    client = MagicMock()
    client.generate.return_value = "updated summary"
    asyncio.run(manager.async_update_rolling_summary("s1", history(10), cloud_client=client))
    prompt = client.generate.call_args.kwargs["prompt"]
    assert "unique-message-2" in prompt and "unique-message-5" in prompt
    assert "unique-message-0" not in prompt and "unique-message-6" not in prompt
    assert manager.get_or_create_session("s1").summarized_turn_count == 6

def test_background_completion_cannot_resurrect_deleted_session():
    manager = RollingMemoryManager()
    client = MagicMock()
    def completion(**kwargs):
        manager.clear_session("s1")
        return "late summary"
    client.generate.side_effect = completion
    asyncio.run(manager.async_update_rolling_summary("s1", history(10), cloud_client=client))
    assert "s1" not in manager._sessions

def test_sessions_are_isolated_and_capacity_is_bounded(monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_MAX_SESSIONS", 2)
    manager = RollingMemoryManager()
    manager.set_summary("s1", "private s1", 2)
    manager.set_summary("s2", "private s2", 2)
    assert manager.get_summary("s2") == "private s2"
    manager.get_or_create_session("s3")
    assert len(manager._sessions) == 2
    assert manager.get_summary("s1") == ""

def test_expired_memory_is_removed(monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_TTL_SECONDS", 1)
    manager = RollingMemoryManager()
    state = manager.get_or_create_session("old")
    state.last_updated_at -= 10
    manager.get_or_create_session("new")
    assert "old" not in manager._sessions

def test_empty_summary_response_is_an_error():
    with pytest.raises(RuntimeError):
        summarize_past_turns(history(5), cloud_client=MagicMock(generate=MagicMock(return_value="")))

def test_no_default_shared_session_is_created():
    with pytest.raises(ValueError):
        RollingMemoryManager().get_or_create_session("")
