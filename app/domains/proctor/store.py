"""TTL-backed proctor state. The Redis copy survives an AI process restart."""

import json
from app.common.redis_client import get_redis
from app.domains.proctor.tracker import TwoStageViolationTracker

TTL_SECONDS = 3 * 60 * 60
FIELDS = (
    "violation_start", "last_violation_time", "last_penalty_deduction_time",
    "integrity_score", "total_penalties_count", "total_warnings_count",
    "audit_incidents", "session_start_time", "frames_received", "last_frame_at",
    "monitoring_gap_seconds",
)


def load_tracker(session_id: str, tracker: TwoStageViolationTracker) -> TwoStageViolationTracker:
    client = get_redis()
    if client is None:
        return tracker
    raw = client.get("ai:proctor:" + session_id)
    if raw:
        state = json.loads(raw)
        if state.get("version") == 1:
            for field in FIELDS:
                if field in state:
                    setattr(tracker, field, state[field])
            tracker.warned_rules = set(state.get("warned_rules", []))
    return tracker


def save_tracker(session_id: str, tracker: TwoStageViolationTracker) -> None:
    client = get_redis()
    if client is None:
        return
    state = {field: getattr(tracker, field) for field in FIELDS}
    state["audit_incidents"] = state["audit_incidents"][-1000:]
    state["version"] = 1
    state["warned_rules"] = sorted(tracker.warned_rules)
    client.setex("ai:proctor:" + session_id, TTL_SECONDS, json.dumps(state, ensure_ascii=False))
