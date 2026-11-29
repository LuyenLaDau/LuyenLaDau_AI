"""
Two-Stage Violation Tracker for Candidate Anti-Fraud Proctoring.
Enforces:
- Stage 0: 0s - 5s -> Natural gestures grace period (Normal).
- Stage 1: 5s - 10s -> Warning stage (Box turns amber/red, clear Vietnamese alert toast).
- Stage 2: >= 10s -> Penalty stage (-10% Integrity Score deducted, recorded in audit log).
"""

import time
from typing import Dict, List, Tuple, Any


VIOLATION_VIETNAMESE_MESSAGES = {
    "head_pose": "Bạn đang quay mặt khỏi màn hình — Vui lòng nhìn thẳng vào camera",
    "occlusion": "Phát hiện tay hoặc vật thể che khuất khuôn mặt — Vui lòng giữ rõ khuôn mặt",
    "no_face": "Không tìm thấy khuôn mặt — Vui lòng ngồi trước camera",
    "multiple_faces": "Phát hiện nhiều người trong khung hình — Chỉ một ứng viên được phép tham gia",
    "out_of_bounds": "Khuôn mặt nằm sát mép hình — Vui lòng căn giữa camera",
    "underexposure": "Ảnh bị thiếu ánh sáng — Vui lòng bật thêm đèn",
    "backlight": "Ảnh bị ngược sáng — Vui lòng điều chỉnh nguồn sáng chiếu vào mặt",
    "overexposure": "Ánh sáng quá chói trên khuôn mặt — Vui lòng giảm hoặc đổi hướng nguồn sáng",
    "blur": "Ảnh bị mờ hoặc camera rung — Vui lòng giữ cố định camera"
}


class TwoStageViolationTracker:
    def __init__(
        self,
        warning_seconds: float = 5.0,
        penalty_seconds: float = 10.0,
        penalty_rate: float = 10.0,
        penalty_reoccurrence_seconds: float = 5.0,
        grace_seconds: float = 0.5
    ):
        self.warning_seconds = warning_seconds
        self.penalty_seconds = penalty_seconds
        self.penalty_rate = penalty_rate
        self.penalty_reoccurrence_seconds = penalty_reoccurrence_seconds
        self.grace_seconds = grace_seconds

        # Violation tracking timestamps
        self.violation_start: Dict[str, float] = {}
        self.last_violation_time: Dict[str, float] = {}
        self.last_penalty_deduction_time: Dict[str, float] = {}
        self.last_global_penalty_time: float = 0.0
        self.warned_rules = set()

        # Rule-specific warning thresholds (occlusion & no-face need fast reaction)
        self.rule_warning_seconds: Dict[str, float] = {
            "occlusion": 2.5,
            "no_face": 3.0,
        }

        # Integrity state
        self.integrity_score: float = 100.0
        self.total_penalties_count: int = 0
        self.total_warnings_count: int = 0

        # Incidents history
        self.audit_incidents: List[Dict[str, Any]] = []
        self.session_start_time: float = time.time()
        self.frames_received = 0
        self.last_frame_at = self.session_start_time
        self.monitoring_gap_seconds = 0.0

    def update(
        self,
        instant_violations: Dict[str, bool],
        now: float = None,
        details: Dict[str, str] = None
    ) -> Dict[str, Any]:
        """
        Updates the tracker with instant violation states from current frame.
        Returns:
            {
                "status": "NORMAL" | "WARNING" | "PENALTY",
                "active_alerts": [...],
                "penalty_occurred": bool,
                "penalty_deduction": float,
                "current_integrity_score": float,
                "total_penalties_count": int
            }
        """
        if now is None:
            now = time.time()
        details = details or {}
        if now - self.last_frame_at > 3.0:
            self.monitoring_gap_seconds += now - self.last_frame_at
        self.frames_received += 1
        self.last_frame_at = now

        active_alerts = []
        penalty_occurred_this_frame = False
        deduction_this_frame = 0.0
        penalty_events = []

        for rule_key, is_violating in instant_violations.items():
            if is_violating:
                message = details.get(rule_key) or VIOLATION_VIETNAMESE_MESSAGES.get(rule_key, "Phát hiện vi phạm quy chế")
                if rule_key not in self.violation_start:
                    self.violation_start[rule_key] = now
                self.last_violation_time[rule_key] = now
                duration = now - self.violation_start[rule_key]
                warn_threshold = self.rule_warning_seconds.get(rule_key, self.warning_seconds)

                # Determine stage
                if duration >= self.penalty_seconds:
                    # Stage 2: PENALTY
                    active_alerts.append({
                        "rule": rule_key,
                        "message": message,
                        "stage": "penalty",
                        "duration": round(duration, 1)
                    })

                    # Check if we should deduct score (deduct once every penalty_reoccurrence_seconds)
                    last_deduct = self.last_penalty_deduction_time.get(rule_key, 0.0)
                    if (now - last_deduct) >= self.penalty_reoccurrence_seconds and (now - self.last_global_penalty_time) >= self.penalty_reoccurrence_seconds:
                        self.last_penalty_deduction_time[rule_key] = now
                        before = self.integrity_score
                        self.integrity_score = max(0.0, self.integrity_score - self.penalty_rate)
                        deducted = round(before - self.integrity_score, 1)
                        if deducted <= 0:
                            continue
                        self.last_global_penalty_time = now
                        self.total_penalties_count += 1
                        penalty_occurred_this_frame = True
                        deduction_this_frame += deducted

                        incident = {
                            "timestamp": round(now - self.session_start_time, 1),
                            "stage": "penalty",
                            "rule": rule_key,
                            "message": message,
                            "duration": round(duration, 1),
                            "deduction": deducted,
                            "integrity_score_at_time": self.integrity_score
                        }
                        self.audit_incidents.append(incident)
                        penalty_events.append(incident)

                elif duration >= warn_threshold:
                    # Stage 1: WARNING
                    active_alerts.append({
                        "rule": rule_key,
                        "message": message,
                        "stage": "warning",
                        "duration": round(duration, 1)
                    })
                    # Track warning count once per episode
                    if rule_key not in self.warned_rules:
                        self.total_warnings_count += 1
                        self.warned_rules.add(rule_key)
                        self.audit_incidents.append({
                            "timestamp": round(now - self.session_start_time, 1),
                            "stage": "warning",
                            "rule": rule_key,
                            "message": message,
                            "duration": round(duration, 1),
                            "deduction": 0.0,
                            "integrity_score_at_time": self.integrity_score,
                        })

            else:
                # Not currently violating: check grace period
                last_time = self.last_violation_time.get(rule_key, 0.0)
                if (now - last_time) > self.grace_seconds:
                    self.violation_start.pop(rule_key, None)
                    self.last_violation_time.pop(rule_key, None)
                    self.last_penalty_deduction_time.pop(rule_key, None)
                    self.warned_rules.discard(rule_key)

        # Calculate overall status
        has_penalty = any(a["stage"] == "penalty" for a in active_alerts)
        has_warning = any(a["stage"] == "warning" for a in active_alerts)

        if has_penalty:
            status = "PENALTY"
        elif has_warning:
            status = "WARNING"
        else:
            status = "NORMAL"

        return {
            "status": status,
            "active_alerts": active_alerts,
            "penalty_occurred": penalty_occurred_this_frame,
            "penalty_deduction": deduction_this_frame,
            "penalty_events": penalty_events,
            "current_integrity_score": round(self.integrity_score, 1),
            "total_penalties_count": self.total_penalties_count
        }

    def get_audit_report(self) -> Dict[str, Any]:
        """Generates the final integrity audit transcript."""
        now = time.time()
        duration_total = round(now - self.session_start_time, 1)

        breakdown: Dict[str, int] = {}
        deductions: Dict[str, float] = {}
        for inc in self.audit_incidents:
            rule = inc.get("rule", "unknown")
            if inc.get("stage") == "penalty":
                breakdown[rule] = breakdown.get(rule, 0) + 1
                deductions[rule] = round(deductions.get(rule, 0.0) + inc.get("deduction", self.penalty_rate), 1)

        score = round(self.integrity_score, 1)
        if score >= 90.0:
            rating = "XUẤT SẮC"
        elif score >= 70.0:
            rating = "ĐẠT CHUẨN"
        else:
            rating = "CẦN CHÚ Ý"

        return {
            "session_duration_seconds": duration_total,
            "monitoring_available": self.frames_received > 0,
            "monitoring_complete": self.frames_received > 0 and now - self.last_frame_at <= 5 and self.monitoring_gap_seconds < 5,
            "monitoring_gap_seconds": self.monitoring_gap_seconds,
            "total_warnings": self.total_warnings_count,
            "total_penalties": self.total_penalties_count,
            "final_integrity_score": score,
            "violations_breakdown": breakdown,
            "deductions_breakdown": deductions,
            "conduct_rating": rating,
            "incidents": self.audit_incidents,
            "recent_incidents": self.audit_incidents[-20:]
        }

    def reset(self):
        """Resets the tracker for a new session."""
        self.session_start_time = time.time()
        self.violation_start.clear()
        self.last_violation_time.clear()
        self.last_penalty_deduction_time.clear()
        self.last_global_penalty_time = 0.0
        self.warned_rules.clear()
        self.integrity_score = 100.0
        self.total_penalties_count = 0
        self.total_warnings_count = 0
        self.audit_incidents.clear()
        self.frames_received = 0
        self.last_frame_at = time.time()
        self.monitoring_gap_seconds = 0.0
