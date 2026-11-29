from typing import List, Dict, Optional, Tuple, Any
from pydantic import BaseModel, Field


class ProctorConfigModel(BaseModel):
    score_threshold: float = Field(0.5, description="Ngưỡng tin cậy nhận diện khuôn mặt")
    nms_threshold: float = Field(0.3, description="Ngưỡng NMS")
    max_edge_yunet: int = Field(640, description="Kích thước cạnh tối đa nạp vào YuNet")
    max_pose_angle: float = Field(30.0, description="Góc quay đầu tối đa cho phép (độ)")
    warning_duration_seconds: float = Field(5.0, description="Thời gian vi phạm liên tục trước khi cảnh báo")
    penalty_duration_seconds: float = Field(10.0, description="Thời gian vi phạm liên tục trước khi trừ điểm")
    penalty_rate: float = Field(10.0, description="Tỉ lệ trừ điểm trung thực cho mỗi chu kỳ vi phạm kéo dài (%)")
    blur_threshold: float = Field(65.0, description="Ngưỡng phương sai Laplacian đánh giá mờ ảnh")
    underexposure_threshold: float = Field(48.0, description="Ngưỡng độ sáng khuôn mặt đánh giá thiếu sáng")
    overexposure_threshold: float = Field(215.0, description="Ngưỡng độ sáng khuôn mặt đánh giá thừa sáng")
    backlight_diff_threshold: float = Field(55.0, description="Độ chênh lệch độ sáng nền và mặt đánh giá ngược sáng")
    border_margin_px: int = Field(20, description="Khoảng cách an toàn mép khung hình (px)")


class FaceDetectionData(BaseModel):
    bbox: List[int] = Field(..., description="[x, y, w, h] trong toạ độ khung hình gốc")
    landmarks: List[List[int]] = Field(..., description="5 điểm mốc [[x, y], ...] trong toạ độ gốc")
    score: float = Field(..., description="Độ tin cậy của khuôn mặt")


class HeadPoseData(BaseModel):
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


class ImageQualityData(BaseModel):
    is_blurred: bool = False
    blur_variance: float = 0.0
    is_underexposed: bool = False
    face_luminance: float = 0.0
    is_backlight: bool = False
    backlight_diff: float = 0.0
    is_overexposed: bool = False


class ActiveAlertItem(BaseModel):
    rule: str
    message: str
    stage: str = Field(..., description="'warning' (5s+) hoặc 'penalty' (10s+)")
    duration: float


class ProctorFrameResponse(BaseModel):
    status: str = Field(..., description="'NORMAL' | 'WARNING' | 'PENALTY'")
    timestamp: float
    server_fps: float = 0.0
    faces_count: int = 0
    primary_face: Optional[FaceDetectionData] = None
    all_faces: List[FaceDetectionData] = []
    pose: HeadPoseData = Field(default_factory=HeadPoseData)
    quality: ImageQualityData = Field(default_factory=ImageQualityData)
    active_alerts: List[ActiveAlertItem] = []
    instant_violations: Dict[str, str] = Field(default_factory=dict)
    penalty_occurred: bool = False
    penalty_deduction: float = 0.0
    penalty_events: List[Dict[str, Any]] = Field(default_factory=list)
    current_integrity_score: float = 100.0
    total_penalties_count: int = 0
    frame_size: List[int] = [0, 0]


class ProctorAuditIncident(BaseModel):
    timestamp: float
    stage: str
    rule: str
    message: str
    duration: float
    deduction: float = 0.0
    integrity_score_at_time: float


class ProctorAuditReport(BaseModel):
    session_duration_seconds: float
    monitoring_available: bool = False
    monitoring_complete: bool = False
    monitoring_gap_seconds: float = 0.0
    total_warnings: int
    total_penalties: int
    final_integrity_score: float
    violations_breakdown: Dict[str, int]
    deductions_breakdown: Dict[str, float] = Field(default_factory=dict)
    conduct_rating: str  # 'XUẤT SẮC' | 'ĐẠT CHUẨN' | 'CẦN CHÚ Ý'
    recent_incidents: List[ProctorAuditIncident]
    incidents: List[ProctorAuditIncident] = Field(default_factory=list)
