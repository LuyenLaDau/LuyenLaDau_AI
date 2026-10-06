"""
Face Proctor Engine based on OpenCV YuNet and SolvePnP Head Pose.
Includes downscaling, landmark geometry & texture analysis to detect face occlusion/hand coverage,
and image quality checks (blur, underexposure, backlight).
"""

import os
import math
import time
import logging
from typing import Dict, List, Tuple, Optional, Any
import cv2
import numpy as np

from app.domains.proctor.schemas import ProctorConfigModel
from app.domains.proctor.tracker import TwoStageViolationTracker

logger = logging.getLogger(__name__)


class FaceProctorEngine:
    def __init__(self, config: Optional[ProctorConfigModel] = None, model_path: Optional[str] = None):
        self.config = config or ProctorConfigModel()

        # Determine model path
        if model_path is None:
            # Look in LuyenLaDau_AI/models first
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            candidate_paths = [
                os.path.join(base_dir, "models", "face_detection_yunet_2023mar.onnx"),
                os.path.join(base_dir, "face_detection_yunet_2023mar.onnx"),
                os.path.join(os.path.dirname(__file__), "face_detection_yunet_2023mar.onnx"),
            ]
            for cp in candidate_paths:
                if os.path.exists(cp):
                    model_path = cp
                    break

        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Không tìm thấy file mô hình YuNet tại: {model_path}. "
                "Vui lòng đảm bảo file face_detection_yunet_2023mar.onnx tồn tại trong thư mục models."
            )

        self.model_path = model_path
        self.detector = cv2.FaceDetectorYN.create(
            model=self.model_path,
            config="",
            input_size=(320, 320),
            score_threshold=self.config.score_threshold,
            nms_threshold=self.config.nms_threshold,
            top_k=5000
        )

        self.tracker = TwoStageViolationTracker(
            warning_seconds=self.config.warning_duration_seconds,
            penalty_seconds=self.config.penalty_duration_seconds,
            penalty_rate=self.config.penalty_rate
        )

        # 3D Anthropometric model points for 5 facial landmarks (in mm):
        # [Right Eye, Left Eye, Nose Tip, Right Mouth, Left Mouth]
        # (Screen left = subject's right)
        self.model_points_3d = np.array([
            [-35.0, -30.0, 30.0],  # Right Eye
            [35.0, -30.0, 30.0],   # Left Eye
            [0.0, 0.0, 0.0],       # Nose Tip
            [-25.0, 35.0, 20.0],   # Right Mouth Corner
            [25.0, 35.0, 20.0]     # Left Mouth Corner
        ], dtype=np.float64)

    def preprocess_and_downscale(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Formulated downscale:
        delta = 640 / max(width, height)
        target = (width * delta, height * delta)
        """
        orig_h, orig_w = frame.shape[:2]
        max_edge = max(orig_w, orig_h)

        if max_edge > self.config.max_edge_yunet:
            delta = float(self.config.max_edge_yunet) / float(max_edge)
            target_w = int(orig_w * delta)
            target_h = int(orig_h * delta)
            scaled_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        else:
            delta = 1.0
            target_w, target_h = orig_w, orig_h
            scaled_frame = frame

        return scaled_frame, delta, (target_w, target_h)

    def estimate_head_pose(
        self,
        landmarks: List[List[int]],
        frame_w: int,
        frame_h: int
    ) -> Tuple[float, float, float]:
        """
        Calculates Euler angles (yaw, pitch, roll in degrees) via SolvePnP.
        """
        image_points = np.array(landmarks, dtype=np.float64).reshape(5, 2)
        focal_length = frame_w
        center = (frame_w / 2.0, frame_h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success = False
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)

        try:
            if hasattr(cv2, 'SOLVEPNP_SQPNP'):
                success, rvec, tvec = cv2.solvePnP(
                    self.model_points_3d, image_points, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_SQPNP
                )
            if not success:
                success, rvec, tvec = cv2.solvePnP(
                    self.model_points_3d, image_points, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_EPNP
                )
        except Exception:
            pass

        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        if sy > 1e-6:
            pitch = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
            yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
            roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
        else:
            pitch = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
            yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
            roll = 0.0

        return yaw, pitch, roll

    def check_face_occlusion(
        self,
        frame: np.ndarray,
        bbox: List[int],
        landmarks: List[List[int]]
    ) -> Tuple[bool, str]:
        """
        Enhanced Occlusion Detection (Hands covering face, masks, sunglasses, object blockage).
        Fixes the bug where hand coverage falsely triggered head pose angle warnings.
        """
        orig_h, orig_w = frame.shape[:2]
        x, y, w, h = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(orig_w, x + w), min(orig_h, y + h)

        if (x2 - x1) < 30 or (y2 - y1) < 30:
            return True, "Khuôn mặt quá nhỏ hoặc bị che khuất"

        face_roi = frame[y1:y2, x1:x2]
        roi_h, roi_w = face_roi.shape[:2]

        # Landmark order: 0: R_Eye, 1: L_Eye, 2: Nose, 3: R_Mouth, 4: L_Mouth
        r_eye = landmarks[0]
        l_eye = landmarks[1]
        nose = landmarks[2]
        r_mouth = landmarks[3]
        l_mouth = landmarks[4]

        # 1. Geometric Plausibility Check (Eye distance vs Nose-to-Mouth vs Mouth Width)
        eye_dist = math.hypot(l_eye[0] - r_eye[0], l_eye[1] - r_eye[1])
        mouth_dist = math.hypot(l_mouth[0] - r_mouth[0], l_mouth[1] - r_mouth[1])
        mouth_center = ((r_mouth[0] + l_mouth[0]) / 2.0, (r_mouth[1] + l_mouth[1]) / 2.0)
        nose_mouth_dist = math.hypot(mouth_center[0] - nose[0], mouth_center[1] - nose[1])

        # Eyes or mouth collapsed (landmarks drifting into each other when hand covers)
        if eye_dist < 12.0:
            return True, "Vùng mắt bị che khuất"

        if mouth_dist < 8.0:
            return True, "Vùng miệng bị che khuất"

        # Nose to mouth ratio: in human faces, nose-to-mouth distance is proportional to eye distance
        if eye_dist > 15.0:
            ratio_nm = nose_mouth_dist / eye_dist
            if ratio_nm < 0.20:
                # Hand covering lower face pushing mouth landmarks upwards
                return True, "Vùng miệng hoặc cằm bị che khuất"

        # Eye-to-mouth vertical symmetry comparison
        r_eye_mouth = math.hypot(r_mouth[0] - r_eye[0], r_mouth[1] - r_eye[1])
        l_eye_mouth = math.hypot(l_mouth[0] - l_eye[0], l_mouth[1] - l_eye[1])
        if r_eye_mouth > 10 and l_eye_mouth > 10:
            asymmetry_ratio = max(r_eye_mouth, l_eye_mouth) / max(0.1, min(r_eye_mouth, l_eye_mouth))
            # Severe vertical asymmetry suggests one side of face is covered by hand
            if asymmetry_ratio > 2.2:
                return True, "Một bên mặt bị che khuất"

        # 2. Nose centering check relative to eyes
        eye_mid_x = (r_eye[0] + l_eye[0]) / 2.0
        eye_mid_y = (r_eye[1] + l_eye[1]) / 2.0
        eye_span = max(1.0, eye_dist)
        nose_offset_ratio = abs(nose[0] - eye_mid_x) / eye_span
        if nose_offset_ratio > 0.8:
            return True, "Khuôn mặt bị che một phần hoặc biến dạng"

        # 3. Hand edge & texture density check on lower half of face
        # When a hand is placed over the mouth/chin, it introduces dense horizontal/diagonal edges
        lower_face_y = int(roi_h * 0.55)
        lower_face_roi = face_roi[lower_face_y:, :]
        if lower_face_roi.size > 0:
            lower_gray = cv2.cvtColor(lower_face_roi, cv2.COLOR_BGR2GRAY)
            # Sobel horizontal and vertical gradients
            sobelx = cv2.Sobel(lower_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(lower_gray, cv2.CV_64F, 0, 1, ksize=3)
            edge_energy = np.mean(np.sqrt(sobelx**2 + sobely**2))

            # Normal smooth lower face has low edge energy; fingers crossing face increase edge energy sharply
            if edge_energy > 75.0 and ratio_nm < 0.35:
                return True, "Phát hiện bàn tay che vùng mặt"

        # 4. Mask / Cloth check (HSV skin ratio check)
        hsv_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 20, 45], dtype=np.uint8)
        upper_skin = np.array([25, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv_face, lower_skin, upper_skin)

        upper_skin_ratio = np.mean(skin_mask[:int(roi_h * 0.5), :] > 0)
        lower_skin_ratio = np.mean(skin_mask[int(roi_h * 0.65):, :] > 0)
        if upper_skin_ratio > 0.35 and lower_skin_ratio < 0.12:
            return True, "Phát hiện khẩu trang hoặc vật che nửa mặt dưới"

        return False, ""

    def check_image_quality(
        self,
        frame: np.ndarray,
        primary_face: Optional[Dict[str, Any]]
    ) -> Dict[str, Tuple[bool, float]]:
        """
        Evaluates frame for blur, underexposure, and backlight.
        """
        frame_h, frame_w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Blur evaluation
        if primary_face is not None:
            bx, by, bw, bh = primary_face["bbox"]
            bx1, by1 = max(0, bx), max(0, by)
            bx2, by2 = min(frame_w, bx + bw), min(frame_h, by + bh)
            eval_gray = gray[by1:by2, bx1:bx2]
        else:
            cx1, cy1 = int(frame_w * 0.25), int(frame_h * 0.25)
            cx2, cy2 = int(frame_w * 0.75), int(frame_h * 0.75)
            eval_gray = gray[cy1:cy2, cx1:cx2]

        blur_val = float(cv2.Laplacian(eval_gray, cv2.CV_64F).var()) if eval_gray.size > 0 else 0.0
        is_blurred = blur_val < self.config.blur_threshold

        # 2. Lighting & Exposure
        mean_frame_lum = float(np.mean(gray))

        if primary_face is not None:
            bx, by, bw, bh = primary_face["bbox"]
            bx1, by1 = max(0, bx), max(0, by)
            bx2, by2 = min(frame_w, bx + bw), min(frame_h, by + bh)
            face_roi_gray = gray[by1:by2, bx1:bx2]
            mean_face_lum = float(np.mean(face_roi_gray)) if face_roi_gray.size > 0 else mean_frame_lum

            mask = np.ones((frame_h, frame_w), dtype=bool)
            mask[by1:by2, bx1:bx2] = False
            mean_bg_lum = float(np.mean(gray[mask])) if np.any(mask) else mean_frame_lum
        else:
            mean_face_lum = mean_frame_lum
            mean_bg_lum = mean_frame_lum

        is_underexposed = (mean_face_lum < self.config.underexposure_threshold)
        is_overexposed = (mean_face_lum > self.config.overexposure_threshold)

        # Backlight: background is bright while face is dark
        is_backlight = (
            (mean_bg_lum - mean_face_lum > self.config.backlight_diff_threshold and mean_face_lum < 95.0) or
            (mean_bg_lum > 185.0 and mean_face_lum < 85.0)
        )

        return {
            "blur": (is_blurred, round(blur_val, 1)),
            "underexposure": (is_underexposed, round(mean_face_lum, 1)),
            "backlight": (is_backlight or is_overexposed, round(mean_bg_lum - mean_face_lum, 1))
        }

    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> Dict[str, Any]:
        """
        Executes complete pipeline on a single frame.
        """
        if timestamp is None:
            timestamp = time.time()

        orig_h, orig_w = frame.shape[:2]

        # 1. Formula-based downscale
        scaled_frame, delta, (scaled_w, scaled_h) = self.preprocess_and_downscale(frame)

        # 2. YuNet Detection
        self.detector.setInputSize((scaled_w, scaled_h))
        _, raw_faces = self.detector.detect(scaled_frame)

        detected_faces = []
        if raw_faces is not None:
            for row in raw_faces:
                bbox_scaled = row[0:4]
                landmarks_scaled = row[4:14].reshape(5, 2)
                score = float(row[14])

                # Map back to original coordinate system
                bbox_orig = [
                    int(round(bbox_scaled[0] / delta)),
                    int(round(bbox_scaled[1] / delta)),
                    int(round(bbox_scaled[2] / delta)),
                    int(round(bbox_scaled[3] / delta))
                ]
                landmarks_orig = [
                    [int(round(pt[0] / delta)), int(round(pt[1] / delta))]
                    for pt in landmarks_scaled
                ]

                detected_faces.append({
                    "bbox": bbox_orig,
                    "landmarks": landmarks_orig,
                    "score": round(score, 3)
                })

        # Sort faces by bounding box area (largest first)
        detected_faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
        num_faces = len(detected_faces)
        primary_face = detected_faces[0] if num_faces > 0 else None

        # 3. Violation checks
        instant_violations = {
            "no_face": False,
            "multiple_faces": False,
            "out_of_bounds": False,
            "occlusion": False,
            "head_pose": False,
            "underexposure": False,
            "backlight": False,
            "blur": False
        }

        pose_info = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        # Check face presence
        if num_faces == 0:
            instant_violations["no_face"] = True
        elif num_faces > 1:
            instant_violations["multiple_faces"] = True

        if primary_face is not None:
            fx, fy, fw, fh = primary_face["bbox"]
            margin = self.config.border_margin_px

            # Check border bounds
            if (fx < margin) or (fy < margin) or (fx + fw > orig_w - margin) or (fy + fh > orig_h - margin):
                instant_violations["out_of_bounds"] = True

            # First: check face occlusion & hand coverage
            is_occ, occ_msg = self.check_face_occlusion(
                frame, primary_face["bbox"], primary_face["landmarks"]
            )
            if is_occ:
                instant_violations["occlusion"] = True

            # Second: estimate head pose
            yaw, pitch, roll = self.estimate_head_pose(
                primary_face["landmarks"], orig_w, orig_h
            )
            pose_info = {
                "yaw": round(yaw, 1),
                "pitch": round(pitch, 1),
                "roll": round(roll, 1)
            }

            # PRIORITY GATING: If face is occluded or hand covers face, DO NOT trigger head_pose warning!
            # Distorted landmarks artificially inflate SolvePnP angles.
            if not is_occ:
                max_angle = self.config.max_pose_angle
                if (abs(yaw) > max_angle) or (abs(pitch) > max_angle) or (abs(roll) > max_angle):
                    instant_violations["head_pose"] = True

        # 4. Check environmental quality
        quality_res = self.check_image_quality(frame, primary_face)
        instant_violations["blur"] = quality_res["blur"][0]
        instant_violations["underexposure"] = quality_res["underexposure"][0]
        instant_violations["backlight"] = quality_res["backlight"][0]

        # 5. Two-Stage Violation Tracker (5s Warning / 10s Penalty)
        tracker_res = self.tracker.update(instant_violations, now=timestamp)

        return {
            "status": tracker_res["status"],
            "timestamp": timestamp,
            "faces_count": num_faces,
            "primary_face": primary_face,
            "all_faces": detected_faces,
            "pose": pose_info,
            "quality": {
                "is_blurred": quality_res["blur"][0],
                "blur_variance": quality_res["blur"][1],
                "is_underexposed": quality_res["underexposure"][0],
                "face_luminance": quality_res["underexposure"][1],
                "is_backlight": quality_res["backlight"][0],
                "backlight_diff": quality_res["backlight"][1]
            },
            "active_alerts": tracker_res["active_alerts"],
            "penalty_occurred": tracker_res["penalty_occurred"],
            "penalty_deduction": tracker_res["penalty_deduction"],
            "current_integrity_score": tracker_res["current_integrity_score"],
            "total_penalties_count": tracker_res["total_penalties_count"],
            "frame_size": [orig_w, orig_h]
        }
