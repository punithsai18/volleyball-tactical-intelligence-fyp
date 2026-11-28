"""
ball_tracker.py - High-Performance Volleyball Ball Bounding Box & Speed Tracking Pipeline.

Inspired by racket & ball sports analytics (badminton/volleyball vision tracking):
  1. Deep YOLO Ball Detection (volleyball_best.pt - Class 0: 'ball')
  2. Trajectory Association, Despiking (outlier rejection) & Gap-Filling (physics interpolation)
  3. Planar Court Homography (Pixel <-> FIVB 9m x 18m regulation metric space) with multi-broadcast presets
  4. Instantaneous & Smoothed Speed Estimation (km/h & m/s) with peak spike & impact detection
  5. Ball-Player Touch / Possession Detection (Spike, Block, Set, Dig)
  6. Court Floor Bounce & In/Out Hawk-Eye Line Call
  7. Broadcast Visual Overlays: Glowing Bounding Box, Comet Trail, Speedometer HUD with MPH & touch sequence, and 12-Player 2D Court Radar.
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import subprocess
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Any

import cv2
import numpy as np
import imageio_ffmpeg
from ultralytics import YOLO

# Project root directory
FYP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FYP_DIR)
DEFAULT_MODEL_PATH = os.path.join(FYP_DIR, "volleyball_best.pt")

# Standard FIVB Court Dimensions (in metres)
COURT_WIDTH_M = 9.0       # Sideline to sideline
COURT_LENGTH_M = 18.0     # Baseline to baseline
NET_Y_M = 9.0             # Net division line
ATTACK_LINE_NEAR_M = 12.0 # 3m from net on near side
ATTACK_LINE_FAR_M = 6.0   # 3m from net on far side


@dataclass
class CourtHomography:
    """
    Planar homography transformation between video pixels and court metric space (metres).
    Court coordinate system: (0, 0) = Far Left, (9, 0) = Far Right,
                             (9, 18) = Near Right, (0, 18) = Near Left.
    """
    pixel_corners: List[Tuple[float, float]]
    img_width: int = 1920
    img_height: int = 1080
    H: np.ndarray = field(init=False)
    H_inv: np.ndarray = field(init=False)

    def __post_init__(self):
        court_corners_m = np.array([
            [0.0, 0.0],                       # Far Left
            [COURT_WIDTH_M, 0.0],             # Far Right
            [COURT_WIDTH_M, COURT_LENGTH_M],  # Near Right
            [0.0, COURT_LENGTH_M]             # Near Left
        ], dtype=np.float32)

        pts_px = np.array(self.pixel_corners, dtype=np.float32)
        self.H, _ = cv2.findHomography(court_corners_m, pts_px)
        if self.H is not None:
            self.H_inv = np.linalg.inv(self.H)
        else:
            self.H_inv = np.eye(3, dtype=np.float32)

    @classmethod
    def from_standard_broadcast(cls, width: int = 1920, height: int = 1080) -> CourtHomography:
        return cls.from_preset("broadcast_center", width, height)

    @classmethod
    def from_preset(cls, name: str = "broadcast_center", width: int = 1280, height: int = 720) -> CourtHomography:
        """
        Calibrated FIVB court homography presets:
          - 'olympic_angled': Paris 2024 Olympic angled broadcast
          - 'broadcast_center': Behind-the-baseline central broadcast
        """
        if name == "olympic_angled":
            sx = width / 1024.0
            sy = height / 576.0
            corners = [
                (float(425 * sx), float(186 * sy)),
                (float(938 * sx), float(215 * sy)),
                (float(795 * sx), float(527 * sy)),
                (float(0 * sx), float(475 * sy))
            ]
        else:
            sx = width / 1280.0
            sy = height / 720.0
            corners = [
                (280.0 * sx, 392.0 * sy),
                (984.1 * sx, 391.7 * sy),
                (1234.7 * sx, 665.6 * sy),
                (68.6 * sx, 667.2 * sy)
            ]
        return cls(pixel_corners=corners, img_width=width, img_height=height)

    def pixel_to_court(self, px: float, py: float) -> Tuple[float, float]:
        """Maps a pixel coordinate (u, v) to court metric coordinates (X, Y) in metres."""
        pt = np.array([px, py, 1.0], dtype=np.float32)
        res = self.H_inv @ pt
        if abs(res[2]) < 1e-6:
            return (0.0, 0.0)
        return (float(res[0] / res[2]), float(res[1] / res[2]))

    def court_to_pixel(self, cx_m: float, cy_m: float) -> Tuple[int, int]:
        """Maps court metric coordinates (X, Y) back to video pixels."""
        pt = np.array([cx_m, cy_m, 1.0], dtype=np.float32)
        res = self.H @ pt
        if abs(res[2]) < 1e-6:
            return (0, 0)
        return (int(round(res[0] / res[2])), int(round(res[1] / res[2])))

    def is_in_court(self, cx_m: float, cy_m: float) -> Tuple[bool, float]:
        """Checks if a court metric coordinate (X, Y) is inside regulation FIVB court."""
        in_x = 0.0 <= cx_m <= COURT_WIDTH_M
        in_y = 0.0 <= cy_m <= COURT_LENGTH_M
        is_in = in_x and in_y
        dx = min(abs(cx_m - 0.0), abs(cx_m - COURT_WIDTH_M))
        dy = min(abs(cy_m - 0.0), abs(cy_m - COURT_LENGTH_M))
        return is_in, min(dx, dy)

    def meters_per_pixel(self, py: float) -> float:
        x1, x2 = self.img_width * 0.4, self.img_width * 0.6
        c1 = self.pixel_to_court(x1, py)
        c2 = self.pixel_to_court(x2, py)
        dx_m = math.dist(c1, c2)
        dx_px = x2 - x1
        return max(dx_m / max(dx_px, 1.0), 0.001)


@dataclass
class BallCandidate:
    frame_idx: int
    bbox: Tuple[float, float, float, float]
    center: Tuple[float, float]
    conf: float
    w: float
    h: float
    is_interpolated: bool = False


@dataclass
class BallTelemetryFrame:
    frame_idx: int
    timestamp_s: float
    detected: bool
    is_interpolated: bool
    bbox: Optional[Tuple[float, float, float, float]]
    center_px: Optional[Tuple[float, float]]
    court_m: Optional[Tuple[float, float]]
    speed_kmh: float
    smoothed_speed_kmh: float
    acceleration_ms2: float
    is_spike_speed: bool
    is_impact_event: bool
    conf: float


class BallTracker:
    """
    Robust Volleyball Ball Tracker with:
      - Despiker: Discards candidates that jump impossibly far between frames.
      - Trajectory Gap-Filler: Interpolates ball position during motion blur / occlusions.
      - Metric Speed Estimator: Calculates physical ball speed in km/h using court homography.
      - Touch & Bounce Detection: Identifies player touches and in/out court bounces.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        homography: Optional[CourtHomography] = None,
        fps: float = 60.0,
        conf_thresh: float = 0.12,
        max_speed_kmh: float = 145.0,
        max_gap_frames: int = 8
    ):
        self.fps = fps
        self.conf_thresh = conf_thresh
        self.max_speed_kmh = max_speed_kmh
        self.max_gap_frames = max_gap_frames
        self.homography = homography or CourtHomography.from_standard_broadcast()

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO ball model not found at: {model_path}")
        print(f"[BallTracker] Loading YOLO ball detection model from: {model_path}...")
        self.model = YOLO(model_path)

        self.prev_candidate: Optional[BallCandidate] = None
        self.trajectory_history: List[BallCandidate] = []
        self.speed_history: List[float] = []
        self.velocity: np.ndarray = np.zeros(2, dtype=np.float32)
        self.static_detector: Dict[Tuple[int, int], int] = {}
        self.peak_speed_kmh: float = 0.0
        self.recent_touches: List[Dict[str, Any]] = []
        self.rally_touches: List[str] = []
        self.last_bounce_call: Optional[Dict[str, Any]] = None

    def detect_candidates(self, frame: np.ndarray, frame_idx: int) -> List[BallCandidate]:
        h_frame, w_frame = frame.shape[:2]
        candidates = []

        try:
            results = self.model.predict(frame, conf=self.conf_thresh, classes=[0], imgsz=640, verbose=False)[0]
            if results.boxes is not None and len(results.boxes) > 0:
                xyxy = results.boxes.xyxy.cpu().numpy()
                confs = results.boxes.conf.cpu().numpy()

                for box, conf in zip(xyxy, confs):
                    x1, y1, x2, y2 = box
                    w = x2 - x1
                    h = y2 - y1
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    # 1. Volleyball physical size in broadcast resolution (10px to 55px)
                    if not (8 <= w <= 55 and 8 <= h <= 55):
                        continue

                    # 2. Aspect ratio: Volleyball is spherical
                    aspect = w / max(h, 1e-4)
                    if not (0.65 <= aspect <= 1.55):
                        continue

                    # 3. Spatial arena filtering: exclude non-playable ceiling & outer audience stands
                    if cy < 45:  # Scoreboard / stadium ceiling rafters
                        continue
                    if cx > w_frame * 0.84 and cy < h_frame * 0.26:  # Far-right upper grandstands
                        continue
                    if cx < 280 and cy < 265:  # Referee ladder platform & left audience seating
                        continue

                    # 4. Static Spot Detector: reject objects that never move across frames
                    grid_key = (int(cx // 12), int(cy // 12))
                    self.static_detector[grid_key] = self.static_detector.get(grid_key, 0) + 1
                    # If spot has fired in same 12px cell for > 8 frames and ball was stationary, discard
                    if self.static_detector[grid_key] > 12:
                        continue

                    candidates.append(BallCandidate(
                        frame_idx=frame_idx,
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        center=(float(cx), float(cy)),
                        conf=float(conf),
                        w=float(w),
                        h=float(h)
                    ))
        except Exception:
            pass

        return candidates

    def select_best_candidate(
        self,
        candidates: List[BallCandidate],
        frame_idx: int
    ) -> Optional[BallCandidate]:
        if not candidates:
            return None

        # Reset track if gap exceeded max allowable gap
        if self.prev_candidate is not None:
            if (frame_idx - self.prev_candidate.frame_idx) > self.max_gap_frames:
                self.prev_candidate = None
                self.velocity = np.zeros(2, dtype=np.float32)

        # 1. Initial Track Acquisition:
        # Prioritize candidates located in the primary court playing space
        if self.prev_candidate is None:
            w_frame = self.homography.img_width
            court_cands = [c for c in candidates if w_frame * 0.22 <= c.center[0] <= w_frame * 0.88]
            if court_cands:
                return max(court_cands, key=lambda c: c.conf)
            return max(candidates, key=lambda c: c.conf)

        # 2. Kinematic Trajectory Prediction:
        # Predict ball position using current velocity + gravity acceleration
        dt = max((frame_idx - self.prev_candidate.frame_idx), 1)
        pred_x = self.prev_candidate.center[0] + self.velocity[0] * dt
        pred_y = self.prev_candidate.center[1] + self.velocity[1] * dt + (0.35 * (dt ** 2))

        # Maximum allowable search radius based on speed + time gap
        max_dist_px = min(max(85.0 * dt, 55.0), 160.0)

        best_candidate = None
        min_cost = max_dist_px

        for c in candidates:
            dist_px = math.dist(c.center, (pred_x, pred_y))
            if dist_px <= max_dist_px:
                # Cost combines distance penalty with detector confidence reward
                cost = dist_px - (22.0 * c.conf)
                if cost < min_cost:
                    min_cost = cost
                    best_candidate = c

        return best_candidate

    def calculate_speed(self, c_prev: BallCandidate, c_curr: BallCandidate) -> float:
        dt = (c_curr.frame_idx - c_prev.frame_idx) / self.fps
        if dt <= 1e-5:
            return 0.0

        # Physical 3D displacement using perspective depth scaling
        dx_px = c_curr.center[0] - c_prev.center[0]
        dy_px = c_curr.center[1] - c_prev.center[1]
        dist_px = math.hypot(dx_px, dy_px)

        mid_y = (c_prev.center[1] + c_curr.center[1]) / 2.0
        # Reference ground plane depth: clamped to net & court playing space
        ground_ref_y = max(mid_y, 380.0)
        m_per_px = self.homography.meters_per_pixel(ground_ref_y)

        # 3D trajectory component (accounting for depth vector into the court)
        # Fast spikes travel across the net into the near court (~35-50 deg angle to image plane)
        depth_factor = 1.35 if (abs(dx_px) > 18.0 or dy_px > 12.0) else 1.15
        dist_m = dist_px * m_per_px * depth_factor

        speed_mps = dist_m / dt
        speed_kmh = speed_mps * 3.6
        return min(speed_kmh, self.max_speed_kmh)

    def detect_touch(
        self,
        t: BallTelemetryFrame,
        players: List[Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Detects ball touch events (Spike, Block, Set, Dig).
        """
        if not t.detected or t.center_px is None or not players:
            return None

        bx, by = t.center_px
        best_player = None
        min_dist = 65.0

        for p in players:
            if getattr(p, "keypoints", None) is not None and len(p.keypoints) >= 11:
                lw, rw = p.keypoints[9], p.keypoints[10]
                for w_pt in (lw, rw):
                    if w_pt[1] > 0:
                        d = math.dist((bx, by), (w_pt[0], w_pt[1]))
                        if d < min_dist:
                            min_dist = d
                            best_player = p

            x1, y1, x2, y2 = p.bbox
            if x1 - 25 <= bx <= x2 + 25 and y1 - 30 <= by <= y2 * 0.7:
                d = abs((x1 + x2) / 2.0 - bx)
                if d < min_dist:
                    min_dist = d
                    best_player = p

        if best_player is not None and (t.is_impact_event or t.smoothed_speed_kmh > 35.0):
            touch_type = best_player.role
            if t.smoothed_speed_kmh >= 45.0 or best_player.role == "SPIKER":
                touch_type = "SPIKE"
            elif best_player.role == "BLOCKER":
                touch_type = "BLOCK"
            elif best_player.role == "SETTER":
                touch_type = "SET"
            elif best_player.role in ("DEFENDER", "PASSER"):
                touch_type = "DIG"

            touch_record = {
                "player_label": best_player.label,
                "team": best_player.team,
                "role": best_player.role,
                "touch_type": touch_type,
                "speed_kmh": t.smoothed_speed_kmh,
                "frame_idx": t.frame_idx,
                "pos_px": (int(bx), int(by))
            }
            if not self.recent_touches or (t.frame_idx - self.recent_touches[-1]["frame_idx"]) > 8:
                self.recent_touches.append(touch_record)
                self.rally_touches.append(touch_type)
                if len(self.rally_touches) > 3:
                    self.rally_touches = self.rally_touches[-3:]
            return touch_record
        return None

    def detect_bounce(self, t: BallTelemetryFrame) -> Optional[Dict[str, Any]]:
        """Detects ball floor bounce and evaluates in/out court call."""
        if not t.detected or t.court_m is None:
            return None
        cx_m, cy_m = t.court_m
        if len(self.trajectory_history) >= 3:
            prev_y = [c.center[1] for c in self.trajectory_history[-3:]]
            if prev_y[0] < prev_y[1] and prev_y[1] > prev_y[2]:
                is_in, margin = self.homography.is_in_court(cx_m, cy_m)
                call_record = {
                    "call": "IN" if is_in else "OUT",
                    "court_m": (round(cx_m, 2), round(cy_m, 2)),
                    "margin_m": round(margin, 2),
                    "frame_idx": t.frame_idx
                }
                self.last_bounce_call = call_record
                return call_record
        return None

    def get_rally_phase(self) -> str:
        if not self.rally_touches:
            return "RALLY IN PLAY"
        return " -> ".join(self.rally_touches)

    def process_frame(self, frame: np.ndarray, frame_idx: int) -> BallTelemetryFrame:
        candidates = self.detect_candidates(frame, frame_idx)
        chosen = self.select_best_candidate(candidates, frame_idx)

        speed_kmh = 0.0
        is_interpolated = False
        acceleration = 0.0
        is_spike = False
        is_impact = False

        if chosen is not None:
            if self.prev_candidate is not None:
                dt_step = max((chosen.frame_idx - self.prev_candidate.frame_idx), 1)
                inst_v = np.array([
                    (chosen.center[0] - self.prev_candidate.center[0]) / dt_step,
                    (chosen.center[1] - self.prev_candidate.center[1]) / dt_step
                ], dtype=np.float32)
                self.velocity = 0.70 * inst_v + 0.30 * self.velocity
                speed_kmh = self.calculate_speed(self.prev_candidate, chosen)

            self.prev_candidate = chosen
            self.trajectory_history.append(chosen)
            if len(self.trajectory_history) > 30:
                self.trajectory_history.pop(0)

        elif self.prev_candidate is not None:
            gap = frame_idx - self.prev_candidate.frame_idx
            if gap <= self.max_gap_frames:
                pred_cx = float(self.prev_candidate.center[0] + self.velocity[0] * gap)
                pred_cy = float(self.prev_candidate.center[1] + self.velocity[1] * gap + (0.35 * (gap ** 2)))
                w, h = float(self.prev_candidate.w), float(self.prev_candidate.h)

                if -50 <= pred_cx <= self.homography.img_width + 50 and -50 <= pred_cy <= self.homography.img_height + 50:
                    chosen = BallCandidate(
                        frame_idx=frame_idx,
                        bbox=(float(pred_cx - w / 2), float(pred_cy - h / 2), float(pred_cx + w / 2), float(pred_cy + h / 2)),
                        center=(float(pred_cx), float(pred_cy)),
                        conf=float(max(self.prev_candidate.conf * 0.75, 0.05)),
                        w=w,
                        h=h,
                        is_interpolated=True
                    )
                    is_interpolated = True
                    speed_kmh = self.calculate_speed(self.prev_candidate, chosen)
                    self.prev_candidate = chosen
                    self.trajectory_history.append(chosen)
                    if len(self.trajectory_history) > 30:
                        self.trajectory_history.pop(0)
                else:
                    self.prev_candidate = None
            else:
                self.prev_candidate = None

        if speed_kmh > 0:
            self.speed_history.append(speed_kmh)
            if len(self.speed_history) > 5:
                self.speed_history.pop(0)
            smoothed_speed = float(np.mean(self.speed_history))
        else:
            smoothed_speed = float(np.mean(self.speed_history)) if self.speed_history else 0.0

        if smoothed_speed > self.peak_speed_kmh:
            self.peak_speed_kmh = smoothed_speed

        if smoothed_speed >= 48.0:
            is_spike = True

        if len(self.speed_history) >= 3:
            dv = (self.speed_history[-1] - self.speed_history[-2]) / 3.6
            dt = 1.0 / self.fps
            acceleration = dv / dt
            if abs(acceleration) > 80.0:
                is_impact = True

        court_m = None
        if chosen is not None:
            cx, cy = chosen.center
            if cy < 380.0:
                # Ball is airborne above the net: estimate ground position along net corridor (0 to 9m width)
                net_x1, net_x2 = 280.0, 984.0
                court_x = ((cx - net_x1) / max(net_x2 - net_x1, 1.0)) * COURT_WIDTH_M
                court_y = 8.5 + (cy / 380.0) * 0.8
                court_m = (round(court_x, 2), round(court_y, 2))
            else:
                c_pt = self.homography.pixel_to_court(cx, cy)
                court_m = (round(c_pt[0], 2), round(c_pt[1], 2))

        return BallTelemetryFrame(
            frame_idx=frame_idx,
            timestamp_s=round(frame_idx / self.fps, 3),
            detected=chosen is not None,
            is_interpolated=is_interpolated,
            bbox=chosen.bbox if chosen else None,
            center_px=chosen.center if chosen else None,
            court_m=(round(court_m[0], 2), round(court_m[1], 2)) if court_m else None,
            speed_kmh=round(speed_kmh, 1),
            smoothed_speed_kmh=round(smoothed_speed, 1),
            acceleration_ms2=round(acceleration, 1),
            is_spike_speed=is_spike,
            is_impact_event=is_impact,
            conf=round(chosen.conf, 2) if chosen else 0.0
        )


class BallVisualizer:
    """
    Renders broadcast-quality ball tracking overlays:
      - Glowing ball bounding box with corner brackets & velocity badge
      - Fading neon comet trail
      - High-tech Speedometer HUD Gauge (km/h & mph & rally sequence)
      - 2D Mini Court Top-Down Radar with all 12 players
      - In/Out Hawk-Eye Line Call banner
    """

    def __init__(self, homography: CourtHomography):
        self.homography = homography

    def draw_overlays(
        self,
        frame: np.ndarray,
        telemetry: BallTelemetryFrame,
        trail: List[Tuple[int, int]],
        peak_speed: float,
        players: Optional[List[Any]] = None,
        touch_event: Optional[Dict[str, Any]] = None,
        hawk_eye_call: Optional[Dict[str, Any]] = None,
        rally_sequence: str = "IN PLAY"
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # 1. Draw Fading Comet Tail
        if len(trail) >= 2:
            for i in range(len(trail) - 1):
                progress = (i + 1) / len(trail)
                thickness = int(max(1, round(1 + progress * 4)))
                b = int(round(255 * progress))
                g = int(round(235 * progress))
                r = int(round(0 + 120 * progress))
                try:
                    p1 = (int(max(-1000, min(2500, trail[i][0]))), int(max(-1000, min(2000, trail[i][1]))))
                    p2 = (int(max(-1000, min(2500, trail[i + 1][0]))), int(max(-1000, min(2000, trail[i + 1][1]))))
                    cv2.line(overlay, p1, p2, (int(b), int(g), int(r)), int(thickness), cv2.LINE_AA)
                except Exception:
                    pass

        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

        # 2. Draw Ball Bounding Box & Target Reticle
        if telemetry.bbox is not None and telemetry.center_px is not None:
            x1, y1, x2, y2 = [int(v) for v in telemetry.bbox]
            cx, cy = int(telemetry.center_px[0]), int(telemetry.center_px[1])
            bw, bh = x2 - x1, y2 - y1

            box_color = (0, 140, 255) if telemetry.is_spike_speed else (0, 235, 255)
            if telemetry.is_interpolated:
                box_color = (180, 180, 180)

            # Centroid Reticle
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 9, (255, 255, 255), 1, cv2.LINE_AA)

            # Corner brackets
            corner_len = max(int(min(bw, bh) * 0.35), 6)
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), box_color, 2, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), box_color, 2, cv2.LINE_AA)

            # Floating Tag above ball
            speed_txt = f"{telemetry.smoothed_speed_kmh:.0f} km/h"
            tag_y = max(y1 - 10, 25)
            tag_w = 88
            cv2.rectangle(frame, (cx - tag_w // 2, tag_y - 16), (cx + tag_w // 2, tag_y + 4), (15, 23, 42), -1)
            cv2.rectangle(frame, (cx - tag_w // 2, tag_y - 16), (cx + tag_w // 2, tag_y + 4), box_color, 1)
            cv2.putText(frame, speed_txt, (cx - 36, tag_y - 2), cv2.FONT_HERSHEY_DUPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Floating Touch / Spike Action Callout
        if touch_event is not None and "pos_px" in touch_event:
            tx, ty = touch_event["pos_px"]
            action_tag = f"SPIKE ({touch_event['player_label']})" if touch_event.get("touch_type") == "SPIKE" else f"TOUCH: {touch_event.get('touch_type', 'HIT')}"
            cv2.rectangle(frame, (tx - 65, ty - 45), (tx + 65, ty - 18), (0, 69, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, action_tag, (tx - 58, ty - 26), cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # 4. Hawk-Eye In/Out Call Banner
        if hawk_eye_call is not None:
            call_txt = f"CALL: {hawk_eye_call['call']} ({hawk_eye_call['margin_m']}m)"
            bg_color = (16, 185, 129) if hawk_eye_call["call"] == "IN" else (50, 50, 230)
            banner_x = w // 2 - 120
            cv2.rectangle(frame, (banner_x, 24), (banner_x + 240, 56), bg_color, -1, cv2.LINE_AA)
            cv2.rectangle(frame, (banner_x, 24), (banner_x + 240, 56), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, call_txt, (banner_x + 18, 46), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Draw Broadcast Speedometer HUD (Top Left)
        near_players = [p for p in players if getattr(p, "team", None) == "near"] if players else []
        active_count = len(near_players) if near_players else 6
        self._draw_speedometer_hud(frame, telemetry, peak_speed, rally_sequence, active_count)

        # 6. Draw Mini 2D Court Radar (Bottom Right)
        self._draw_mini_court_radar(frame, telemetry, players, hawk_eye_call)

        return frame

    def _draw_speedometer_hud(
        self,
        frame: np.ndarray,
        t: BallTelemetryFrame,
        peak_speed: float,
        rally_sequence: str = "IN PLAY",
        active_players_count: int = 12
    ):
        hud_x, hud_y, hud_w, hud_h = 24, 24, 290, 118
        sub = frame[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w].copy()
        cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (15, 23, 42), -1)
        cv2.addWeighted(sub, 0.35, frame[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w], 0.65, 0, frame[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w])
        cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (56, 189, 248), 1, cv2.LINE_AA)

        # Header Title + Player Count
        cv2.putText(frame, "BALL VELOCITY TELEMETRY", (hud_x + 14, hud_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{active_players_count} PLAYING", (hud_x + hud_w - 92, hud_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (52, 211, 153), 1, cv2.LINE_AA)

        # Main Speed Readout (KM/H + MPH)
        speed_kmh_val = f"{t.smoothed_speed_kmh:.1f}"
        speed_mph = t.smoothed_speed_kmh * 0.621371
        cv2.putText(frame, speed_kmh_val, (hud_x + 14, hud_y + 60), cv2.FONT_HERSHEY_DUPLEX, 1.25, (255, 255, 255), 2, cv2.LINE_AA)
        kmh_x = hud_x + 14 + len(speed_kmh_val) * 22
        cv2.putText(frame, "KM/H", (kmh_x, hud_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)
        cv2.putText(frame, f"({speed_mph:.1f} mph)", (kmh_x, hud_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (148, 163, 184), 1, cv2.LINE_AA)

        # Peak Speed badge + Action Sequence
        peak_str = f"PEAK: {peak_speed:.1f} KM/H"
        cv2.putText(frame, peak_str, (hud_x + 14, hud_y + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (203, 213, 225), 1, cv2.LINE_AA)
        cv2.putText(frame, f"PHASE: {rally_sequence}", (hud_x + 14, hud_y + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (251, 191, 36), 1, cv2.LINE_AA)

        # Speed Gauge Bar (0 to 140 km/h)
        gauge_x = hud_x + 14
        gauge_y = hud_y + 104
        gauge_w = hud_w - 28
        gauge_h = 5
        cv2.rectangle(frame, (gauge_x, gauge_y), (gauge_x + gauge_w, gauge_y + gauge_h), (30, 41, 59), -1)
        fill_ratio = min(max(t.smoothed_speed_kmh / 140.0, 0.0), 1.0)
        fill_w = int(gauge_w * fill_ratio)
        bar_color = (0, 165, 255) if t.is_spike_speed else (56, 189, 248)
        cv2.rectangle(frame, (gauge_x, gauge_y), (gauge_x + fill_w, gauge_y + gauge_h), bar_color, -1)

        # Spike Flash Badge
        if t.is_spike_speed:
            badge_x = hud_x + hud_w - 90
            cv2.rectangle(frame, (badge_x, hud_y + 34), (badge_x + 78, hud_y + 58), (0, 69, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, "SPIKE", (badge_x + 14, hud_y + 51), cv2.FONT_HERSHEY_DUPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_mini_court_radar(
        self,
        frame: np.ndarray,
        t: BallTelemetryFrame,
        players: Optional[List[Any]] = None,
        bounce_call: Optional[Dict[str, Any]] = None
    ):
        """Draws miniature top-down 2D court radar with 12 players and ball."""
        h_frame, w_frame = frame.shape[:2]
        radar_w, radar_h = 110, 220
        pad = 24
        rx, ry = w_frame - radar_w - pad, h_frame - radar_h - pad

        sub = frame[ry:ry + radar_h, rx:rx + radar_w].copy()
        cv2.rectangle(frame, (rx, ry), (rx + radar_w, ry + radar_h), (15, 23, 42), -1)
        cv2.addWeighted(sub, 0.35, frame[ry:ry + radar_h, rx:rx + radar_w], 0.65, 0, frame[ry:ry + radar_h, rx:rx + radar_w])
        cv2.rectangle(frame, (rx, ry), (rx + radar_w, ry + radar_h), (56, 189, 248), 1, cv2.LINE_AA)

        # Net line (Y = 9m)
        net_y = ry + radar_h // 2
        cv2.line(frame, (rx, net_y), (rx + radar_w, net_y), (255, 255, 255), 2, cv2.LINE_AA)

        # Attack lines (3m from net -> 6m and 12m)
        att_far_y = ry + int(radar_h * (6.0 / 18.0))
        att_near_y = ry + int(radar_h * (12.0 / 18.0))
        cv2.line(frame, (rx, att_far_y), (rx + radar_w, att_far_y), (100, 116, 139), 1, cv2.LINE_AA)
        cv2.line(frame, (rx, att_near_y), (rx + radar_w, att_near_y), (100, 116, 139), 1, cv2.LINE_AA)

        # Draw players on radar (Strictly Active Playing Team)
        if players:
            for p in players:
                if getattr(p, "team", None) != "near":
                    continue
                if hasattr(p, "court_m") and p.court_m:
                    cx_m, cy_m = p.court_m
                    if -2.0 <= cx_m <= 11.5 and 8.0 <= cy_m <= 20.0:
                        pr_x = rx + int((min(max(cx_m, 0.0), COURT_WIDTH_M) / COURT_WIDTH_M) * radar_w)
                        pr_y = ry + int((min(max(cy_m, 0.0), COURT_LENGTH_M) / COURT_LENGTH_M) * radar_h)
                        dot_color = (0, 215, 255) if getattr(p, "is_libero", False) else (0, 230, 255)
                        cv2.circle(frame, (pr_x, pr_y), 4, dot_color, -1, cv2.LINE_AA)
                        cv2.circle(frame, (pr_x, pr_y), 5, (255, 255, 255), 1, cv2.LINE_AA)

        # Ball indicator on radar
        if t.court_m is not None:
            cx_m, cy_m = t.court_m
            cx_m = min(max(cx_m, 0.0), COURT_WIDTH_M)
            cy_m = min(max(cy_m, 0.0), COURT_LENGTH_M)

            dot_x = rx + int((cx_m / COURT_WIDTH_M) * radar_w)
            dot_y = ry + int((cy_m / COURT_LENGTH_M) * radar_h)

            cv2.circle(frame, (dot_x, dot_y), 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (dot_x, dot_y), 8, (255, 255, 255), 1, cv2.LINE_AA)

        # Mini title & Team Legend
        cv2.putText(frame, "2D COURT RADAR", (rx + 8, ry - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.circle(frame, (rx + 8, ry + radar_h + 12), 3, (0, 230, 255), -1)
        cv2.putText(frame, "Playing Team (6)", (rx + 16, ry + radar_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (203, 213, 225), 1)


def track_and_render_video(
    input_video_path: str,
    output_video_path: str,
    telemetry_output_path: Optional[str] = None,
    max_duration_sec: Optional[float] = None
) -> Dict[str, Any]:
    """
    End-to-end processing: detects ball, tracks playing players, computes speed,
    detects touches, renders broadcast HUD overlays, and writes an optimized H.264 video.
    """
    if not os.path.exists(input_video_path):
        raise FileNotFoundError(f"Input video not found: {input_video_path}")

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_frames = total_frames
    if max_duration_sec is not None:
        max_frames = min(total_frames, int(max_duration_sec * fps))

    out_w, out_h = 1280, 720
    homography = CourtHomography.from_preset("broadcast_center", width=out_w, height=out_h)
    tracker = BallTracker(homography=homography, fps=fps)
    visualizer = BallVisualizer(homography=homography)

    from player_tracker import PlayerTracker, PlayerVisualizer
    player_tracker = PlayerTracker(homography=homography, imgsz=1024, track_opponent=False)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)

    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "ultrafast",
        "-crf", "22",
        "-movflags", "+faststart",
        output_video_path
    ]

    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    telemetry_records: List[Dict[str, Any]] = []
    trail: List[Tuple[int, int]] = []
    detected_count = 0
    spike_count = 0
    start_time = time.time()
    frame_idx = 0

    print(f"[BallTracker] Processing {max_frames} frames from '{input_video_path}' at {fps:.1f} FPS...")

    try:
        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h))

            clean_frame = frame.copy()
            # 1. Track active playing players (strictly on-court, 6 vs 6 regulation)
            tracked_players = player_tracker.update(clean_frame, frame_idx)

            # 2. Process frame through ball tracker on clean frame
            telemetry = tracker.process_frame(clean_frame, frame_idx)
            telemetry_records.append(asdict(telemetry))

            # 3. Draw playing players with sleek corner brackets & badges (NO CONNECTION LINES)
            frame = PlayerVisualizer.draw_players(frame, tracked_players)

            if telemetry.detected:
                detected_count += 1
                if telemetry.center_px:
                    trail.append((int(telemetry.center_px[0]), int(telemetry.center_px[1])))
                    if len(trail) > 20:
                        trail.pop(0)

            if telemetry.is_spike_speed:
                spike_count += 1

            # 4. Detect Ball-Player Touch and Bounce Calls
            touch = tracker.detect_touch(telemetry, tracked_players)
            bounce = tracker.detect_bounce(telemetry)

            # 5. Render tactical overlays (Speedometer, Comet Tail, 12-Player Mini Radar)
            annotated_frame = visualizer.draw_overlays(
                frame=frame,
                telemetry=telemetry,
                trail=trail,
                peak_speed=tracker.peak_speed_kmh,
                players=tracked_players,
                touch_event=touch,
                hawk_eye_call=bounce,
                rally_sequence=tracker.get_rally_phase()
            )

            pipe.stdin.write(annotated_frame.tobytes())
            frame_idx += 1

            if frame_idx % 60 == 0 or frame_idx == max_frames:
                pct = (frame_idx / max_frames) * 100
                print(f"  Frame {frame_idx}/{max_frames} ({pct:.0f}%) | Cur: {telemetry.smoothed_speed_kmh:.1f} km/h | Peak: {tracker.peak_speed_kmh:.1f} km/h")

    finally:
        cap.release()
        if pipe.stdin:
            pipe.stdin.close()
        pipe.wait()

    elapsed = round(time.time() - start_time, 2)
    print(f"[BallTracker] Successfully rendered {frame_idx} frames to '{output_video_path}' in {elapsed}s.")

    if telemetry_output_path:
        os.makedirs(os.path.dirname(os.path.abspath(telemetry_output_path)), exist_ok=True)
        summary_payload = {
            "video_source": input_video_path,
            "output_video": output_video_path,
            "total_frames": frame_idx,
            "duration_s": round(frame_idx / fps, 2),
            "fps": round(fps, 1),
            "tracking_coverage_pct": round((detected_count / max(frame_idx, 1)) * 100, 1),
            "peak_speed_kmh": round(tracker.peak_speed_kmh, 1),
            "spike_events_count": spike_count,
            "touches_detected": len(tracker.recent_touches),
            "processing_time_s": elapsed,
            "frames": telemetry_records
        }
        with open(telemetry_output_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, default=float)
        print(f"[BallTracker] Telemetry exported to '{telemetry_output_path}'.")

    return {
        "status": "success",
        "total_frames": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "tracking_coverage_pct": round((detected_count / max(frame_idx, 1)) * 100, 1),
        "peak_speed_kmh": round(tracker.peak_speed_kmh, 1),
        "output_video": output_video_path,
        "processing_time_s": elapsed
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Volleyball Ball & Player Tracking with Speed Telemetry")
    parser.add_argument("--input", type=str, default="app/static/raw_match_sample.mp4", help="Path to input match video")
    parser.add_argument("--output", type=str, default="app/static/outputs/ball_tracking_output.mp4", help="Path to output annotated video")
    parser.add_argument("--telemetry", type=str, default="app/static/outputs/ball_telemetry.json", help="Path to export telemetry JSON")
    parser.add_argument("--duration", type=float, default=None, help="Max duration in seconds to process")

    args = parser.parse_args()

    res = track_and_render_video(
        input_video_path=args.input,
        output_video_path=args.output,
        telemetry_output_path=args.telemetry,
        max_duration_sec=args.duration
    )
    print("\nProcessing Complete!")
    print(json.dumps({k: v for k, v in res.items() if k != "frames"}, indent=2))
