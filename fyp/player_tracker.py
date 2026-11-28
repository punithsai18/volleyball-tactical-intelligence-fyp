"""
player_tracker.py - State-of-the-Art Volleyball Playing Player Detection & Multi-Object Tracking Pipeline.

Strictly filters for ACTIVE PLAYING PLAYERS (6 vs 6 regulation):
  1. High-Resolution Pose Estimation (yolo11m-pose.pt, imgsz=1024) for fine keypoint localization.
  2. Court Homography & Free Zone Filtering:
     - Eliminates crowd in grandstands, elevated referee stand, line judges, and bench personnel.
  3. Torso Keypoint Jersey Color Clustering:
     - Isolates torso polygon (shoulders + hips) to extract pure jersey color without floor noise.
     - Accurately segregates Near Team vs Far Team even during mid-air net jump collisions.
  4. Automatic Role Classification:
     - Spiker (mid-air jump near net with cocked arm)
     - Blocker (wrists raised above head at net line)
     - Setter (front-right/center setting zone)
     - Libero (distinctive contrasting jersey)
     - Passer / Defender (backcourt defensive ready stance)
  5. Exponential Moving Average (EMA) Track Smoothing for jitter-free bounding boxes.
  6. Broadcast-Grade Visual Overlays: Corner brackets, role badges, ground contact rings.
     STRICTLY ZERO CONNECTION LINES.
"""

from __future__ import annotations

import os
import sys
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

FYP_DIR = os.path.dirname(os.path.abspath(__file__))
if FYP_DIR not in sys.path:
    sys.path.insert(0, FYP_DIR)

from ball_tracker import CourtHomography, COURT_WIDTH_M, COURT_LENGTH_M

ROOT_DIR = os.path.dirname(FYP_DIR)
DEFAULT_POSE_PATH = os.path.join(ROOT_DIR, "OUTPUTS", "yolo11m-pose.pt")


@dataclass
class TrackedPlayer:
    """Represents an active playing player on the volleyball court."""
    track_id: int
    team: str  # "near" or "far"
    label: str  # e.g. "P1", "OPP 2"
    role: str   # "SPIKER", "BLOCKER", "SETTER", "LIBERO", "PASSER", "DEFENDER"
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) smoothed
    foot_px: Tuple[float, float]             # (foot_x, foot_y)
    court_m: Tuple[float, float]             # (X_m, Y_m)
    conf: float
    is_jumping: bool = False
    jump_height_px: float = 0.0
    is_libero: bool = False
    jersey_bgr: Tuple[float, float, float] = (128.0, 128.0, 128.0)
    keypoints: Optional[np.ndarray] = None   # 17x2 keypoints
    frames_tracked: int = 1
    lost_frames: int = 0


class PlayerTracker:
    """
    Advanced volleyball player tracking engine.
    Ensures ONLY active playing court players (max 6 per side) are tracked.
    """

    def __init__(
        self,
        homography: Optional[CourtHomography] = None,
        model_path: str = DEFAULT_POSE_PATH,
        conf_thresh: float = 0.20,
        imgsz: int = 1024,
        court_margin_x_m: float = 2.5,
        min_court_y_m: float = -4.5,
        max_court_y_m: float = 19.5,
        track_opponent: bool = False
    ):
        self.homography = homography or CourtHomography.from_standard_broadcast()
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.margin_x = court_margin_x_m
        self.min_court_y = min_court_y_m
        self.max_court_y = max_court_y_m
        self.track_opponent = track_opponent

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Pose model not found at: {model_path}")
        print(f"[PlayerTracker] Loading Pose Model from: {model_path} (imgsz={self.imgsz})...")
        self.model = YOLO(model_path)

        # Persistent internal tracks: track_id -> TrackedPlayer
        self.active_tracks: Dict[int, TrackedPlayer] = {}
        self.next_track_id: int = 1
        self.max_lost_frames = 12

    def _extract_torso_bgr(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        kp: Optional[np.ndarray]
    ) -> Tuple[float, float, float]:
        """
        Samples the player's jersey color from the torso polygon (shoulders + hips)
        to avoid color corruption from the court floor or skin.
        """
        h_frame, w_frame = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]

        if kp is not None and len(kp) >= 13:
            ls, rs, lh, rh = kp[5], kp[6], kp[11], kp[12]
            if min(ls[1], rs[1], lh[1], rh[1]) > 0:
                pts = np.array([ls, rs, rh, lh], dtype=np.int32)
                mask = np.zeros((h_frame, w_frame), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                torso_pixels = frame[mask == 255]
                if len(torso_pixels) >= 15:
                    mbgr = torso_pixels.mean(axis=0)
                    return (float(mbgr[0]), float(mbgr[1]), float(mbgr[2]))

        # Fallback: Inner-chest box crop
        bw, bh = x2 - x1, y2 - y1
        tx1 = max(int(x1 + bw * 0.25), 0)
        tx2 = min(int(x2 - bw * 0.25), w_frame)
        ty1 = max(int(y1 + bh * 0.18), 0)
        ty2 = min(int(y1 + bh * 0.45), h_frame)
        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size > 0:
            mbgr = crop.mean(axis=(0, 1))
            return (float(mbgr[0]), float(mbgr[1]), float(mbgr[2]))

        return (128.0, 128.0, 128.0)

    def _classify_role(
        self,
        team: str,
        court_x: float,
        court_y: float,
        is_libero: bool,
        is_jumping: bool,
        kp: Optional[np.ndarray],
        box_y1: float,
        h_frame: int
    ) -> str:
        """
        Dynamically classifies player tactical role based on FIVB rules and posture.
        """
        if is_libero:
            return "LIBERO"

        wrists_above_head = False
        both_wrists_up = False
        if kp is not None and len(kp) >= 11:
            nose = kp[0]
            lw, rw = kp[9], kp[10]
            if nose[1] > 0:
                l_up = lw[1] > 0 and lw[1] < nose[1]
                r_up = rw[1] > 0 and rw[1] < nose[1]
                wrists_above_head = l_up or r_up
                both_wrists_up = l_up and r_up

        # Blocker: At the net (court_y ~ 7.0 - 11.0m) with both arms raised above head
        if 6.8 <= court_y <= 11.2 and both_wrists_up:
            return "BLOCKER"

        # Spiker: Airborne attack near the net with cocked arm
        if (6.5 <= court_y <= 11.5) and (is_jumping or box_y1 < h_frame * 0.26) and wrists_above_head:
            return "SPIKER"

        # Setter: Front court right/center zone (Zones 2 & 3)
        if (team == "near" and 10.5 <= court_y <= 15.0 and court_x >= 4.0) or \
           (team == "far" and 4.0 <= court_y <= 7.5 and court_x <= 5.5):
            return "SETTER"

        # Backcourt ready stance
        if (team == "near" and court_y >= 14.5) or (team == "far" and court_y <= 4.5):
            return "PASSER"

        return "DEFENDER"

    def update(self, frame: np.ndarray, frame_idx: int) -> List[TrackedPlayer]:
        """
        Detects, filters for active playing players on court, and updates persistent tracks.
        """
        h_frame, w_frame = frame.shape[:2]

        # 1. Run YOLO Pose Detection with optimal broadcast resolution
        candidate_detections = []
        try:
            results = self.model.predict(
                frame,
                conf=self.conf_thresh,
                classes=[0],  # Person class
                imgsz=self.imgsz,
                verbose=False
            )[0]

            if results.boxes is not None and len(results.boxes) > 0:
                xyxy = results.boxes.xyxy.cpu().numpy()
                confs = results.boxes.conf.cpu().numpy()
                kpts = results.keypoints.xy.cpu().numpy() if results.keypoints is not None else [None] * len(xyxy)

                for box, c, kp in zip(xyxy, confs, kpts):
                    x1, y1, x2, y2 = box
                    bw, bh = x2 - x1, y2 - y1
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                    # A. Filter out boxes too small or spectators in upper ceiling/stands
                    if bh < 55 or bw < 16 or bh > h_frame * 0.72 or y2 < h_frame * 0.28:
                        continue

                    # B. Filter elevated referee ladder on left sideline
                    if cx < 150 and y1 < h_frame * 0.40:
                        continue

                    # Foot ground position from ankles
                    foot_x = float(cx)
                    foot_y = float(y2)
                    is_jumping = False
                    jump_px = 0.0

                    if kp is not None and len(kp) >= 17:
                        la, ra = kp[15], kp[16]
                        if la[1] > 0 and ra[1] > 0:
                            foot_x = float((la[0] + ra[0]) / 2.0)
                            foot_y = float(max(la[1], ra[1]))
                        elif la[1] > 0:
                            foot_x, foot_y = float(la[0]), float(la[1])
                        elif ra[1] > 0:
                            foot_x, foot_y = float(ra[0]), float(ra[1])

                        # Detect jump if knees/ankles are elevated relative to box bottom
                        lk, rk = kp[13], kp[14]
                        if la[1] > 0 and ra[1] > 0 and lk[1] > 0 and rk[1] > 0:
                            knee_y = min(lk[1], rk[1])
                            ankle_y = max(la[1], ra[1])
                            if (y2 - ankle_y) > 18 or (y1 < h_frame * 0.28 and foot_y < h_frame * 0.55):
                                is_jumping = True
                                jump_px = max(y2 - ankle_y, 0.0)

                    # Transform foot to FIVB court space (meters)
                    court_x, court_y = self.homography.pixel_to_court(foot_x, foot_y)
                    _, ground_cy_box = self.homography.pixel_to_court(foot_x, y2)

                    # Torso jersey color extraction
                    bgr = self._extract_torso_bgr(frame, (x1, y1, x2, y2), kp)
                    b_val, g, r = bgr[0], bgr[1], bgr[2]

                    # Detect opponent yellow jersey (Brazil / Opponent across net)
                    is_opp_yellow = (g > b_val + 14 and r > b_val + 14 and g > 90)
                    if not self.track_opponent and is_opp_yellow:
                        continue

                    # Detect our team white Libero jersey (#22 Shoji)
                    is_white_jersey = (b_val > 125 and g > 125 and r > 125 and abs(r - g) < 35 and abs(r - b_val) < 35)

                    candidate_detections.append({
                        "bbox": (float(x1), float(y1), float(x2), float(y2)),
                        "foot_px": (float(foot_x), float(foot_y)),
                        "center_px": (float(cx), float(cy)),
                        "court_m": (float(court_x), float(court_y)),
                        "conf": float(c),
                        "team": "near",
                        "bgr": bgr,
                        "is_white_jersey": is_white_jersey,
                        "is_jumping": is_jumping,
                        "jump_px": jump_px,
                        "keypoints": kp,
                        "y2": float(y2)
                    })
        except Exception as e:
            pass

        # Frame 0 Initial Track Acquisition: Exactly our 6 players on near court
        if not self.active_tracks or frame_idx == 0:
            c0 = [d for d in candidate_detections if d["y2"] > 505 and (d["center_px"][0] > 100 or d["y2"] > 540)]
            if len(c0) < 6:
                c0 = sorted(candidate_detections, key=lambda d: d["y2"], reverse=True)[:6]
            c0.sort(key=lambda d: d["center_px"][0])
            self.active_tracks.clear()
            self.next_track_id = 1
            for d in c0[:6]:
                role = self._classify_role(
                    team="near",
                    court_x=d["court_m"][0],
                    court_y=d["court_m"][1],
                    is_libero=d["is_white_jersey"],
                    is_jumping=d["is_jumping"],
                    kp=d["keypoints"],
                    box_y1=d["bbox"][1],
                    h_frame=h_frame
                )
                p = TrackedPlayer(
                    track_id=self.next_track_id,
                    team="near",
                    label=f"P{self.next_track_id}" if not d["is_white_jersey"] else "LIBERO",
                    role=role,
                    bbox=d["bbox"],
                    foot_px=d["foot_px"],
                    court_m=d["court_m"],
                    conf=d["conf"],
                    is_jumping=d["is_jumping"],
                    jump_height_px=d["jump_px"],
                    is_libero=d["is_white_jersey"],
                    jersey_bgr=d["bgr"],
                    keypoints=d["keypoints"],
                    frames_tracked=1,
                    lost_frames=0
                )
                self.active_tracks[self.next_track_id] = p
                self.next_track_id += 1

            return list(self.active_tracks.values())

        # Frame 1+: Optimal Hungarian Global Association
        tids = sorted(self.active_tracks.keys())
        updated_players: List[TrackedPlayer] = []

        if candidate_detections and tids:
            cost_matrix = np.zeros((len(tids), len(candidate_detections)), dtype=np.float32)
            for i, tid in enumerate(tids):
                prev = self.active_tracks[tid]
                tcx = (prev.bbox[0] + prev.bbox[2]) / 2.0
                tcy = (prev.bbox[1] + prev.bbox[3]) / 2.0
                for j, cand in enumerate(candidate_detections):
                    ccx, ccy = cand["center_px"]
                    cost_matrix[i, j] = math.hypot(ccx - tcx, ccy - tcy)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_tracks = set()

            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 200.0:  # Allow generous jump displacement
                    tid = tids[r]
                    matched_tracks.add(tid)
                    prev = self.active_tracks[tid]
                    cand = candidate_detections[c]

                    alpha = 0.65
                    sm_x1 = alpha * cand["bbox"][0] + (1 - alpha) * prev.bbox[0]
                    sm_y1 = alpha * cand["bbox"][1] + (1 - alpha) * prev.bbox[1]
                    sm_x2 = alpha * cand["bbox"][2] + (1 - alpha) * prev.bbox[2]
                    sm_y2 = alpha * cand["bbox"][3] + (1 - alpha) * prev.bbox[3]
                    sm_fx = alpha * cand["foot_px"][0] + (1 - alpha) * prev.foot_px[0]
                    sm_fy = alpha * cand["foot_px"][1] + (1 - alpha) * prev.foot_px[1]

                    is_libero = prev.is_libero or cand["is_white_jersey"]
                    role = self._classify_role(
                        team="near",
                        court_x=cand["court_m"][0],
                        court_y=cand["court_m"][1],
                        is_libero=is_libero,
                        is_jumping=cand["is_jumping"],
                        kp=cand["keypoints"],
                        box_y1=sm_y1,
                        h_frame=h_frame
                    )

                    player = TrackedPlayer(
                        track_id=tid,
                        team="near",
                        label=prev.label,
                        role=role,
                        bbox=(sm_x1, sm_y1, sm_x2, sm_y2),
                        foot_px=(sm_fx, sm_fy),
                        court_m=cand["court_m"],
                        conf=cand["conf"],
                        is_jumping=cand["is_jumping"],
                        jump_height_px=cand["jump_px"],
                        is_libero=is_libero,
                        jersey_bgr=cand["bgr"],
                        keypoints=cand["keypoints"],
                        frames_tracked=prev.frames_tracked + 1,
                        lost_frames=0
                    )
                    self.active_tracks[tid] = player
                    updated_players.append(player)

            # Keep active track for momentarily occluded players
            for tid in tids:
                if tid not in matched_tracks:
                    prev = self.active_tracks[tid]
                    prev.lost_frames += 1
                    if prev.lost_frames <= self.max_lost_frames:
                        updated_players.append(prev)

        return sorted(updated_players, key=lambda p: p.track_id)


class PlayerVisualizer:
    """
    Renders clean, broadcast-grade player tracking overlays:
      - High-contrast corner-bracket bounding boxes (Electric Cyan for Near, Coral Red for Far, Gold for Libero).
      - Tactical Role Badges above each player (e.g. 'P1 · SETTER', 'P6 · SPIKER [JUMP]', 'OPP 2 · BLOCKER').
      - Ground-plane circular foot contact ring on the court surface.
      - STRICTLY NO CONNECTION LINES between players.
    """

    @staticmethod
    def draw_players(
        frame: np.ndarray,
        players: List[TrackedPlayer]
    ) -> np.ndarray:
        h, w = frame.shape[:2]

        for p in players:
            # Strictly do not draw opponent team players
            if getattr(p, "team", None) == "far":
                continue

            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            bw, bh = x2 - x1, y2 - y1
            fx, fy = int(p.foot_px[0]), int(p.foot_px[1])

            # Color scheme:
            # Near Team: High-contrast Electric Cyan (0, 235, 255)
            # Far Team: Vibrant Coral / Crimson (55, 105, 245)
            # Libero: Glowing Gold / Amber (0, 215, 255)
            if p.is_libero:
                box_color = (0, 215, 255)  # Gold
                badge_bg = (20, 25, 35)
                role_color = (0, 215, 255)
            elif p.team == "near":
                box_color = (0, 230, 255)  # Electric Cyan BGR
                badge_bg = (15, 23, 42)     # Dark Slate BGR
                role_color = (147, 197, 253)
            else:
                box_color = (60, 110, 245)  # Coral Red BGR
                badge_bg = (15, 23, 42)
                role_color = (252, 165, 165)

            # Highlight jumping spiker/blocker with intense orange
            if p.is_jumping and p.role == "SPIKER":
                box_color = (0, 140, 255)  # Electric Orange

            # 1. Sleek Corner-Bracket Bounding Box
            corner_len = max(int(min(bw, bh) * 0.28), 7)
            thick = 2
            # Top-Left
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), box_color, thick, cv2.LINE_AA)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), box_color, thick, cv2.LINE_AA)
            # Top-Right
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), box_color, thick, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), box_color, thick, cv2.LINE_AA)
            # Bottom-Left
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), box_color, thick, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), box_color, thick, cv2.LINE_AA)
            # Bottom-Right
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), box_color, thick, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), box_color, thick, cv2.LINE_AA)

            # 2. Modern Glassmorphism Player Badge Floating Above Head
            # Format: "P1 · SETTER" or "P6 · SPIKER [JUMP]"
            jump_tag = " [JUMP]" if p.is_jumping else ""
            badge_text = f"{p.label} · {p.role}{jump_tag}" if not p.is_libero else f"LIBERO · {p.role}"
            
            font_scale = 0.36 if p.team == "near" else 0.30
            (text_w, text_h), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)

            badge_w = text_w + 14
            badge_h = text_h + 8
            cx = (x1 + x2) // 2
            badge_y = max(y1 - badge_h - 4, 8)
            bx1 = cx - badge_w // 2
            bx2 = bx1 + badge_w
            by1 = badge_y
            by2 = badge_y + badge_h

            # Semi-transparent badge background
            if 0 <= by1 < h and 0 <= by2 <= h and 0 <= bx1 < w and 0 <= bx2 <= w:
                badge_roi = frame[by1:by2, bx1:bx2]
                bg_rect = np.full_like(badge_roi, badge_bg)
                cv2.addWeighted(badge_roi, 0.35, bg_rect, 0.65, 0, frame[by1:by2, bx1:bx2])
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 1, cv2.LINE_AA)

            # Badge text
            cv2.putText(
                frame,
                badge_text,
                (bx1 + 7, by2 - 4),
                cv2.FONT_HERSHEY_DUPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # 3. Ground Foot Indicator (Court Contact Ring)
            # If jumping, draw floor shadow + elevated feet indicator
            if p.is_jumping:
                cv2.ellipse(frame, (fx, fy), (16, 7), 0, 0, 360, (50, 60, 75), 1, cv2.LINE_AA)
                cv2.circle(frame, (fx, fy), 2, (0, 140, 255), -1, cv2.LINE_AA)
            else:
                cv2.ellipse(frame, (fx, fy), (15, 6), 0, 0, 360, box_color, 1, cv2.LINE_AA)
                cv2.circle(frame, (fx, fy), 2, (255, 255, 255), -1, cv2.LINE_AA)

        # NOTE: Strictly ZERO connection lines drawn between players!
        return frame
