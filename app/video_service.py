"""
video_service.py - End-to-End Volleyball Video Processing & Tactical Output Pipeline.

Takes an uploaded raw match video, runs:
  1. Frame extraction & resolution handling
  2. Dual detection: Players (YOLO pose/person) + Ball (volleyball_best.pt)
  3. Team spatial tracking (near team 6-player formation + ball trajectory)
  4. Sequence windowing (29-frame windows) & tactical classifier inference (HistGradientBoosting / InceptionTime / any of 13 models)
  5. Broadcast tactical overlay rendering (MST mesh, bounding boxes, ball trail, top tactical call banner, confidence meter, timeline HUD)
  6. Direct web-streamable H.264 MP4 video encoding via FFmpeg (non-blocking).
"""

from __future__ import annotations

import os
import sys
import time
import math
import subprocess
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2
import imageio_ffmpeg
from ultralytics import YOLO

# Add fyp and app to path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
FYP_DIR = os.path.join(ROOT_DIR, "fyp")
if FYP_DIR not in sys.path:
    sys.path.insert(0, FYP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import model_service
from ball_tracker import BallTracker, CourtHomography
from player_tracker import PlayerTracker, PlayerVisualizer, TrackedPlayer

# Output storage directory
OUTPUTS_DIR = os.path.join(APP_DIR, "static", "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Colors in BGR for OpenCV
BGR_TACTIC_COLORS = {
    "Coordinated Attack": (11, 158, 245),      # Electric Orange in BGR
    "Coordinated Defense": (129, 185, 16),     # Emerald Green in BGR
    "Delayed Support": (153, 72, 236),        # Hot Pink in BGR
    "Spacing Breakdown": (247, 85, 168),      # Cyber Purple in BGR
    "Unclassified": (148, 163, 184)           # Slate Gray in BGR
}

HEX_TACTIC_COLORS = {
    "Coordinated Attack": "#f59e0b",
    "Coordinated Defense": "#10b981",
    "Delayed Support": "#ec4899",
    "Spacing Breakdown": "#a855f7",
    "Unclassified": "#64748b"
}

# Lazy-loaded detection models
_DETECTOR_POSE: Optional[YOLO] = None
_DETECTOR_BALL: Optional[YOLO] = None


def get_detectors():
    """Lazily load YOLO detectors."""
    global _DETECTOR_POSE, _DETECTOR_BALL
    if _DETECTOR_POSE is None:
        pose_path = os.path.join(ROOT_DIR, "OUTPUTS", "yolo11m-pose.pt")
        print(f"[VideoService] Loading Player Detector from: {pose_path}...")
        _DETECTOR_POSE = YOLO(pose_path)

    if _DETECTOR_BALL is None:
        ball_path = os.path.join(ROOT_DIR, "fyp", "volleyball_best.pt")
        if os.path.exists(ball_path):
            print(f"[VideoService] Loading Ball Detector from: {ball_path}...")
            _DETECTOR_BALL = YOLO(ball_path)
            
    return _DETECTOR_POSE, _DETECTOR_BALL


def process_video_file(
    input_video_path: str,
    output_filename: str,
    model_key: str = "hist_gradient_boosting",
    max_duration_sec: float = 12.0,
    stride: int = 1,
    progress_callback=None
) -> Dict[str, Any]:
    """
    Process an uploaded video: detect players, track ball, run model inference,
    render tactical overlay, and write web-compatible H.264 MP4.
    """
    if not os.path.exists(input_video_path):
        raise FileNotFoundError(f"Input video not found: {input_video_path}")

    pose_model, ball_model = get_detectors()
    
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    available_frames = total_frames if total_frames > 0 else math.inf
    max_frames_to_process = available_frames if max_duration_sec <= 0 else min(available_frames, int(max_duration_sec * fps))

    # Standard render resolution: 1280x720 for crisp broadcast tactical overlay
    out_w = 1280
    out_h = 720

    out_mp4_path = os.path.join(OUTPUTS_DIR, output_filename)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    # Launch FFmpeg pipe with H.264 encoder (non-blocking stderr)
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
        "-crf", "23",
        "-movflags", "+faststart",  # Enable instant web progressive download
        out_mp4_path
    ]

    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Tracking storage
    raw_history: List[List[float]] = []  # List of 14-dim rows
    ball_trail: List[Tuple[int, int]] = []
    
    # Initialize robust ball tracker and playing player tracker with court homography
    court_homography = CourtHomography.from_standard_broadcast(width=out_w, height=out_h)
    ball_tracker = BallTracker(homography=court_homography, fps=fps)
    player_tracker = PlayerTracker(homography=court_homography, track_opponent=False)

    window_predictions: List[Dict[str, Any]] = []
    
    current_tactic = "Unclassified"
    current_conf = 0.0
    current_entropy = 0.0
    current_color = BGR_TACTIC_COLORS["Unclassified"]
    player_observations = []
    player_portraits = {}
    inference_errors = 0
    
    frame_idx = 0
    start_time = time.time()
    frames_with_team_track = 0
    total_near_players = 0
    max_near_players = 0
    frames_with_ball = 0

    print(f"[VideoService] Processing {max_frames_to_process} frames from {input_video_path}...")

    try:
        while frame_idx < max_frames_to_process:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Resize to standard width/height
            frame = cv2.resize(frame, (out_w, out_h))
            overlay = frame.copy()

            # 1. Run Strict Playing Player Detection (Excludes crowd, referees, benches)
            tracked_players = player_tracker.update(frame, frame_idx)
            near_players = [p for p in tracked_players if p.team == "near"]
            far_players = [p for p in tracked_players if p.team == "far"]
            player_observations.append(dict(frame=frame_idx, players=[dict(
                track_id=p.track_id, confidence=float(p.conf), role=p.role, lost_frames=p.lost_frames)
                for p in near_players]))
            for player in near_players:
                tid = str(player.track_id)
                if tid not in player_portraits and player.lost_frames == 0 and player.conf >= .25:
                    x1,y1,x2,y2 = map(int, player.bbox)
                    crop = frame[max(0,y1):min(out_h,y2), max(0,x1):min(out_w,x2)]
                    if crop.size:
                        portrait_name = f"{os.path.splitext(output_filename)[0]}_track_{tid}.jpg"
                        if cv2.imwrite(os.path.join(OUTPUTS_DIR,portrait_name),crop):
                            player_portraits[tid] = f"/static/outputs/{portrait_name}"

            if len(near_players) >= 4:
                frames_with_team_track += 1
            total_near_players += len(near_players)
            max_near_players = max(max_near_players, len(near_players))

            # 2. Run Robust Ball Tracking with Homography Speed Estimation
            ball_telem = ball_tracker.process_frame(frame, frame_idx)
            ball_pos = ball_telem.center_px

            if ball_telem.detected:
                frames_with_ball += 1
                if ball_pos:
                    ball_trail.append((int(ball_pos[0]), int(ball_pos[1])))
                    if len(ball_trail) > 18:
                        ball_trail.pop(0)

            # Build 14-dim coordinate row for model sequence
            scale_x = 1600.0 / out_w
            scale_y = 900.0 / out_h

            b_x = ball_pos[0] * scale_x if ball_pos else np.nan
            b_y = ball_pos[1] * scale_y if ball_pos else np.nan

            row = [b_x, b_y]
            for i in range(6):
                if i < len(near_players):
                    px, py = near_players[i].foot_px
                    row.extend([px * scale_x, py * scale_y])
                else:
                    row.extend([np.nan, np.nan])

            raw_history.append(row)

            # 3. Sliding Window Tactical Inference
            if len(raw_history) >= 29 and (frame_idx % 15 == 0 or frame_idx == max_frames_to_process - 1):
                sub_arr = np.array(raw_history[-29:], dtype=float)
                try:
                    pred_res = model_service.predict_from_raw_array(sub_arr, model_key=model_key, include_frames=False)
                    pred = pred_res["prediction"]
                    current_tactic = pred["label"]
                    current_conf = pred["confidence"]
                    current_entropy = pred["entropy"]
                    current_color = BGR_TACTIC_COLORS.get(current_tactic, (148, 163, 184))

                    time_sec = round(frame_idx / fps, 1)
                    window_predictions.append({
                        "frame": frame_idx,
                        "start_frame": frame_idx-28,
                        "end_frame": frame_idx+1,
                        "second": time_sec,
                        "window_idx": len(window_predictions) + 1,
                        "tactic": current_tactic,
                        "confidence": round(current_conf, 3),
                        "entropy": round(current_entropy, 3),
                        "color": HEX_TACTIC_COLORS.get(current_tactic, "#64748b")
                    })
                except Exception:
                    inference_errors += 1
                    current_tactic, current_conf, current_entropy = "Unclassified", 0., 0.
                    current_color = BGR_TACTIC_COLORS["Unclassified"]
                    window_predictions.append(dict(frame=frame_idx,start_frame=frame_idx-28,end_frame=frame_idx+1,second=round(frame_idx/fps,3),
                        window_idx=len(window_predictions)+1,tactic="Unclassified",confidence=0.,entropy=0.,color="#64748b"))

            # -------------------------------------------------------------------
            # 4. Draw Broadcast Tactical Overlays on Frame
            # -------------------------------------------------------------------

            # A. Draw ONLY Playing Players with sleek corner brackets & badges (NO CONNECTION LINES)
            frame = PlayerVisualizer.draw_players(frame, tracked_players)

            # D. Draw Ball Trail & Glowing Bounding Box
            if len(ball_trail) >= 2:
                for b_i in range(len(ball_trail) - 1):
                    alpha = (b_i + 1) / len(ball_trail)
                    thickness = int(1 + alpha * 3)
                    p1 = (int(ball_trail[b_i][0]), int(ball_trail[b_i][1]))
                    p2 = (int(ball_trail[b_i + 1][0]), int(ball_trail[b_i + 1][1]))
                    cv2.line(frame, p1, p2, (0, 230, 255), thickness, cv2.LINE_AA)

            if ball_pos is not None:
                cx, cy = int(ball_pos[0]), int(ball_pos[1])
                cv2.circle(frame, (cx, cy), 5, (0, 235, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 9, (255, 255, 255), 1, cv2.LINE_AA)

                # Draw glowing bounding box if box available
                if ball_telem.bbox is not None:
                    bx1, by1, bx2, by2 = [int(v) for v in ball_telem.bbox]
                    bw, bh = bx2 - bx1, by2 - by1
                    bcolor = (0, 140, 255) if ball_telem.is_spike_speed else (0, 235, 255)
                    # Corner brackets
                    clen = max(int(min(bw, bh) * 0.35), 5)
                    cv2.line(frame, (bx1, by1), (bx1 + clen, by1), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx1, by1), (bx1, by1 + clen), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx2, by1), (bx2 - clen, by1), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx2, by1), (bx2, by1 + clen), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx1, by2), (bx1 + clen, by2), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx1, by2), (bx1, by2 - clen), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx2, by2), (bx2 - clen, by2), bcolor, 2, cv2.LINE_AA)
                    cv2.line(frame, (bx2, by2), (bx2, by2 - clen), bcolor, 2, cv2.LINE_AA)

                    # Floating speed badge above ball
                    sp_txt = f"{ball_telem.smoothed_speed_kmh:.0f} km/h"
                    tag_y = max(by1 - 8, 20)
                    cv2.rectangle(frame, (cx - 36, tag_y - 14), (cx + 36, tag_y + 2), (15, 23, 42), -1)
                    cv2.rectangle(frame, (cx - 36, tag_y - 14), (cx + 36, tag_y + 2), bcolor, 1)
                    cv2.putText(frame, sp_txt, (cx - 30, tag_y - 2), cv2.FONT_HERSHEY_DUPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

            # E. Top Tactical Call Ribbon Banner
            banner_h = 56
            top_bg = frame[:banner_h, :].copy()
            cv2.rectangle(frame, (0, 0), (out_w, banner_h), (14, 21, 38), -1)
            cv2.addWeighted(top_bg, 0.35, frame[:banner_h, :], 0.65, 0, frame[:banner_h, :])

            # Left side: Tactical Verdict Badge
            badge_w = 340
            cv2.rectangle(frame, (16, 8), (16 + badge_w, banner_h - 8), current_color, -1, cv2.LINE_AA)
            cv2.putText(frame, current_tactic.upper(), (26, 36), cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

            # Middle: Confidence Meter & Model Name
            conf_str = f"CONFIDENCE: {current_conf * 100:.1f}%"
            cv2.putText(frame, conf_str, (375, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            bar_x, bar_y, bar_w, bar_h = 375, 33, 160, 8
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 50, 70), -1)
            fill_w = int(bar_w * min(1.0, current_conf))
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), current_color, -1)

            # Middle-Right: Live Ball Speed & Peak Speed HUD
            ball_spd_str = f"BALL: {ball_telem.smoothed_speed_kmh:.1f} KM/H"
            if ball_telem.is_spike_speed:
                ball_spd_str += " [SPIKE]"
            spd_color = (0, 140, 255) if ball_telem.is_spike_speed else (0, 235, 255)
            cv2.putText(frame, ball_spd_str, (560, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, spd_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"PEAK: {ball_tracker.peak_speed_kmh:.1f} KM/H", (560, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 163, 184), 1, cv2.LINE_AA)

            # Right side: Timestamp & Model
            time_code = f"T: {frame_idx / fps:.2f}s | Frame {frame_idx+1}/{max_frames_to_process}"
            cv2.putText(frame, time_code, (out_w - 290, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 240), 1, cv2.LINE_AA)
            model_info = f"Model: {model_service.MODEL_REGISTRY.get(model_key, {}).get('name', model_key)}"
            cv2.putText(frame, model_info, (out_w - 290, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 160, 180), 1, cv2.LINE_AA)

            # Bottom branding
            cv2.putText(frame, "VOLLEYTACTIX AI • WHOLE-TEAM SPATIAL COORDINATION PIPELINE", (16, out_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

            # Write frame to FFmpeg pipe
            pipe.stdin.write(frame.tobytes())
            frame_idx += 1
            if progress_callback and (frame_idx % 15 == 0 or frame_idx == max_frames_to_process):
                known_length = math.isfinite(max_frames_to_process)
                progress_callback(dict(progress=min(94,int(frame_idx/max_frames_to_process*94)) if known_length else None,
                    phase="Tracking players and classifying team episodes",processed_frames=frame_idx,
                    expected_frames=max_frames_to_process if known_length else None))

    finally:
        cap.release()
        if pipe.stdin:
            pipe.stdin.close()
        pipe.wait()

    if pipe.returncode != 0 or frame_idx == 0:
        raise RuntimeError("Video rendering failed or the source contains no decodable frames")
    from player_analysis import build_player_analysis
    player_analysis = build_player_analysis(player_observations,window_predictions,fps,frame_idx,player_portraits)

    elapsed = round(time.time() - start_time, 2)
    print(f"[VideoService] Rendered {frame_idx} frames to {out_mp4_path} in {elapsed}s.")

    # Compute dominant tactic
    dominant_tactic = current_tactic
    if window_predictions:
        tactic_counts = {}
        for w in window_predictions:
            t = w["tactic"]
            tactic_counts[t] = tactic_counts.get(t, 0) + 1
        dominant_tactic = max(tactic_counts.items(), key=lambda x: x[1])[0]

    return {
        "output_video_url": f"/static/outputs/{output_filename}",
        "output_filename": output_filename,
        "processed_frames": frame_idx,
        "duration_sec": round(frame_idx / fps, 2),
        "fps": round(fps, 1),
        "processing_time_sec": elapsed,
        "dominant_tactic": dominant_tactic,
        "dominant_color": HEX_TACTIC_COLORS.get(dominant_tactic, "#64748b"),
        "model_used": model_service.MODEL_REGISTRY.get(model_key, {}).get("name", model_key),
        "windows": window_predictions,
        "player_analysis": player_analysis,
        "inference_errors": inference_errors,
        "analysis_summary": {
            "players_tracked": f"{min(max_near_players, 6)} / 6",
            "tracking_coverage": f"{(frames_with_team_track / max(frame_idx, 1) * 100):.0f}%",
            "team_movement": "Formation tracked" if frames_with_team_track else "Limited visibility",
            "average_players": round(total_near_players / max(frame_idx, 1), 1),
            "ball_coverage": f"{(frames_with_ball / max(frame_idx, 1) * 100):.0f}%",
            "peak_ball_speed": f"{ball_tracker.peak_speed_kmh:.1f} km/h"
        }
    }
