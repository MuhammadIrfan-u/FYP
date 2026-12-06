import json
import logging
import math
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app import model_config
from app.services.ball_tracker import BallTracker
from app.services.pass_detection import PassDetector
from app.services.team_possession import TeamPossessionTracker, hex_to_bgr

try:
    import imageio_ffmpeg

    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # noqa: BLE001
    FFMPEG_EXE = "ffmpeg"


logger = logging.getLogger("video_annotator")

# Global thread-safe job store
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

# Tactical BGR colors for each class
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "player": (110, 235, 131),  # Emerald green
    "football": (0, 215, 255),  # Electric yellow/gold
    "football goal": (34, 126, 255),  # Vibrant orange
    "player with ball": (255, 90, 220),  # Magenta / neon purple
    # Match officials. Detected so they can be excluded from team clustering,
    # possession and passes; drawn only so you can see that happening.
    "referee": (60, 180, 250),  # Sky blue
    "assistant_referee": (120, 200, 250),  # Pale blue
    # Foul model (fouldetection.pt), drawn on top of the main detections.
    model_config.FOUL_CLASS: (60, 20, 220),  # Crimson
    model_config.FOULING_PLAYER_CLASS: (0, 69, 255),  # Orange-red
    model_config.VICTIM_CLASS: (0, 170, 255),  # Amber
}
FOUL_LABELS: dict[str, str] = {
    model_config.FOUL_CLASS: "FOUL",
    model_config.FOULING_PLAYER_CLASS: "FOULER",
    model_config.VICTIM_CLASS: "FOULED",
}
DEFAULT_COLOR = (200, 200, 200)
CARRIER_GOLD = (0, 200, 255)  # BGR gold
LOST_RED = (40, 40, 220)
NOT_LOST_GREEN = (70, 175, 30)
BANNER_DURATION_SEC = 1.6


def get_class_color(cls_name: str) -> tuple[int, int, int]:
    name = cls_name.lower().strip()
    return CLASS_COLORS.get(name, DEFAULT_COLOR)


def draw_hud_header(
    frame: np.ndarray,
    chunk_idx: int,
    total_chunks: int,
    start_sec: float,
    end_sec: float,
    counts: dict[str, int],
) -> int:
    """Draws a sleek tactical status bar at the top of the video frame. Returns its height."""
    h, w = frame.shape[:2]
    header_h = max(28, int(h * 0.055))

    # Translucent dark strip
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Status text
    chunk_info = (
        f"5s CHUNK {chunk_idx + 1}/{total_chunks} [{start_sec:.1f}s - {end_sec:.1f}s]"
    )
    refs = counts.get("referee", 0) + counts.get("assistant_referee", 0)
    stats_info = (
        f"Players: {counts.get('player', 0)} | "
        f"Ball: {counts.get('football', 0)} | "
        f"Goals: {counts.get('football goal', 0)} | "
        f"Ball-carrier: {counts.get(model_config.CARRIER_CLASS, 0)}"
        # Officials only exist with the improve_model_best.pt fallback.
        + (f" | Refs: {refs}" if refs else "")
    )

    font_scale = max(0.4, w / 2200.0)
    thickness = 1

    # Left indicator
    cv2.circle(frame, (16, header_h // 2), 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        chunk_info,
        (28, header_h // 2 + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    # Right indicator
    (text_w, _), _ = cv2.getTextSize(
        stats_info, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    right_x = max(w - text_w - 16, w // 2)
    cv2.putText(
        frame,
        stats_info,
        (right_x, header_h // 2 + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (220, 220, 220),
        thickness,
        cv2.LINE_AA,
    )
    return header_h


def draw_detection_box(
    frame: np.ndarray,
    det: dict[str, Any],
) -> None:
    """Draws a professional tactical bounding box and label badge onto the frame."""
    h, w = frame.shape[:2]
    x_pct = det.get("x", 0.0)
    y_pct = det.get("y", 0.0)
    w_pct = det.get("w", 0.0)
    h_pct = det.get("h", 0.0)

    x1 = round((x_pct / 100.0) * w)
    y1 = round((y_pct / 100.0) * h)
    x2 = round(((x_pct + w_pct) / 100.0) * w)
    y2 = round(((y_pct + h_pct) / 100.0) * h)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return

    cls_name = det.get("class", "object")
    conf = float(det.get("confidence", 0.0))
    color = get_class_color(cls_name)
    team_hex = det.get("team_color_hex")
    if team_hex:
        color = hex_to_bgr(team_hex, default=color)
    has_ball = bool(det.get("has_ball"))

    # Ball carrier: gold ground ring under the feet + gold outline
    if has_ball:
        feet = ((x1 + x2) // 2, y2)
        axes = (max(8, (x2 - x1) // 2 + 6), max(4, (x2 - x1) // 6 + 3))
        cv2.ellipse(frame, feet, axes, 0, 0, 360, CARRIER_GOLD, 3, cv2.LINE_AA)
        cv2.rectangle(
            frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), CARRIER_GOLD, 2, cv2.LINE_AA
        )

    # Main bounding rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    # Tactical corner markers
    corner_len = max(6, min(20, int((x2 - x1) * 0.2)))
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, 3, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, 3, cv2.LINE_AA)

    # Label text: e.g. "football goal 38%" or "T1 #8 BALL 87%"
    if det.get("track_id") is not None and det.get("team_id") is not None:
        team_id = det.get("team_id")
        team_tag = f"T{team_id}" if team_id in (1, 2) else "OTH"
        ball_tag = " BALL" if has_ball else ""
        label_text = f"{team_tag} #{det.get('track_id')}{ball_tag} {int(conf * 100)}%"
    elif cls_name in FOUL_LABELS:
        label_text = f"{FOUL_LABELS[cls_name]} {int(conf * 100)}%"
    else:
        label_text = f"{cls_name.capitalize()} {int(conf * 100)}%"
    font_scale = max(0.35, min(0.65, w / 2400.0))
    thickness = 1
    (lbl_w, lbl_h), _baseline = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )

    badge_y1 = max(0, y1 - lbl_h - 8)
    badge_y2 = y1
    badge_x2 = min(w, x1 + lbl_w + 10)

    # Dark filled badge background
    cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), (25, 25, 25), -1)
    cv2.rectangle(
        frame,
        (x1, badge_y1),
        (badge_x2, badge_y2),
        CARRIER_GOLD if has_ball else color,
        1,
        cv2.LINE_AA,
    )

    # Badge text
    cv2.putText(
        frame,
        label_text,
        (x1 + 5, badge_y2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _put(frame, text, org, scale, color, thick=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(frame, text, org, font, scale, color, thick, cv2.LINE_AA)


def draw_possession_hud(
    frame: np.ndarray,
    state: dict[str, Any] | None,
    top_offset: int,
) -> None:
    """Team 1 vs Team 2 possession strip with kit swatches, split bar and counters."""
    if not state:
        return
    h, w = frame.shape[:2]
    strip_h = max(26, int(h * 0.05))
    y0 = top_offset
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (w, y0 + strip_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    teams = {t["team_id"]: t for t in state.get("teams", [])}
    pct = state.get("possession_percent", {})
    p1, p2 = float(pct.get("team_1", 0.0)), float(pct.get("team_2", 0.0))
    font_scale = max(0.38, w / 2600.0)
    mid_y = y0 + strip_h // 2
    white = (255, 255, 255)

    def team_text(team_id: int, value: float) -> str:
        t = teams.get(team_id, {})
        name = t.get("color_name") or "?"
        losses, passes = t.get("losses", 0), t.get("passes", 0)
        return f"TEAM {team_id} ({name}) {value:.0f}%  L:{losses} P:{passes}"

    sw = max(10, strip_h // 2)
    c1 = hex_to_bgr(teams.get(1, {}).get("color_hex"))
    c2 = hex_to_bgr(teams.get(2, {}).get("color_hex"))
    sy1, sy2 = mid_y - sw // 2, mid_y + sw // 2

    # Left: team 1
    cv2.rectangle(frame, (10, sy1), (10 + sw, sy2), c1, -1)
    cv2.rectangle(frame, (10, sy1), (10 + sw, sy2), white, 1)
    _put(frame, team_text(1, p1), (16 + sw, mid_y + 5), font_scale, white)

    # Right: team 2
    t2 = team_text(2, p2)
    (tw, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    rx = w - 10 - sw
    cv2.rectangle(frame, (rx, sy1), (rx + sw, sy2), c2, -1)
    cv2.rectangle(frame, (rx, sy1), (rx + sw, sy2), white, 1)
    _put(frame, t2, (rx - 6 - tw, mid_y + 5), font_scale, white)

    # Centre split bar
    bar_w = max(60, int(w * 0.18))
    bx1 = w // 2 - bar_w // 2
    by1, by2 = mid_y - 4, mid_y + 4
    total = p1 + p2
    split = bx1 + (int(bar_w * p1 / total) if total > 0 else bar_w // 2)
    cv2.rectangle(frame, (bx1, by1), (split, by2), c1, -1)
    cv2.rectangle(frame, (split, by1), (bx1 + bar_w, by2), c2, -1)
    cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by2), white, 1)

    carrier = state.get("carrier")
    status = state.get("status", "idle")
    if carrier and carrier.get("track_id") is not None:
        status_text = f"BALL: {carrier.get('team_label')} #{carrier.get('track_id')}"
    elif status == "in_transit":
        status_text = "BALL IN TRANSIT"
    else:
        status_text = "NO CARRIER"
    score = state.get("score") or {}
    if state.get("goals_enabled") or score.get("team_1") or score.get("team_2"):
        status_text = (
            f"GOALS {score.get('team_1', 0)}-{score.get('team_2', 0)}   {status_text}"
        )
    small = font_scale * 0.9
    (st_w, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, small, 1)
    ty = y0 + strip_h + 14
    _put(frame, status_text, (w // 2 - st_w // 2, ty), small, CARRIER_GOLD)


def draw_goal_mouths(frame: np.ndarray, mouths: list[Any]) -> None:
    """Thin outline of each marked goal mouth, with its goal line emphasised."""
    h, w = frame.shape[:2]

    def px(p):
        return round(p[0] / 100.0 * w), round(p[1] / 100.0 * h)

    for m in mouths:
        pts = np.array([px(p) for p in m.polygon()], dtype=np.int32)
        cv2.polylines(frame, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(
            frame,
            px(m.post_left_bottom),
            px(m.post_right_bottom),
            CARRIER_GOLD,
            2,
            cv2.LINE_AA,
        )


def draw_possession_banner(
    frame: np.ndarray,
    event: dict[str, Any],
    progress: float,
) -> None:
    """Animated centre banner: slides/scales in, pulses, then fades out.

    ``progress`` runs 0 -> 1 over the banner lifetime.
    """
    h, w = frame.shape[:2]
    lost = event.get("status") == "lost"
    title = "POSSESSION LOST!" if lost else "POSSESSION NOT LOST (SAME TEAM)"
    color = LOST_RED if lost else NOT_LOST_GREEN
    sub = str(event.get("description", ""))

    # Ease in for the first 15%, fade out over the last 25%.
    if progress < 0.15:
        appear = progress / 0.15
    elif progress > 0.75:
        appear = max(0.0, (1.0 - progress) / 0.25)
    else:
        appear = 1.0
    pulse = 0.5 + 0.5 * math.sin(progress * math.pi * 6)

    scale = max(0.6, w / 1100.0) * (0.85 + 0.15 * appear)
    thick = max(2, round(scale * 2))
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    sub_scale = scale * 0.45
    (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, sub_scale, 1)

    pad = int(14 * scale)
    box_w = min(w - 4, max(tw, sw) + pad * 2)
    box_h = th + sh + pad * 3
    cx = w // 2
    cy = int(h * 0.30 - (1.0 - appear) * h * 0.06)
    x1, y1 = max(2, cx - box_w // 2), max(2, cy - box_h // 2)
    x2, y2 = min(w - 2, x1 + box_w), min(h - 2, y1 + box_h)

    alpha = 0.82 * appear
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    border = tuple(int(c + (255 - c) * pulse * 0.6) for c in color)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border, thick, cv2.LINE_AA)

    if appear > 0.05:
        white = (255, 255, 255)
        _put(
            frame,
            title,
            (cx - tw // 2, y1 + pad + th),
            scale,
            white,
            thick,
            cv2.FONT_HERSHEY_DUPLEX,
        )
        _put(frame, sub, (cx - sw // 2, y1 + pad * 2 + th + sh), sub_scale, white)


def encode_chunk_ffmpeg(
    frames: list[np.ndarray],
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> bool:
    """Encodes a list of annotated frames into an H.264 MP4 file using ffmpeg."""
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "bgr24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        raw_data = b"".join(f.tobytes() for f in frames)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        proc.communicate(input=raw_data, timeout=30)
        return (
            proc.returncode == 0
            and output_path.exists()
            and output_path.stat().st_size > 0
        )
    except Exception as e:  # noqa: BLE001
        logger.error(f"FFmpeg encoding error for {output_path}: {e}")
        return False


def concatenate_chunks_ffmpeg(
    chunk_paths: list[Path],
    output_path: Path,
) -> bool:
    """Concatenates all chunk MP4s into a single full annotated MP4 file."""
    list_file = output_path.parent / "concat_list.txt"
    try:
        with open(list_file, "w", encoding="utf-8") as f:
            f.writelines(f"file '{p.name}'\n" for p in chunk_paths)

        cmd = [
            FFMPEG_EXE,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        res = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        if list_file.exists():
            list_file.unlink()
        return (
            res.returncode == 0
            and output_path.exists()
            and output_path.stat().st_size > 0
        )
    except Exception as e:  # noqa: BLE001
        logger.error(f"FFmpeg concatenate error for {output_path}: {e}")
        if list_file.exists():
            list_file.unlink()
        return False


MAX_OUTPUT_WIDTH = 1920
TEAM_FALLBACK_BGR = {1: (235, 160, 40), 2: (40, 60, 230)}
EVENT_PRIORITY: dict[str, int] = {"goal": 0, "foul": 1}
"""Banner priority (lower wins; every other event is 2)."""


def banner_rank(event: dict[str, Any] | None) -> int:
    if not event:
        return 99
    return EVENT_PRIORITY.get(str(event.get("type")), 2)


def should_replace_banner(
    current: dict[str, Any] | None,
    elapsed_frames: int,
    banner_frames: int,
    new: dict[str, Any] | None,
) -> bool:
    """Whether ``new`` may take over the banner slot.

    An expired (or empty) slot always can. A banner that is still showing is only
    replaced by an event of the same or higher priority, so a foul (or pass) never
    overwrites a goal banner that is still on screen.
    """
    if not new:
        return False
    if current is None or elapsed_frames >= banner_frames:
        return True
    return banner_rank(new) <= banner_rank(current)


EVENT_STYLES = EVENT_BANNER_STYLE = {
    "goal": ("GOAL!", (0, 190, 255)),
    "foul": ("FOUL!", (40, 40, 235)),
    "pass": ("PASS", NOT_LOST_GREEN),
    "interception": ("INTERCEPTION", LOST_RED),
    "tackle": ("BALL WON", LOST_RED),
    "out": ("OUT OF PLAY", (120, 120, 120)),
}


def output_size(
    width: int, height: int, max_width: int = MAX_OUTPUT_WIDTH
) -> tuple[int, int]:
    """Even output dimensions, downscaled so wide panoramas stay light to stream."""
    if width > max_width:
        scale = max_width / width
        width, height = max_width, round(height * scale)
    return width - width % 2, height - height % 2


class StreamingChunkEncoder:
    """Pipes frames straight into ffmpeg so a chunk is never buffered in RAM."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int):
        self.output_path = output_path
        self.width, self.height = width, height
        self.frames = 0
        cmd = [
            FFMPEG_EXE,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{width}x{height}",
            "-pix_fmt",
            "bgr24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_AREA
            )
        try:
            self.proc.stdin.write(frame.tobytes())
            self.frames += 1
        except (BrokenPipeError, OSError) as e:
            logger.error(f"FFmpeg pipe error for {self.output_path}: {e}")

    def close(self) -> bool:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=120)
        except Exception as e:  # noqa: BLE001
            logger.error(f"FFmpeg finalize error for {self.output_path}: {e}")
            self.proc.kill()
            return False
        return (
            self.proc.returncode == 0
            and self.output_path.exists()
            and self.output_path.stat().st_size > 0
        )


def _team_bgr(team: int | None, teams_state: dict[int, Any]) -> tuple[int, int, int]:
    hex_color = (teams_state.get(team) or {}).get("color_hex") if team else None
    return hex_to_bgr(hex_color, default=TEAM_FALLBACK_BGR.get(team, (200, 200, 200)))


def draw_minimap(
    frame: np.ndarray,
    analytics_state: dict[str, Any] | None,
    pitch_length: float,
    pitch_width: float,
    teams_state: dict[int, Any],
) -> None:
    """Top-down 2D pitch (homography view) with players and the ball, bottom-centre."""
    if not analytics_state:
        return
    from app.services.pitch_homography import pitch_line_segments

    h, w = frame.shape[:2]
    map_w = max(160, min(int(w * 0.24), int(h * 0.42 * pitch_length / pitch_width)))
    map_h = int(map_w * pitch_width / pitch_length)
    pad = max(6, map_w // 30)
    x0 = w // 2 - (map_w + 2 * pad) // 2
    y0 = h - map_h - 2 * pad - 8
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x0, y0),
        (x0 + map_w + 2 * pad, y0 + map_h + 2 * pad),
        (40, 95, 30),
        -1,
    )
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    sx, sy = map_w / pitch_length, map_h / pitch_width
    ox, oy = x0 + pad, y0 + pad

    def to_px(x: float, y: float) -> tuple[int, int]:
        return int(ox + x * sx), int(oy + y * sy)

    for seg in pitch_line_segments(pitch_length, pitch_width, step=2.0):
        pts = np.array([to_px(x, y) for x, y in seg], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (235, 235, 235), 1, cv2.LINE_AA)

    r = max(3, map_w // 90)
    for p in analytics_state.get("players", []):
        c = _team_bgr(p.get("team"), teams_state)
        cx, cy = to_px(p["x"], p["y"])
        cv2.circle(frame, (cx, cy), r, c, -1, cv2.LINE_AA)
        cv2.circle(
            frame,
            (cx, cy),
            r,
            (255, 255, 255) if p.get("has_ball") else (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        if p.get("has_ball"):
            cv2.circle(frame, (cx, cy), r + 3, CARRIER_GOLD, 2, cv2.LINE_AA)
    ball = analytics_state.get("ball")
    if ball:
        bx, by = to_px(ball[0], ball[1])
        color = (
            (255, 255, 255) if analytics_state.get("ball_detected") else (160, 160, 160)
        )
        cv2.circle(frame, (bx, by), max(2, r - 1), color, -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), max(2, r - 1), (0, 0, 0), 1, cv2.LINE_AA)


PANEL_BG = (24, 24, 24)
FEED_MAX = 7  # events listed in the side panel


def panel_band_height(out_w: int, out_h: int) -> int:
    """Height of the band under the video that holds the 2D map + event feed."""
    band = max(220, min(480, int(out_w * 0.22), int(out_h * 0.9)))
    return band - band % 2


def draw_minimap_panel(
    panel: np.ndarray,
    analytics_state: dict[str, Any] | None,
    pitch_length: float,
    pitch_width: float,
    teams_state: dict[int, Any],
) -> None:
    """Top-down 2D pitch filling ``panel`` (its own space, not over the video)."""
    from app.services.pitch_homography import pitch_line_segments

    h, w = panel.shape[:2]
    panel[:] = PANEL_BG
    pad = max(8, h // 20)
    title_h = max(16, h // 12)
    _put(
        panel,
        "2D PITCH VIEW",
        (pad, pad + title_h - 4),
        max(0.4, h / 600),
        (200, 200, 200),
    )
    avail_w, avail_h = w - 2 * pad, h - 3 * pad - title_h
    if not analytics_state or avail_w < 20 or avail_h < 20:
        _put(
            panel,
            "Pitch not calibrated",
            (pad, h // 2),
            max(0.4, h / 600),
            (150, 150, 150),
        )
        return
    sc = min(avail_w / pitch_length, avail_h / pitch_width)
    map_w, map_h = int(pitch_length * sc), int(pitch_width * sc)
    ox = (w - map_w) // 2
    oy = pad * 2 + title_h + (avail_h - map_h) // 2
    cv2.rectangle(
        panel, (ox - 4, oy - 4), (ox + map_w + 4, oy + map_h + 4), (40, 95, 30), -1
    )

    def to_px(x: float, y: float) -> tuple[int, int]:
        return int(ox + x * sc), int(oy + y * sc)

    for seg in pitch_line_segments(pitch_length, pitch_width, step=2.0):
        pts = np.array([to_px(x, y) for x, y in seg], dtype=np.int32)
        cv2.polylines(panel, [pts], False, (235, 235, 235), 1, cv2.LINE_AA)
    r = max(3, map_w // 90)
    for p in analytics_state.get("players", []):
        c = _team_bgr(p.get("team"), teams_state)
        cx, cy = to_px(p["x"], p["y"])
        cv2.circle(panel, (cx, cy), r, c, -1, cv2.LINE_AA)
        edge = (255, 255, 255) if p.get("has_ball") else (20, 20, 20)
        cv2.circle(panel, (cx, cy), r, edge, 1, cv2.LINE_AA)
        if p.get("has_ball"):
            cv2.circle(panel, (cx, cy), r + 3, CARRIER_GOLD, 2, cv2.LINE_AA)
    ball = analytics_state.get("ball")
    if ball:
        bx, by = to_px(ball[0], ball[1])
        color = (
            (255, 255, 255) if analytics_state.get("ball_detected") else (160, 160, 160)
        )
        cv2.circle(panel, (bx, by), max(2, r - 1), color, -1, cv2.LINE_AA)
        cv2.circle(panel, (bx, by), max(2, r - 1), (0, 0, 0), 1, cv2.LINE_AA)


def feed_entry(
    event: dict[str, Any], is_analytics: bool, t_sec: float
) -> dict[str, Any]:
    """Event -> row for the side feed (same titles/colours as the old banners)."""
    if is_analytics:
        title, color = EVENT_BANNER_STYLE.get(
            event.get("type"), ("EVENT", (90, 90, 90))
        )
    else:
        lost = event.get("status") == "lost"
        title = "POSSESSION LOST" if lost else "POSSESSION KEPT"
        color = LOST_RED if lost else NOT_LOST_GREEN
    return {
        "t": float(event.get("timestamp", t_sec) or t_sec),
        "title": title,
        "color": color,
        "description": str(event.get("description", "")),
    }


def draw_event_panel(
    panel: np.ndarray,
    feed: list[dict[str, Any]],
    active: dict[str, Any] | None,
    progress: float,
) -> None:
    """Event list (pass / foul / goal / ...) in its own space, newest first.
    ``active`` is the event currently highlighted (what used to be a banner)."""
    h, w = panel.shape[:2]
    panel[:] = PANEL_BG
    pad = max(8, h // 20)
    scale = max(0.4, h / 600)
    title_h = max(16, h // 12)
    _put(panel, "MATCH EVENTS", (pad, pad + title_h - 4), scale, (200, 200, 200))
    if not feed:
        _put(
            panel, "No events yet", (pad, pad * 2 + title_h * 2), scale, (150, 150, 150)
        )
        return
    row_h = max(28, (h - 2 * pad - title_h) // FEED_MAX)
    y = pad * 2 + title_h
    pulse = 0.5 + 0.5 * math.sin(progress * math.pi * 6)
    for i, ev in enumerate(reversed(feed[-FEED_MAX:])):
        if y + row_h > h:
            break
        color = ev["color"]
        highlight = i == 0 and active is not None and progress < 1.0
        bg = color if highlight else (45, 45, 45)
        cv2.rectangle(panel, (pad, y), (w - pad, y + row_h - 4), bg, -1)
        if highlight:
            border = tuple(int(c + (255 - c) * pulse * 0.6) for c in color)
            cv2.rectangle(
                panel, (pad, y), (w - pad, y + row_h - 4), border, 2, cv2.LINE_AA
            )
        else:
            cv2.rectangle(panel, (pad, y), (pad + 6, y + row_h - 4), color, -1)
        m, s = divmod(int(ev["t"]), 60)
        head = f"{m:02d}:{s:02d}  {ev['title']}"
        base = y + int(row_h * 0.62)
        _put(
            panel,
            head,
            (pad + 14, base),
            scale,
            (255, 255, 255),
            1,
            cv2.FONT_HERSHEY_DUPLEX,
        )
        (hw, _), _ = cv2.getTextSize(head, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
        desc = ev["description"]
        room = w - pad * 2 - hw - 34
        sub = scale * 0.8
        while (
            desc
            and cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, sub, 1)[0][0] > room
        ):
            desc = desc[:-2]
        if desc and room > 20:
            _put(panel, desc, (pad + 28 + hw, base), sub, (225, 225, 225))
        y += row_h


def compose_with_panels(
    frame: np.ndarray,
    out_w: int,
    out_h: int,
    band_h: int,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """Video on top, [2D map | event feed] band underneath."""
    if frame.shape[1] != out_w or frame.shape[0] != out_h:
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    band = np.hstack([left, right])
    cv2.line(band, (left.shape[1], 0), (left.shape[1], band_h), (70, 70, 70), 2)
    cv2.line(band, (0, 0), (out_w, 0), (70, 70, 70), 2)
    return np.vstack([frame, band])


def draw_scoreboard(
    frame: np.ndarray,
    analytics_state: dict[str, Any] | None,
    teams_state: dict[int, Any],
    top_offset: int,
    show_fouls: bool = False,
) -> None:
    """Score + possession % + passes (+ fouls) under the possession strip."""
    if not analytics_state:
        return
    _h, w = frame.shape[:2]
    score = analytics_state.get("score", {})
    pct = analytics_state.get("possession_percent", {})
    passes = analytics_state.get("passes", {})
    text = (
        f"T1 {score.get('team_1', 0)} - {score.get('team_2', 0)} T2   |   "
        f"POSS {pct.get('team_1', 0):.0f}% / {pct.get('team_2', 0):.0f}%   |   "
        f"PASSES {passes.get('team_1', 0)} / {passes.get('team_2', 0)}"
    )
    if show_fouls:
        fouls = analytics_state.get("fouls", {})
        text += f"   |   FOULS {fouls.get('team_1', 0)} / {fouls.get('team_2', 0)}"

    scale = max(0.45, w / 2400.0)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x1, y1 = w // 2 - tw // 2 - 12, top_offset + 22
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x1 + tw + 24, y1 + th + 14), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(
        frame, (x1, y1), (x1 + 8, y1 + th + 14), _team_bgr(1, teams_state), -1
    )
    cv2.rectangle(
        frame,
        (x1 + tw + 16, y1),
        (x1 + tw + 24, y1 + th + 14),
        _team_bgr(2, teams_state),
        -1,
    )
    _put(frame, text, (x1 + 12, y1 + th + 7), scale, (255, 255, 255))


def draw_event_banner(
    frame: np.ndarray, event: dict[str, Any], progress: float
) -> None:
    """Analytics event banner (goal / pass / interception / tackle / out)."""
    title, color = EVENT_BANNER_STYLE.get(event.get("type"), ("EVENT", (90, 90, 90)))
    _draw_banner_titled(frame, title, event, progress, color)


def _draw_banner_titled(
    frame: np.ndarray,
    title: str,
    event: dict[str, Any],
    progress: float,
    color: tuple[int, int, int],
) -> None:
    h, w = frame.shape[:2]
    sub = str(event.get("description", ""))
    appear = (
        progress / 0.15
        if progress < 0.15
        else (max(0.0, (1 - progress) / 0.25) if progress > 0.75 else 1.0)
    )
    pulse = 0.5 + 0.5 * math.sin(progress * math.pi * 6)
    scale = max(0.6, w / 1100.0) * (0.85 + 0.15 * appear)
    thick = max(2, round(scale * 2))
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    sub_scale = scale * 0.45
    (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, sub_scale, 1)
    pad = int(14 * scale)
    box_w, box_h = min(w - 4, max(tw, sw) + pad * 2), th + sh + pad * 3
    cx, cy = w // 2, int(h * 0.30 - (1.0 - appear) * h * 0.06)
    x1, y1 = max(2, cx - box_w // 2), max(2, cy - box_h // 2)
    x2, y2 = min(w - 2, x1 + box_w), min(h - 2, y1 + box_h)
    alpha = 0.82 * appear
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    border = tuple(int(c + (255 - c) * pulse * 0.6) for c in color)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border, thick, cv2.LINE_AA)
    if appear > 0.05:
        _put(
            frame,
            title,
            (cx - tw // 2, y1 + pad + th),
            scale,
            (255, 255, 255),
            thick,
            cv2.FONT_HERSHEY_DUPLEX,
        )
        _put(
            frame,
            sub,
            (cx - sw // 2, y1 + pad * 2 + th + sh),
            sub_scale,
            (255, 255, 255),
        )


PASS_LINE_BGR = (255, 200, 40)  # bright cyan-blue, distinct from class box colours


def _dashed_line(frame, p1, p2, color, thick, dash=14, gap=9) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        a = (int(x1 + ux * pos), int(y1 + uy * pos))
        b = (int(x1 + ux * end), int(y1 + uy * end))
        cv2.line(frame, a, b, color, thick, cv2.LINE_AA)
        pos = end + gap


def draw_pass_lines(
    frame: np.ndarray,
    in_flight: tuple[tuple[float, float], tuple[float, float]] | None,
    last_pass: dict[str, Any] | None,
    pass_number: int,
    progress: float,
) -> None:
    """2D pass overlay: dashed passer->ball line while the ball travels, then a
    solid passer->receiver arrow labelled ``PASS #n`` that fades out
    (``progress`` 0..1 through its display window)."""
    h, w = frame.shape[:2]
    thick = max(2, round(min(w, h) / 360))

    if in_flight is not None:
        (px, py), (bx, by) = in_flight
        _dashed_line(frame, (px, py), (bx, by), PASS_LINE_BGR, thick)
        cv2.circle(
            frame, (int(px), int(py)), thick * 3, PASS_LINE_BGR, thick, cv2.LINE_AA
        )

    if last_pass is None or progress >= 1.0:
        return
    fx, fy = last_pass["from_pos"]
    tx, ty = last_pass["to_pos"]
    overlay = frame.copy()
    p1, p2 = (int(fx), int(fy)), (int(tx), int(ty))
    cv2.arrowedLine(
        overlay, p1, p2, PASS_LINE_BGR, thick + 1, cv2.LINE_AA, tipLength=0.08
    )
    cv2.circle(overlay, p1, thick * 3, PASS_LINE_BGR, -1, cv2.LINE_AA)
    cv2.circle(overlay, p2, thick * 3, PASS_LINE_BGR, -1, cv2.LINE_AA)
    label = f"PASS #{pass_number}"
    scale = max(0.45, min(w, h) / 900)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - thick * 4
    mx = max(4, min(w - tw - 8, mx - tw // 2))
    my = max(th + 8, my)
    cv2.rectangle(
        overlay, (mx - 4, my - th - 6), (mx + tw + 4, my + 4), (20, 20, 20), -1
    )
    cv2.putText(
        overlay,
        label,
        (mx, my),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        PASS_LINE_BGR,
        2,
        cv2.LINE_AA,
    )
    alpha = 1.0 if progress < 0.6 else max(0.0, 1.0 - (progress - 0.6) / 0.4)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)


def add_pass_2d(event: dict[str, Any], width: int, height: int, mapper: Any) -> None:
    """Adds 2D coordinates to a pass event: ``from_xy``/``to_xy`` normalised to the
    frame (0..1) and, with a pitch calibration, ``from_pitch``/``to_pitch`` in metres."""
    w, h = max(1, width), max(1, height)
    (fx, fy), (tx, ty) = event["from_pos"], event["to_pos"]
    event["from_xy"] = [round(fx / w, 4), round(fy / h, 4)]
    event["to_xy"] = [round(tx / w, 4), round(ty / h, 4)]
    if mapper is not None:
        pts = mapper.image_to_pitch([[fx, fy], [tx, ty]])
        event["from_pitch"] = [round(float(v), 2) for v in pts[0]]
        event["to_pitch"] = [round(float(v), 2) for v in pts[1]]


def analytics_pass_event(
    evt: dict[str, Any], mapper: Any, width: int, height: int
) -> dict[str, Any]:
    """A MatchAnalytics ``pass`` event in the PassDetector event format."""
    start, end = evt.get("start"), evt.get("end")
    out: dict[str, Any] = {
        "from_player": evt.get("from_player"),
        "to_player": evt.get("to_player"),
        "team": evt.get("team"),
        "start_time": evt.get("timestamp"),
        "end_time": evt.get("timestamp"),
        "distance_m": evt.get("distance_m"),
        "source": "match_analytics",
    }
    if start is not None and end is not None:
        img = mapper.pitch_to_image([start, end])
        out["from_pos"] = [round(float(v), 1) for v in img[0]]
        out["to_pos"] = [round(float(v), 1) for v in img[1]]
        w, h = max(1, width), max(1, height)
        out["from_xy"] = [
            round(out["from_pos"][0] / w, 4),
            round(out["from_pos"][1] / h, 4),
        ]
        out["to_xy"] = [round(out["to_pos"][0] / w, 4), round(out["to_pos"][1] / h, 4)]
        out["from_pitch"] = [round(float(v), 2) for v in start]
        out["to_pitch"] = [round(float(v), 2) for v in end]
    return out


def draw_passes_hud(frame: np.ndarray, total_passes: int) -> None:
    """Small top-right badge with the running pass count (Passes tab videos)."""
    h, w = frame.shape[:2]
    scale = max(0.5, min(w, h) / 800)
    label = f"PASSES: {total_passes}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    top = max(30, int(h * 0.055)) + 8
    x2, x1 = w - 10, w - 10 - tw - 16
    cv2.rectangle(frame, (x1, top), (x2, top + th + 14), (20, 20, 20), -1)
    cv2.putText(
        frame,
        label,
        (x1 + 8, top + th + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        PASS_LINE_BGR,
        2,
        cv2.LINE_AA,
    )


def filter_off_pitch(
    detections: list[dict[str, Any]],
    mapper: Any,
    width: int,
    height: int,
    margin_m: float = 4.0,
) -> list[dict[str, Any]]:
    """Drop players/balls whose ground point maps far outside the pitch (bench, crowd)."""
    keep_classes = (*model_config.PLAYER_CLASSES, model_config.BALL_CLASS)
    targets = [d for d in detections if str(d.get("class", "")).lower() in keep_classes]
    if not targets:
        return detections
    pts = np.array(
        [
            ((d["x"] + d["w"] / 2) / 100.0 * width, (d["y"] + d["h"]) / 100.0 * height)
            for d in targets
        ]
    )
    pitch = mapper.image_to_pitch(pts)
    drop = {
        id(d)
        for d, xy in zip(targets, pitch, strict=False)
        if not (np.all(np.isfinite(xy)) and mapper.is_on_pitch(xy, margin_m))
    }
    return [d for d in detections if id(d) not in drop]


def chunk_possession(
    tracker: TeamPossessionTracker, first_event_number: int
) -> dict[str, Any]:
    """Possession snapshot for one chunk: running totals + events logged in it."""
    summary = tracker.get_summary(max_events=tracker.max_events)
    events = [
        e
        for e in summary["events"]
        if int(str(e["id"]).split("-")[-1]) > first_event_number
    ]
    return {
        "possession_percent": summary["possession_percent"],
        "total_losses": summary["total_losses"],
        "total_passes": summary["total_passes"],
        "events": events,
        "score": summary["goals"]["score"],
        "fouls": summary["fouls"]["fouls"],
    }


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _log_urls(job_id: str) -> dict[str, str]:
    base = f"/api/videos/jobs/{job_id}"
    return {
        "players_csv": f"{base}/players_log.csv",
        "ball_csv": f"{base}/ball_log.csv",
        "events_json": f"{base}/events.json",
        "match_stats_json": f"{base}/match_stats.json",
        "heatmaps_json": f"{base}/heatmaps.json",
    }


def download_remote_video(url: str, dest: Path) -> Path:
    """Downloads a remote video (e.g. a Supabase signed URL) to ``dest``.

    This runs in the worker thread, never in a request handler: a session video
    is tens of megabytes, and holding an HTTP response open for the whole
    transfer is what made the browser give up with "Failed to fetch".
    """
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        urllib.request.urlopen(url, timeout=60) as response,
        open(dest, "wb") as out,
    ):
        shutil.copyfileobj(response, out, length=1024 * 1024)
    if not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError("downloaded file is empty")
    return dest


def run_chunked_annotation_worker(
    job_id: str,
    video_source_path: Path | None,
    output_dir: Path,
    chunk_duration_sec: float,
    confidence_threshold: float,
    class_confidences: dict[str, float],
    burn_boxes: bool,
    parse_detections_fn: Any,
    model_obj: Any,
    infer_fps: float = 15.0,
    detect_fn: Any = None,
    pitch_mapper: Any = None,
    max_duration_sec: float | None = None,
    passes_only: bool = False,
    remote_video_url: str | None = None,
    goal_mouths: list[Any] | None = None,
    foul_detect_fn: Any = None,
    reference: Any = None,
) -> None:
    """Worker function executing in a background thread to annotate 5s chunks progressively.

    ``reference`` (``reference_events.ReferenceLog``) is set only for a registered
    camera pair: passes, goals and fouls then come from that hand-made log and
    possession is computed from it; pass/goal/foul detection results are ignored.
    Player/ball detection, tracking, heatmaps and CSV logs run as usual.

    ``foul_detect_fn(frame) -> list[dict]`` runs the separate foul model on the same
    inferred frames (``None`` = no foul detection). Its boxes are kept out of the main
    detections, so off-pitch filtering, passes and goals never see them.

    ``goal_mouths`` are the user's goal landmarks (``goal_landmarks.GoalMouth``); goals
    are detected only from them, in calibrated and uncalibrated runs alike.

    ``passes_only`` (Passes tab): no team / jersey-colour classification, no possession
    or match analytics. Only detection boxes, pass counting and 2D pass lines.

    Inference runs every ``round(fps / infer_fps)`` frames (e.g. 15 fps -> 2-frame stride
    on 30 fps video) so fast passes and turnovers are caught by the possession tracker.

    With a ``pitch_mapper`` (landmark homography) the worker also projects players and
    the ball onto the pitch, runs ``MatchAnalytics`` (possession, passes, goals, out of
    play), draws a 2D minimap and writes players/ball CSV logs plus events/stats JSON.
    """
    from app.services.match_analytics import MatchAnalytics

    logger.info(f"Starting chunked annotation job {job_id} for {video_source_path}")
    analytics: MatchAnalytics | None = None

    try:
        if remote_video_url and (
            video_source_path is None or not video_source_path.exists()
        ):
            # Fetch the session video here rather than in the request handler.
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["stage"] = "downloading"
            logger.info(f"Job {job_id}: downloading session video")
            try:
                video_source_path = download_remote_video(
                    remote_video_url, output_dir / "source.mp4"
                )
            except Exception as dl_err:
                raise RuntimeError(
                    f"Could not download the session video: {dl_err}"
                ) from dl_err
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["stage"] = "analysing"

        if video_source_path is None:
            raise RuntimeError("No video source was provided for this job")

        cap = cv2.VideoCapture(str(video_source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open input video: {video_source_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        if max_duration_sec and max_duration_sec > 0 and total_frames > 0:
            total_frames = min(total_frames, round(max_duration_sec * fps))
        duration_sec = total_frames / fps if fps > 0 else 0.0
        out_w, out_h = output_size(width, height)
        # 2D map + event feed live in a band under the video, not on top of it.
        use_panels = burn_boxes and not passes_only
        band_h = panel_band_height(out_w, out_h) if use_panels else 0
        map_panel_w = min(int(band_h * 1.6), int(out_w * 0.55))
        map_panel_w -= map_panel_w % 2
        enc_h = out_h + band_h

        chunk_frames_target = max(1, round(fps * chunk_duration_sec))
        total_chunks = (
            max(1, math.ceil(total_frames / chunk_frames_target))
            if total_frames > 0
            else 1
        )

        mapper = (
            pitch_mapper.scaled_to(width, height) if pitch_mapper is not None else None
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        if mapper is not None and not passes_only:
            analytics = MatchAnalytics(mapper, log_dir=output_dir)

        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["total_chunks"] = total_chunks
                JOBS[job_id]["duration_sec"] = round(duration_sec, 2)
                JOBS[job_id]["fps"] = round(fps, 1)
                JOBS[job_id]["resolution"] = f"{width}x{height}"
                JOBS[job_id]["output_resolution"] = f"{out_w}x{enc_h}"
                JOBS[job_id]["calibrated"] = mapper is not None
                if analytics is not None:
                    JOBS[job_id]["logs"] = _log_urls(job_id)

        chunk_files: list[Path] = []
        frame_idx = 0
        # Passes tab: progressive per-window coaching feedback (RAG + LLM).
        # Created up front so cues generate in the background while chunks encode.
        feedback_session = None
        if passes_only:
            from app.services.drill_feedback import create_feedback_session

            feedback_session = create_feedback_session()

        chunk_idx = 0

        effective_infer_fps = max(0.5, min(float(infer_fps or 15.0), fps))
        infer_interval = max(1, round(fps / effective_infer_fps))
        goal_roi_interval = max(1, round(fps / min(15.0, fps)))
        min_conf = min([confidence_threshold, *class_confidences.values()])
        tracker = (
            None if passes_only else TeamPossessionTracker(goal_mouths=goal_mouths)
        )
        # Team-agnostic pass counter, shared across chunks so boundary passes count once.
        # Calibrated: the pixel detector measures in pitch metres (same 3 m rule as
        # MatchAnalytics). In full calibrated runs the counted passes come straight
        # from MatchAnalytics, so the job total equals the match stats.
        pass_detector = PassDetector(sample_fps=fps / infer_interval, mapper=mapper)
        ball_tracker = BallTracker(mapper=mapper)
        passes_from_analytics = analytics is not None
        if reference is not None:
            foul_detect_fn = None  # fouls come from the reference log
        ref_t = -1.0  # reference events up to this time have been emitted
        total_passes = 0
        last_pass_event: dict[str, Any] | None = None
        last_pass_frame = 0
        pass_line_frames = max(1, round(fps * BANNER_DURATION_SEC))
        latest_state: dict[str, Any] | None = None
        analytics_state: dict[str, Any] | None = None
        banner_event: dict[str, Any] | None = None
        banner_is_analytics = False
        banner_start_frame = 0
        banner_frames = max(1, round(fps * BANNER_DURATION_SEC))
        event_feed: list[dict[str, Any]] = []
        feed_seen: set[tuple[Any, ...]] = set()

        def offer_banner(event: dict[str, Any] | None, is_analytics: bool) -> None:
            """Show ``event`` unless a higher-priority banner is still on screen."""
            nonlocal banner_event, banner_is_analytics, banner_start_frame
            if event is not None and use_panels:
                key = (
                    event.get("id"),
                    event.get("type") or event.get("status"),
                    event.get("timestamp"),
                    event.get("description"),
                )
                if key not in feed_seen:
                    feed_seen.add(key)
                    event_feed.append(feed_entry(event, is_analytics, frame_idx / fps))
            if should_replace_banner(
                banner_event, frame_idx - banner_start_frame, banner_frames, event
            ):
                banner_event = event
                banner_is_analytics = is_analytics
                banner_start_frame = frame_idx

        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["infer_fps"] = round(effective_infer_fps, 2)
                JOBS[job_id]["infer_interval_frames"] = infer_interval

        def run_detection(frame: np.ndarray) -> dict[str, Any]:
            if detect_fn is not None:
                return detect_fn(frame)
            results = model_obj(
                frame, imgsz=model_config.INFER_IMGSZ, conf=min_conf, verbose=False
            )
            return parse_detections_fn(
                results,
                conf_threshold=confidence_threshold,
                class_confidences=class_confidences,
            )

        reached_limit = False
        while not reached_limit:
            chunk_class_counts: dict[str, int] = model_config.empty_class_counts()
            chunk_total_detections = 0
            chunk_pass_events: list[dict[str, Any]] = []
            chunk_foul_events: list[dict[str, Any]] = []
            chunk_foul_counts: dict[str, int] = dict.fromkeys(
                model_config.FOUL_CLASSES, 0
            )
            chunk_start_sec = frame_idx / fps
            chunk_output_file = output_dir / f"chunk_{chunk_idx}.mp4"
            encoder: StreamingChunkEncoder | None = None

            frames_in_this_chunk = 0
            latest_parsed: dict[str, Any] = {"detections": [], "class_counts": {}}
            latest_fouls: list[dict[str, Any]] = []
            chunk_event_start = tracker.event_counter if tracker else 0
            chunk_match_event_start = analytics.event_counter if analytics else 0

            while frames_in_this_chunk < chunk_frames_target:
                if total_frames > 0 and frame_idx >= total_frames:
                    reached_limit = True
                    break
                ret, frame = cap.read()
                if not ret:
                    reached_limit = True
                    break

                if (frames_in_this_chunk % infer_interval == 0) and (
                    model_obj is not None or detect_fn is not None
                ):
                    timestamp = round(frame_idx / fps, 3)
                    try:
                        latest_parsed = run_detection(frame)
                        if mapper is not None:
                            latest_parsed["detections"] = filter_off_pitch(
                                latest_parsed.get("detections", []),
                                mapper,
                                width,
                                height,
                            )
                        # One physically plausible ball per frame (no teleports or
                        # mid-air reversals) before any possession/pass/goal logic.
                        latest_parsed["detections"] = ball_tracker.filter(
                            latest_parsed.get("detections", []),
                            timestamp,
                            width,
                            height,
                        )
                    except Exception as model_err:  # noqa: BLE001
                        logger.warning(f"Model inference exception: {model_err}")
                        latest_parsed = {"detections": [], "class_counts": {}}

                    frame_foul_dets: list[dict[str, Any]] | None = None
                    if foul_detect_fn is not None and not passes_only:
                        try:
                            frame_foul_dets = foul_detect_fn(frame) or []
                        except Exception as foul_err:  # noqa: BLE001
                            logger.warning(f"Foul model exception: {foul_err}")
                            frame_foul_dets = []
                        # Only boxes that pass the foul filters are drawn (set
                        # after tracking below); raw boxes are just counted.
                        latest_fouls = []
                        for d in frame_foul_dets:
                            cls_name = str(d.get("class", ""))
                            chunk_foul_counts[cls_name] = (
                                chunk_foul_counts.get(cls_name, 0) + 1
                            )

                    try:
                        pass_event = pass_detector.process(
                            latest_parsed.get("detections", []),
                            timestamp=timestamp,
                            frame_w=width,
                            frame_h=height,
                            frame=frame,
                        )
                        if (
                            pass_event is not None
                            and not passes_from_analytics
                            and reference is None
                        ):
                            add_pass_2d(pass_event, width, height, mapper)
                            chunk_pass_events.append(pass_event)
                            last_pass_event = pass_event
                            last_pass_frame = frame_idx
                    except Exception as pass_err:  # noqa: BLE001
                        logger.warning(f"Pass detection exception: {pass_err}")

                    frame_goal_event: dict[str, Any] | None = None
                    frame_foul_event: dict[str, Any] | None = None
                    if not passes_only:
                        try:
                            latest_state = tracker.process_frame(
                                frame,
                                latest_parsed.get("detections", []),
                                timestamp=timestamp,
                                foul_detections=frame_foul_dets,
                            )
                            frame_goal_event = latest_state.get("goal_event")
                            frame_foul_event = latest_state.get("foul_event")
                            if reference is not None:
                                # Logged events replace the detected ones.
                                frame_goal_event = frame_foul_event = None
                            if frame_foul_dets is not None:
                                latest_fouls = list(tracker.foul_detector.last_overlay)
                            if frame_foul_event:
                                chunk_foul_events.append(frame_foul_event)
                            if analytics is None and reference is None:
                                # Uncalibrated run: goal > foul > possession change.
                                offer_banner(frame_goal_event, True)
                                offer_banner(frame_foul_event, True)
                                offer_banner(latest_state.get("event"), False)
                        except Exception as track_err:  # noqa: BLE001
                            logger.warning(
                                f"Possession tracking exception: {track_err}"
                            )

                    if analytics is not None:
                        try:
                            analytics_state = analytics.process(
                                latest_parsed.get("detections", []),
                                timestamp=timestamp,
                                frame_index=frame_idx,
                                image_width=width,
                                image_height=height,
                                goal_event=frame_goal_event,
                                foul_event=frame_foul_event,
                            )
                            evts = analytics_state.get("events") or []
                            if reference is not None:
                                evts = []  # detected events ignored for this pair
                            for e in evts:
                                if e.get("type") == "pass":
                                    chunk_pass_events.append(
                                        analytics_pass_event(e, mapper, width, height)
                                    )
                            if evts:
                                # Goals, then fouls, take priority over other banners.
                                offer_banner(min(evts, key=banner_rank), True)
                            # Carrier highlight follows the analytics carrier.
                            carrier_id = (analytics_state.get("carrier") or {}).get(
                                "track_id"
                            )
                            for det in latest_parsed.get("detections", []):
                                if det.get("track_id") is not None:
                                    det["has_ball"] = det.get("track_id") == carrier_id
                        except Exception as an_err:  # noqa: BLE001
                            logger.warning(f"Match analytics exception: {an_err}")

                    if reference is not None:
                        # Emit the logged events that happened since the last sample.
                        for e in reference.events_between(ref_t, timestamp):
                            if e["type"] == "pass":
                                pe = (
                                    analytics_pass_event(e, mapper, width, height)
                                    if mapper is not None
                                    else {
                                        "team": e.get("team"),
                                        "start_time": e["timestamp"],
                                        "end_time": e["timestamp"],
                                        "distance_m": e.get("distance_m"),
                                    }
                                )
                                pe["source"] = "reference_log"
                                pe["completed"] = e.get("completed", True)
                                chunk_pass_events.append(pe)
                                if "from_pos" in pe:
                                    last_pass_event, last_pass_frame = pe, frame_idx
                            elif e["type"] == "foul":
                                chunk_foul_events.append(e)
                            offer_banner(e, True)
                        ref_t = timestamp
                        if analytics_state is not None:
                            analytics_state = reference.hud_state(
                                analytics_state, timestamp
                            )

                    counts = latest_parsed.get("class_counts", {})
                    for k, v in counts.items():
                        chunk_class_counts[k] = chunk_class_counts.get(k, 0) + v
                    chunk_total_detections += len(latest_parsed.get("detections", []))
                elif (
                    not passes_only
                    and reference is None
                    and tracker is not None
                    and tracker.goal_detector.roi_step_useful()
                    and infer_interval > goal_roi_interval
                    and (frames_in_this_chunk % goal_roi_interval == 0)
                ):
                    timestamp = round(frame_idx / fps, 3)
                    try:
                        roi_goal_event = tracker.process_goal_roi_frame(
                            frame,
                            latest_parsed.get("detections", []),
                            timestamp=timestamp,
                        )
                        if roi_goal_event is not None:
                            if latest_state is not None:
                                latest_state["score"] = dict(
                                    tracker.goal_detector.score_dict()
                                )
                                latest_state["goal_event"] = roi_goal_event
                            if analytics is not None:
                                applied = analytics._apply_goal(
                                    roi_goal_event, timestamp, analytics.ball_xy
                                )
                                if applied is not None:
                                    if analytics_state is not None:
                                        analytics_state["score"] = {
                                            "team_1": analytics.score[1],
                                            "team_2": analytics.score[2],
                                        }
                                    offer_banner(applied, True)
                            else:
                                offer_banner(roi_goal_event, True)
                    except Exception as roi_err:  # noqa: BLE001
                        logger.warning(f"Goal ROI step exception: {roi_err}")

                detections = latest_parsed.get("detections", [])
                counts = latest_parsed.get("class_counts", {})

                if burn_boxes:
                    if tracker is not None and tracker.goal_detector.enabled:
                        draw_goal_mouths(frame, tracker.goal_detector.goal_mouths)
                    for det in detections:
                        draw_detection_box(frame, det)
                    for det in latest_fouls:
                        draw_detection_box(frame, det)

                    if passes_only:
                        draw_passes_hud(frame, total_passes + len(chunk_pass_events))
                        try:
                            draw_pass_lines(
                                frame,
                                pass_detector.in_flight_line(),
                                last_pass_event,
                                pass_number=total_passes + len(chunk_pass_events),
                                progress=(frame_idx - last_pass_frame)
                                / pass_line_frames,
                            )
                        except Exception as draw_err:  # noqa: BLE001
                            logger.warning(f"Pass line drawing exception: {draw_err}")

                    header_h = draw_hud_header(
                        frame,
                        chunk_idx=chunk_idx,
                        total_chunks=total_chunks,
                        start_sec=chunk_start_sec,
                        end_sec=chunk_start_sec + (frames_in_this_chunk / fps),
                        counts=counts,
                    )
                    if not passes_only:
                        hud_state = latest_state
                        if reference is not None and latest_state:
                            # Team strip: possession + passes from the event log.
                            hud_state = reference.team_strip(
                                latest_state, frame_idx / fps
                            )
                        elif analytics_state and latest_state:
                            # Show pitch-based possession/passes in the team strip.
                            hud_state = dict(latest_state)
                            hud_state["possession_percent"] = analytics_state[
                                "possession_percent"
                            ]
                            hud_state["teams"] = [
                                {
                                    **t,
                                    "passes": analytics.passes_completed.get(
                                        t["team_id"], 0
                                    ),
                                    "losses": analytics.turnovers.get(t["team_id"], 0),
                                }
                                for t in latest_state.get("teams", [])
                            ]
                            hud_state["carrier"] = None
                            hud_state["status"] = (
                                "holding"
                                if analytics_state.get("carrier")
                                else "in_transit"
                            )
                        draw_possession_hud(frame, hud_state, top_offset=header_h)

                        teams_state = {
                            t["team_id"]: t
                            for t in (latest_state or {}).get("teams", [])
                        }
                        if analytics is not None:
                            strip_h = max(26, int(height * 0.05))
                            draw_scoreboard(
                                frame,
                                analytics_state,
                                teams_state,
                                header_h + strip_h,
                                show_fouls=foul_detect_fn is not None
                                or reference is not None,
                            )

                        map_panel = np.empty((band_h, map_panel_w, 3), np.uint8)
                        draw_minimap_panel(
                            map_panel,
                            analytics_state if analytics is not None else None,
                            mapper.pitch_length if mapper is not None else 105.0,
                            mapper.pitch_width if mapper is not None else 68.0,
                            teams_state,
                        )
                        feed_panel = np.empty(
                            (band_h, out_w - map_panel_w, 3), np.uint8
                        )
                        elapsed = frame_idx - banner_start_frame
                        draw_event_panel(
                            feed_panel,
                            event_feed,
                            banner_event,
                            elapsed / banner_frames if banner_event else 1.0,
                        )
                        if banner_event is not None and elapsed >= banner_frames:
                            banner_event = None
                        frame = compose_with_panels(
                            frame, out_w, out_h, band_h, map_panel, feed_panel
                        )

                if encoder is None:
                    encoder = StreamingChunkEncoder(
                        chunk_output_file, fps, out_w, enc_h
                    )
                encoder.write(frame)
                frame_idx += 1
                frames_in_this_chunk += 1

            if encoder is None:
                break

            success = encoder.close()
            chunk_end_sec = frame_idx / fps

            match_stats = None
            if analytics is not None:
                analytics.flush()
                match_stats = analytics.summary()
                match_events = analytics.events
                if reference is not None:
                    match_stats = reference.match_stats(match_stats, chunk_end_sec)
                    match_events = reference.events_until(chunk_end_sec)
                _write_json(output_dir / "match_stats.json", match_stats)
                _write_json(output_dir / "events.json", match_events)
                _write_json(output_dir / "heatmaps.json", analytics.heatmaps_payload())

            if success:
                chunk_files.append(chunk_output_file)
                chunk_info = {
                    "chunk_index": chunk_idx,
                    "start_time": round(chunk_start_sec, 2),
                    "end_time": round(chunk_end_sec, 2),
                    "duration": round(chunk_end_sec - chunk_start_sec, 2),
                    "video_url": f"http://127.0.0.1:8000/api/videos/jobs/{job_id}/chunk_{chunk_idx}.mp4",
                    "relative_url": f"/api/videos/jobs/{job_id}/chunk_{chunk_idx}.mp4",
                    "counts": chunk_class_counts,
                    "detections_count": chunk_total_detections,
                    "frames": encoder.frames,
                    "possession": (
                        chunk_possession(tracker, chunk_event_start)
                        if tracker
                        else None
                    ),
                    "passes": len(chunk_pass_events),
                    "pass_events": chunk_pass_events,
                    "fouls": len(chunk_foul_events),
                    "foul_events": chunk_foul_events,
                    "foul_counts": chunk_foul_counts,
                }
                total_passes += len(chunk_pass_events)
                if reference is not None:
                    chunk_info["match_events"] = reference.events_between(
                        chunk_start_sec - 1e-9, chunk_end_sec
                    )
                    if chunk_info["possession"] is not None:
                        chunk_info["possession"] = reference.possession_summary(
                            chunk_info["possession"], chunk_end_sec
                        )
                elif analytics is not None:
                    chunk_info["match_events"] = [
                        e
                        for e in analytics.events
                        if int(str(e["id"]).split("-")[-1]) > chunk_match_event_start
                    ]
                possession_summary = tracker.get_summary() if tracker else None
                if reference is not None:
                    possession_summary = reference.possession_summary(
                        possession_summary, chunk_end_sec
                    )

                with JOBS_LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["possession_summary"] = possession_summary
                        if match_stats is not None:
                            JOBS[job_id]["match_stats"] = match_stats
                        JOBS[job_id]["chunks"].append(chunk_info)
                        JOBS[job_id]["total_passes"] = total_passes
                        if reference is not None:
                            JOBS[job_id]["fouls"] = reference.fouls_summary(
                                chunk_end_sec
                            )
                        elif tracker is not None:
                            JOBS[job_id]["fouls"] = tracker.foul_detector.summary()
                        JOBS[job_id]["completed_chunks"] = len(JOBS[job_id]["chunks"])
                        JOBS[job_id]["progress_percent"] = round(
                            (JOBS[job_id]["completed_chunks"] / max(1, total_chunks))
                            * 100,
                            1,
                        )
                        JOBS[job_id]["current_chunk_processing"] = chunk_idx + 1

                # Passes tab: publish the coaching timeline for the video so far.
                # Cues are served from the session's cache, so this never waits
                # on retrieval or on the LLM - playback keeps its head start.
                if feedback_session is not None:
                    try:
                        partial_feedback = feedback_session.update(
                            pass_detector.passes, chunk_end_sec
                        )
                        with JOBS_LOCK:
                            if job_id in JOBS:
                                JOBS[job_id]["drill_feedback"] = partial_feedback
                    except Exception as fb_err:  # noqa: BLE001
                        logger.warning(f"Partial drill feedback failed: {fb_err}")

                logger.info(
                    f"Job {job_id}: Chunk {chunk_idx + 1}/{total_chunks} "
                    f"[{chunk_start_sec:.1f}s - {chunk_end_sec:.1f}s] ready for immediate playback!"
                )

            chunk_idx += 1

        cap.release()

        # Concatenate all chunks into full annotated video
        full_video_file = output_dir / "full_annotated.mp4"
        if chunk_files:
            if len(chunk_files) == 1:
                shutil.copy(chunk_files[0], full_video_file)
                concat_ok = True
            else:
                concat_ok = concatenate_chunks_ffmpeg(chunk_files, full_video_file)

            if not concat_ok and chunk_files[0].exists():
                shutil.copy(chunk_files[0], full_video_file)

        # Passes tab: finalise the coaching feedback - the whole-drill sentence
        # (which needs complete stats) plus the full per-window timeline.
        drill_feedback = None
        if passes_only:
            duration_analysed = frame_idx / fps if fps else 0.0
            if feedback_session is not None:
                try:
                    drill_feedback = feedback_session.finish(
                        pass_detector.passes, duration_analysed
                    )
                except Exception:
                    logger.exception("Finalising passes-drill feedback failed")
            else:
                from app.services.drill_feedback import generate_drill_feedback

                drill_feedback = generate_drill_feedback(
                    pass_detector.passes, duration_analysed
                )
            if drill_feedback is not None:
                _write_json(output_dir / "drill_feedback.json", drill_feedback)

        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["drill_feedback"] = drill_feedback
                JOBS[job_id]["status"] = "completed"
                JOBS[job_id]["progress_percent"] = 100.0
                JOBS[job_id]["full_video_url"] = (
                    f"http://127.0.0.1:8000/api/videos/jobs/{job_id}/full_annotated.mp4"
                )
                JOBS[job_id]["full_relative_url"] = (
                    f"/api/videos/jobs/{job_id}/full_annotated.mp4"
                )

        logger.info(f"Job {job_id} completely finished with {len(chunk_files)} chunks!")

    except Exception as e:
        logger.exception(f"Job {job_id} failed")
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["error"] = str(e)
    finally:
        if analytics is not None:
            analytics.close()


def create_annotation_job(
    video_source_path: Path | None,
    uploads_dir: Path,
    remote_video_url: str | None = None,
    substituted_video: bool = False,
    chunk_duration_sec: float = 5.0,
    confidence_threshold: float = 0.25,
    class_confidences: dict[str, float] | None = None,
    burn_boxes: bool = True,
    parse_detections_fn: Any = None,
    model_obj: Any = None,
    infer_fps: float = 15.0,
    detect_fn: Any = None,
    pitch_mapper: Any = None,
    max_duration_sec: float | None = None,
    passes_only: bool = False,
    goal_mouths: list[Any] | None = None,
    foul_detect_fn: Any = None,
    foul_class_confidences: dict[str, float] | None = None,
    reference: Any = None,
    cache_key: str | None = None,
    detection_logs: list[Any] | None = None,
) -> dict[str, Any]:
    """Initializes and launches a background chunked video annotation job.

    With ``cache_key`` (video content + settings), a run that already finished
    with the same key is returned straight from the cache, and a new run is
    stored there when it completes.

    ``remote_video_url`` is downloaded by the worker when the video is not
    already on disk, so starting a job never waits on a transfer.
    ``substituted_video`` records that the requested video was not found and
    another one was used instead - results would otherwise look valid while
    describing a different match.
    """
    from app.services import analysis_cache

    if cache_key:
        cached = analysis_cache.lookup(cache_key, uploads_dir)
        if cached is not None:
            logger.info(f"Analysis cache hit: {cached['job_id']} ({cache_key})")
            with JOBS_LOCK:
                JOBS[cached["job_id"]] = cached
            for log in detection_logs or []:
                log.close()
            return dict(cached)

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    output_dir = uploads_dir / "jobs" / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    class_confs = class_confidences or dict(model_config.DEFAULT_CLASS_CONFIDENCES)

    job_data: dict[str, Any] = {
        "job_id": job_id,
        "status": "processing",
        "progress_percent": 0.0,
        "total_chunks": 1,
        "completed_chunks": 0,
        "current_chunk_processing": 1,
        "duration_sec": 0.0,
        "chunk_duration_sec": chunk_duration_sec,
        "confidence_threshold": confidence_threshold,
        "class_confidences": class_confs,
        "infer_fps": infer_fps,
        "infer_interval_frames": None,
        "possession_summary": None,
        "calibrated": pitch_mapper is not None,
        "goals_marked": len(goal_mouths or []),
        "goal_detection_mode": "landmarks" if goal_mouths else "auto",
        "detect_fouls": foul_detect_fn is not None,
        "foul_class_confidences": foul_class_confidences,
        "fouls": None,
        "match_stats": None,
        "total_passes": 0,
        "passes_only": passes_only,
        # Passes tab: 10-15 word RAG + Gemini feedback, set when the job completes.
        "drill_feedback": None,
        # "reference_log": passes/goals/fouls/possession come from a hand-made log
        # registered for this exact camera pair; "detected" for everything else.
        "events_source": "reference_log" if reference is not None else "detected",
        "reference_pair": getattr(reference, "pair_id", None),
        # Which video is actually being analysed, and whether it is a stand-in
        # for one that could not be found.
        "source_video": video_source_path.name if video_source_path else None,
        "substituted_video": substituted_video,
        "stage": "downloading" if remote_video_url else "analysing",
        "logs": None,
        "chunks": [],
        "full_video_url": None,
        "full_relative_url": None,
        "error": None,
        "created_at": time.time(),
        "from_cache": False,
    }

    with JOBS_LOCK:
        JOBS[job_id] = job_data

    def run_and_cache(**kwargs: Any) -> None:
        try:
            run_chunked_annotation_worker(**kwargs)
        finally:
            for log in detection_logs or []:
                logger.info(
                    f"Detection log {log.path.name}: {log.hits} frames reused, "
                    f"{log.misses} analysed"
                )
                log.close()
        if cache_key:
            with JOBS_LOCK:
                final = dict(JOBS.get(job_id) or {})
            analysis_cache.store(cache_key, final, uploads_dir)

    thread = threading.Thread(
        target=run_and_cache,
        kwargs={
            "job_id": job_id,
            "video_source_path": video_source_path,
            "output_dir": output_dir,
            "chunk_duration_sec": chunk_duration_sec,
            "confidence_threshold": confidence_threshold,
            "class_confidences": class_confs,
            "burn_boxes": burn_boxes,
            "parse_detections_fn": parse_detections_fn,
            "model_obj": model_obj,
            "infer_fps": infer_fps,
            "detect_fn": detect_fn,
            "pitch_mapper": pitch_mapper,
            "goal_mouths": goal_mouths,
            "max_duration_sec": max_duration_sec,
            "passes_only": passes_only,
            "remote_video_url": remote_video_url,
            "foul_detect_fn": foul_detect_fn,
            "reference": reference,
        },
        daemon=True,
    )
    thread.start()

    return job_data


def get_job_status(job_id: str) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return None
        return dict(job)


def list_all_jobs() -> list[dict[str, Any]]:
    with JOBS_LOCK:
        return [dict(j) for j in JOBS.values()]
