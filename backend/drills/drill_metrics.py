"""Extra drill metrics from the per-frame track (players + ball), no training.

* ``ball_travel_times``: how long the ball really took from the passer's feet
  to the receiver's feet, from the ball detections (not the possession switch).
* ``position_stats``: where each player stood (average + spread) and a
  stability score: a player who holds their spot scores near 100.
* ``render_heatmaps``: ball heatmap and player-position heatmap over a frame.
* ``rate_players``: 0-10 rating per player with the parts that make it up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ball is "at" a player when its centre is inside the player's box widened by
# this fraction of the box width and the lower half (the feet).
NEAR_PAD = 0.6
STABLE_SPREAD = 0.8  # drift of 0.8 x the player's own height scores 0 stability


@dataclass
class FrameSample:
    t: float
    ball: tuple[float, float] | None
    players: list[tuple[str, tuple[float, float, float, float]]] = field(
        default_factory=list
    )


def _near(ball: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = box
    pad = (x2 - x1) * NEAR_PAD
    return (
        x1 - pad <= ball[0] <= x2 + pad and (y1 + y2) / 2 - pad <= ball[1] <= y2 + pad
    )


def _ball_at(s: FrameSample, zone: str) -> bool:
    return s.ball is not None and any(
        z == zone and _near(s.ball, b) for z, b in s.players
    )


def ball_travel_times(
    track: list[FrameSample], passes: list[dict[str, Any]], max_travel_sec: float = 4.0
) -> list[float | None]:
    """Per pass: last time the ball was at the passer -> first time at the receiver.

    Looks only between the previous pass and this one (plus a short margin),
    so a ball seen near the receiver much earlier is ignored. ``None`` when the
    ball was not seen at both ends.
    """
    out: list[float | None] = []
    prev_t = 0.0
    for p in passes:
        window = [s for s in track if prev_t - 0.5 <= s.t <= p["timestamp"] + 0.2]
        left = None
        for s in window:
            if _ball_at(s, p["src"]):
                left = s.t
        arrived = None
        if left is not None:
            for s in window:
                if s.t > left and _ball_at(s, p["dst"]):
                    arrived = s.t
                    break
        travel = arrived - left if left is not None and arrived is not None else None
        out.append(
            round(travel, 3)
            if travel is not None and travel <= max_travel_sec
            else None
        )
        prev_t = p["timestamp"]
    return out


def position_stats(
    track: list[FrameSample], frame_w: int, frame_h: int
) -> dict[str, Any]:
    """Average foot position and how much each player drifts (0-100 stability)."""
    feet: dict[str, list[tuple[float, float]]] = {}
    heights: dict[str, list[float]] = {}
    for s in track:
        for zone, (x1, y1, x2, y2) in s.players:
            feet.setdefault(zone, []).append(((x1 + x2) / 2, y2))
            heights.setdefault(zone, []).append(y2 - y1)
    out = {}
    for zone, pts in feet.items():
        a = np.array(pts)
        centre = np.median(a, axis=0)
        # 80th percentile distance from the median spot: robust to the odd frame
        # where another player is briefly put in this zone.
        dist = np.hypot(a[:, 0] - centre[0], a[:, 1] - centre[1])
        drift = float(np.percentile(dist, 80))
        spread = drift / frame_w
        body = float(np.median(heights[zone])) or frame_h
        out[zone] = {
            "avg_x_pct": round(100 * float(centre[0]) / frame_w, 1),
            "avg_y_pct": round(100 * float(centre[1]) / frame_h, 1),
            "spread_pct": round(100 * spread, 2),
            "drift_body_heights": round(drift / body, 2),
            "stability": round(100 * max(0.0, 1 - drift / body / STABLE_SPREAD)),
            "samples": len(pts),
        }
    return out


def _heat(
    points: list[tuple[float, float]], w: int, h: int, sigma: float
) -> np.ndarray:
    acc = np.zeros((h, w), np.float32)
    for x, y in points:
        xi, yi = int(x), int(y)
        if 0 <= xi < w and 0 <= yi < h:
            acc[yi, xi] += 1
    if not points:
        return acc
    acc = cv2.GaussianBlur(acc, (0, 0), sigma)
    return acc / (acc.max() or 1)


def _overlay(bg: np.ndarray, heat: np.ndarray, title: str) -> np.ndarray:
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.clip(heat * 1.4, 0, 0.75)[..., None]
    img = (bg * (1 - alpha) + color * alpha).astype(np.uint8)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(
        img,
        title,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return img


def render_heatmaps(
    track: list[FrameSample],
    background: np.ndarray,
    out_dir: Path,
    stats: dict[str, Any],
) -> dict[str, str]:
    """Writes drill_heatmap_ball.png and drill_heatmap_players.png."""
    h, w = background.shape[:2]
    sigma = max(4.0, w / 70)
    bg = (background * 0.6).astype(np.uint8)
    ball = _heat([s.ball for s in track if s.ball], w, h, sigma)
    cv2.imwrite(
        str(out_dir / "drill_heatmap_ball.png"), _overlay(bg, ball, "Ball heatmap")
    )

    feet = [((x1 + x2) / 2, y2) for s in track for _z, (x1, _y1, x2, y2) in s.players]
    img = _overlay(bg, _heat(feet, w, h, sigma), "Player positions (stability)")
    for zone, st in stats.items():
        cx, cy = int(st["avg_x_pct"] * w / 100), int(st["avg_y_pct"] * h / 100)
        r = max(6, int(st["spread_pct"] * w / 100))
        cv2.circle(img, (cx, cy), r, (255, 255, 255), 2, cv2.LINE_AA)
        label = f"{zone} {st['stability']}/100"
        cv2.putText(
            img,
            label,
            (cx - 40, cy - r - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_dir / "drill_heatmap_players.png"), img)
    return {"ball": "drill_heatmap_ball.png", "players": "drill_heatmap_players.png"}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def rate_players(
    players: dict[str, dict[str, Any]], stats: dict[str, Any], num_players: int
) -> dict[str, dict[str, Any]]:
    """0-10 per player from four parts (each 0-10, shown so the score is explainable):

    * release - quick release scores high (<= 0.8 s on the ball is perfect, 3 s+ is 0);
    * pass speed - average ball travel of their passes (<= 0.6 s perfect, 2.6 s+ 0);
    * stability - holds their position (from ``position_stats``);
    * involvement - share of passes vs. a fair share (1 / number of players).
    Missing parts are left out of the average rather than counted as zero.
    """
    out = {}
    for zone, p in players.items():
        parts: dict[str, float] = {}
        if p.get("avg_hold_sec") is not None:
            parts["release"] = 10 * _clamp01(1 - (p["avg_hold_sec"] - 0.8) / 2.2)
        if p.get("avg_ball_travel_sec") is not None:
            parts["pass_speed"] = 10 * _clamp01(
                1 - (p["avg_ball_travel_sec"] - 0.6) / 2.0
            )
        if zone in stats:
            parts["stability"] = stats[zone]["stability"] / 10
        parts["involvement"] = 10 * _clamp01(p["share_pct"] / (100 / num_players))
        weights = {
            "release": 0.3,
            "pass_speed": 0.3,
            "stability": 0.2,
            "involvement": 0.2,
        }
        total_w = sum(weights[k] for k in parts)
        score = sum(parts[k] * weights[k] for k in parts) / total_w if total_w else 0.0
        out[zone] = {
            "rating": round(score, 1),
            "parts": {k: round(v, 1) for k, v in parts.items()},
            "verdict": "excellent"
            if score >= 8
            else "good"
            if score >= 6.5
            else "average"
            if score >= 5
            else "needs work",
        }
    return out
