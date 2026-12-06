"""Session-level pass detection (no team classification).

A pass is counted when ball possession moves from one tracked player to a
*different* tracked player within a short time window and the ball travels a
meaningful distance in between. Nothing here looks at jersey colour or teams.

The detector is fed by the 5-second chunked annotation worker
(``video_annotator.run_chunked_annotation_worker``) using the detections it
already computes. One :class:`PassDetector` is shared by every chunk, so a pass
that starts at the end of chunk *k* and is received at the start of chunk *k+1*
is one possession change, counted exactly once — in the chunk where it is
received.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app import model_config

PLAYER_CLASSES = set(model_config.PLAYER_CLASSES)
CARRIER_CLASS = model_config.CARRIER_CLASS
BALL_CLASS = model_config.BALL_CLASS


def appearance_embedding(
    frame: np.ndarray, box: tuple[float, float, float, float]
) -> np.ndarray | None:
    """Jersey-colour signature of one player: an HSV histogram of the torso.

    ``box`` is pixel (cx, cy, w, h). Only the torso (15-60 % of the height, the
    middle 60 % of the width) is used, so grass, legs and the ball barely
    affect it. Returns an L1-normalised vector, or None for a box too small /
    outside the frame.
    """
    cx, cy, w, h = box
    fh, fw = frame.shape[:2]
    x1, x2 = int(cx - 0.3 * w), int(cx + 0.3 * w)
    y1, y2 = int(cy - 0.5 * h + 0.15 * h), int(cy - 0.5 * h + 0.6 * h)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]).flatten()
    total = float(hist.sum())
    return hist / total if total > 0 else None


def appearance_distance(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Bhattacharyya distance between two signatures: 0 = same, 1 = different."""
    if a is None or b is None:
        return None
    bc = float(np.sum(np.sqrt(a * b)))
    return math.sqrt(max(0.0, 1.0 - bc))


class _PlayerTracker:
    """Centroid tracker (Hungarian assignment) with appearance re-identification.

    Per frame, boxes are matched to live tracks on pixel distance (gated by the
    player's height) and, when a frame is given, on jersey colour too, so two
    players crossing do not swap IDs as easily.

    A track that is not seen for ``max_age_frames`` is not forgotten: it moves to
    a *gallery* of lost players for ``reid_max_age_frames``. A new box is first
    compared with the gallery, and if it looks like a lost player (similar
    jersey, plausible distance from where they were last seen, clearly better
    than any other lost player) it gets that player's old ID back instead of a
    new one. Without frames it behaves like the plain centroid tracker.
    """

    APPEARANCE_WEIGHT = 1.0  # cost of a fully different jersey, in "gates"
    EMA = 0.2  # how fast a track's signature follows the latest look

    def __init__(
        self,
        max_age_frames: int = 10,
        reid_max_age_frames: int | None = None,
        reid_max_distance: float = 0.35,
        reid_margin: float = 0.08,
        reid_speed_heights_per_frame: float = 0.5,
    ):
        self.max_age_frames = max_age_frames
        # Keep lost players ~10 s (at the usual 10 fps sampling) by default.
        self.reid_max_age_frames = reid_max_age_frames or max(100, 10 * max_age_frames)
        self.reid_max_distance = reid_max_distance
        self.reid_margin = reid_margin
        # How far (in player heights per sampled frame) a lost player can have moved.
        self.reid_speed = reid_speed_heights_per_frame
        self.tracks: dict[int, dict[str, Any]] = {}
        self.lost: dict[int, dict[str, Any]] = {}
        self.next_id = 1
        self.frame_index = 0
        self.reidentified = 0  # how many times a lost player got their ID back

    def update(
        self,
        boxes: list[tuple[float, float, float, float]],
        frame: np.ndarray | None = None,
    ) -> list[int]:
        """``boxes`` are pixel (cx, cy, w, h). Returns one track id per box."""
        self.frame_index += 1
        feats = (
            [appearance_embedding(frame, b) for b in boxes]
            if frame is not None
            else [None] * len(boxes)
        )
        ids = list(self.tracks)
        assigned: list[int | None] = [None] * len(boxes)
        if ids and boxes:
            big = 1e9
            cost = np.full((len(ids), len(boxes)), big)
            for ti, tid in enumerate(ids):
                tr = self.tracks[tid]
                age = self.frame_index - tr["last"]
                for di, (cx, cy, w, h) in enumerate(boxes):
                    gate = max(h, tr["h"]) * (0.8 + 0.2 * age)
                    dist = math.hypot(cx - tr["cx"], cy - tr["cy"])
                    if dist <= gate:
                        c = dist / gate
                        app = appearance_distance(tr.get("feat"), feats[di])
                        if app is not None:
                            c += self.APPEARANCE_WEIGHT * app
                        cost[ti, di] = c
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=False):
                if cost[r, c] < big:
                    assigned[c] = ids[r]

        self._reidentify(boxes, feats, assigned)

        out: list[int] = []
        for di, tid in enumerate(assigned):
            cx, cy, _w, h = boxes[di]
            if tid is None:
                tid = self.next_id
                self.next_id += 1
            prev = self.tracks.get(tid) or self.lost.pop(tid, None) or {}
            feat = feats[di]
            old = prev.get("feat")
            if feat is not None and old is not None:
                feat = (1 - self.EMA) * old + self.EMA * feat
            elif feat is None:
                feat = old
            self.tracks[tid] = {
                "cx": cx,
                "cy": cy,
                "h": h,
                "last": self.frame_index,
                "feat": feat,
            }
            out.append(tid)

        # Unseen too long -> gallery of lost players (or forgotten if no signature).
        for tid in [
            t
            for t, tr in self.tracks.items()
            if self.frame_index - tr["last"] > self.max_age_frames
        ]:
            tr = self.tracks.pop(tid)
            if tr.get("feat") is not None:
                self.lost[tid] = tr
        for tid in [
            t
            for t, tr in self.lost.items()
            if self.frame_index - tr["last"] > self.reid_max_age_frames
        ]:
            del self.lost[tid]
        return out

    def _reidentify(
        self,
        boxes: list[tuple[float, float, float, float]],
        feats: list[np.ndarray | None],
        assigned: list[int | None],
    ) -> None:
        """Gives unmatched boxes the ID of a lost player they clearly look like."""
        new = [
            di for di, t in enumerate(assigned) if t is None and feats[di] is not None
        ]
        lost_ids = list(self.lost)
        if not new or not lost_ids:
            return
        big = 1e9
        cost = np.full((len(lost_ids), len(new)), big)
        for li, tid in enumerate(lost_ids):
            tr = self.lost[tid]
            age = self.frame_index - tr["last"]
            for ni, di in enumerate(new):
                cx, cy, _w, h = boxes[di]
                reach = max(h, tr["h"]) * (1.0 + self.reid_speed * age)
                if math.hypot(cx - tr["cx"], cy - tr["cy"]) > reach:
                    continue
                app = appearance_distance(tr["feat"], feats[di])
                if app is not None and app <= self.reid_max_distance:
                    cost[li, ni] = app
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols, strict=False):
            if cost[r, c] >= big:
                continue
            # Ratio test: another lost player must not look almost as similar
            # (teammates share a jersey), else it is too ambiguous to reuse an ID.
            others = [
                cost[i, c] for i in range(len(lost_ids)) if i != r and cost[i, c] < big
            ]
            if others and min(others) - cost[r, c] < self.reid_margin:
                continue
            assigned[new[c]] = lost_ids[r]
            self.reidentified += 1


class PassDetector:
    """Counts passes from per-frame detections (percentage boxes, as returned by
    ``parse_detections``)."""

    def __init__(
        self,
        sample_fps: float = 10.0,
        min_hold_sec: float = 0.2,
        max_pass_gap_sec: float = 3.0,
        min_pass_m: float = 3.0,
        min_pass_height_ratio: float = 1.5,
        ball_reach_ratio: float = 0.9,
        mapper: Any = None,
    ):
        # Confirm a new owner only after it holds the ball this long (debounce).
        self.min_hold_samples = max(1, round(min_hold_sec * sample_fps))
        # Ownership changes separated by more than this are not passes (loose ball).
        self.max_pass_gap_sec = max_pass_gap_sec
        # Minimum ball travel (filters ID swaps), perspective-aware either way:
        # * calibrated (``mapper``): measured in pitch metres, same 3 m rule as
        #   MatchAnalytics, so near and far passes are judged alike;
        # * uncalibrated: in multiples of the two players' box heights (~1.8 m
        #   each), so the pixel threshold shrinks for players far from the camera.
        self.mapper = mapper
        self.min_pass_m = min_pass_m
        self.min_pass_height_ratio = min_pass_height_ratio
        self.owner_last_h = 1.0
        self._candidate_first_h = 1.0
        # Ball counts as "at the feet" within this many player-heights.
        self.ball_reach_ratio = ball_reach_ratio
        self.tracker = _PlayerTracker(max_age_frames=max(3, round(sample_fps)))

        self.owner: int | None = None
        self.owner_last_pos: tuple[float, float] | None = None
        self.owner_last_time: float | None = None
        self._candidate: int | None = None
        self._candidate_count = 0
        self._candidate_first_time = 0.0
        self._candidate_first_pos: tuple[float, float] | None = None
        self.passes: list[dict[str, Any]] = []
        # Latest frame state, used to draw the in-flight pass line.
        self.ball_pos: tuple[float, float] | None = None
        self._holder_is_owner = False
        self._last_time = 0.0

    def _find_holder(
        self, players: list[dict[str, Any]], ball: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if ball is not None:
            bx, by = ball["cx"], ball["cy"]

            def dist(p):
                return math.hypot(p["cx"] - bx, p["feet_y"] - by)

            nearest = min(players, key=dist, default=None)
            if nearest is not None and dist(nearest) <= self.ball_reach_ratio * max(
                nearest["h"], 1.0
            ):
                return nearest
            carriers = [p for p in players if p["cls"] == CARRIER_CLASS]
            if carriers:
                c = min(carriers, key=dist)
                if dist(c) <= 1.5 * self.ball_reach_ratio * max(c["h"], 1.0):
                    return c
            return None
        carriers = [p for p in players if p["cls"] == CARRIER_CLASS]
        if carriers:
            return max(carriers, key=lambda p: p["conf"])
        return None

    def process(
        self,
        detections: list[dict[str, Any]],
        timestamp: float,
        frame_w: int,
        frame_h: int,
        frame: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Feeds one sampled frame. Returns the pass event if one completed.

        With ``frame`` (the raw BGR image), players are also re-identified by
        jersey colour, so a player who is hidden for a while keeps their ID."""
        players: list[dict[str, Any]] = []
        best_ball: dict[str, Any] | None = None
        for d in detections:
            cls = str(d.get("class", "")).lower().strip()
            x = float(d.get("x", 0.0)) * frame_w / 100.0
            y = float(d.get("y", 0.0)) * frame_h / 100.0
            w = float(d.get("w", 0.0)) * frame_w / 100.0
            h = float(d.get("h", 0.0)) * frame_h / 100.0
            conf = float(d.get("confidence", 0.0))
            if cls in PLAYER_CLASSES:
                players.append(
                    {
                        "cls": cls,
                        "cx": x + w / 2,
                        "cy": y + h / 2,
                        "feet_y": y + h,
                        "w": w,
                        "h": h,
                        "conf": conf,
                    }
                )
            elif cls == BALL_CLASS and (best_ball is None or conf > best_ball["conf"]):
                best_ball = {"cx": x + w / 2, "cy": y + h / 2, "conf": conf}

        self._last_time = timestamp
        self.ball_pos = (best_ball["cx"], best_ball["cy"]) if best_ball else None
        self._holder_is_owner = False

        ids = self.tracker.update(
            [(p["cx"], p["cy"], p["w"], p["h"]) for p in players], frame=frame
        )
        for p, tid in zip(players, ids, strict=False):
            p["track_id"] = tid

        holder = self._find_holder(players, best_ball) if players else None
        if holder is None:
            self._candidate, self._candidate_count = None, 0
            return None

        tid = holder["track_id"]
        pos = (holder["cx"], holder["feet_y"])

        if tid == self.owner:
            self._holder_is_owner = True
            self.owner_last_pos, self.owner_last_time = pos, timestamp
            self.owner_last_h = holder["h"]
            self._candidate, self._candidate_count = None, 0
            return None

        if tid != self._candidate:
            self._candidate = tid
            self._candidate_count = 0
            self._candidate_first_time = timestamp
            self._candidate_first_pos = pos
            self._candidate_first_h = holder["h"]
        self._candidate_count += 1
        if self._candidate_count < self.min_hold_samples:
            return None

        # Candidate confirmed as the new owner.
        event = None
        if self.owner is not None and self.owner_last_pos is not None:
            gap = self._candidate_first_time - (self.owner_last_time or 0.0)
            far_enough, distance_m = self._far_enough(
                self.owner_last_pos, self._candidate_first_pos
            )
            if 0.0 <= gap <= self.max_pass_gap_sec and far_enough:
                event = {
                    "from_player": self.owner,
                    "to_player": tid,
                    "start_time": round(self.owner_last_time or 0.0, 2),
                    "end_time": round(self._candidate_first_time, 2),
                    # Pixel positions (feet) of passer and receiver, for 2D lines.
                    "from_pos": [round(v, 1) for v in self.owner_last_pos],
                    "to_pos": [round(v, 1) for v in self._candidate_first_pos],
                }
                if distance_m is not None:
                    event["distance_m"] = round(distance_m, 2)
                self.passes.append(event)

        self.owner = tid
        self._holder_is_owner = True
        self.owner_last_pos, self.owner_last_time = pos, timestamp
        self.owner_last_h = holder["h"]
        self._candidate, self._candidate_count = None, 0
        return event

    def _far_enough(
        self, a: tuple[float, float], b: tuple[float, float]
    ) -> tuple[bool, float | None]:
        """Whether the ball travelled far enough between feet points ``a`` and ``b``."""
        if self.mapper is not None:
            pts = self.mapper.image_to_pitch([a, b])
            dist_m = float(np.linalg.norm(pts[1] - pts[0]))
            return dist_m >= self.min_pass_m, dist_m
        travel = math.hypot(b[0] - a[0], b[1] - a[1])
        ref_h = max((self.owner_last_h + self._candidate_first_h) / 2.0, 1.0)
        return travel >= self.min_pass_height_ratio * ref_h, None

    def in_flight_line(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """(passer_pos, ball_pos) while the ball has left its owner and could still
        become a pass; ``None`` otherwise."""
        if (
            self.owner is None
            or self.owner_last_pos is None
            or self.ball_pos is None
            or self._holder_is_owner
            or self._last_time - (self.owner_last_time or 0.0) > self.max_pass_gap_sec
        ):
            return None
        return self.owner_last_pos, self.ball_pos
