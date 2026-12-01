"""Foul detection from the separate foul YOLO model (``foul_detection.pt``).

The foul model is a yolo26m (60 epochs, imgsz 640) that looks at one frame at a
time, with three classes:

* ``foul`` - the contact itself (usually a box around both players),
* ``fouling_player`` - the player committing the foul,
* ``victim`` - the player being fouled.

A single-frame model flickers, so :class:`FoulDetector` only reports a foul once
the evidence repeats:

1. **Evidence per sample** - the strongest ``foul`` box; if there is none but both a
   ``fouling_player`` and a ``victim`` box were found, their union stands in for it.
2. **Temporal confirmation** - evidence must appear on ``min_foul_samples`` samples
   that are close in time (gap <= ``match_window_sec``) and in place (box IoU >=
   ``match_iou``, or centres within ``match_distance_pct`` of the frame).
3. **Cooldown** - after a confirmed foul, nothing more is counted for
   ``cooldown_sec``, so one long foul is one event.
4. **Attribution** - ``fouling_player`` / ``victim`` boxes are matched to the tracked
   players from :class:`~app.services.team_possession.TeamPossessionTracker` (they
   already carry ``track_id`` and ``team_id``): best IoU >= ``player_iou``, else the
   nearest centre within ``player_distance_pct``. Votes over the confirming samples
   pick the players; a missing team is inferred from the other player's team.

The model is weak (it fires on empty grass, lone runners and celebration close-ups),
so evidence also has to pass precision filters before it opens or extends a candidate:

* **Size** - ``foul`` boxes (and fouler/victim unions) wider or taller than 70% of the
  frame, or covering more than 45% of it, are close-ups / replays and ignored (the
  same guard goal detection uses).
* **Two players** - the padded evidence box must overlap at least two tracked
  players, unless the fouler and victim boxes matched two different players.
* **Corroboration** - a foul backed by a ``fouling_player`` / ``victim`` box needs
  ``min_corroborated_samples`` samples; a bare ``foul`` box needs
  ``min_foul_samples``, or ``min_corroborated_samples`` at confidence >=
  ``bare_fast_confidence``.
* **Ball** - when the ball was seen recently and is far from the foul box (more than
  ``ball_far_frac`` of the frame diagonal), confidence must reach
  ``far_from_ball_min_confidence``.
* **Teams** - a fouler and victim known to be on the same team (teammates colliding
  or celebrating) is never a foul. An unknown team is not a reason to reject.

``summary()["rejections"]`` counts what each filter removed.

Detections use the same percent coordinates as everything else
(``{class, confidence, x, y, w, h}``, top-left origin).

**Ball-centred crop.** Fouls happen around the ball and the foul model was
trained at 640 px, so it runs on a square crop around the ball (:func:`ball_foul_crop_box`)
rather than on the whole frame: players are seen at a higher resolution and
off-the-ball areas never produce boxes. The anchor is the ball, else the
``player with ball``, else the last ball/carrier seen within 1.5 s
(:class:`FoulAnchorMemory`); with none, the foul model is skipped for that frame.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from app.model_config import (
    BALL_CLASS,
    CARRIER_CLASS,
    FOUL_CLASS,
    FOULING_PLAYER_CLASS,
    PLAYER_CLASSES,
    VICTIM_CLASS,
)

TEAM_IDS = (1, 2)

Box = tuple[float, float, float, float]  # x, y, w, h (percent, top-left origin)


def _cls(det: dict[str, Any]) -> str:
    return str(det.get("class", "")).lower().strip()


def _box(det: dict[str, Any]) -> Box:
    return (
        float(det.get("x", 0.0)),
        float(det.get("y", 0.0)),
        float(det.get("w", 0.0)),
        float(det.get("h", 0.0)),
    )


def _center(box: Box) -> tuple[float, float]:
    return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0


def box_iou(a: Box, b: Box) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _intersection(a: Box, b: Box) -> float:
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return iw * ih if iw > 0 and ih > 0 else 0.0


def _center_distance(a: Box, b: Box) -> float:
    (ax, ay), (bx, by) = _center(a), _center(b)
    return math.hypot(ax - bx, ay - by)


def _union(a: Box, b: Box) -> Box:
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return x1, y1, x2 - x1, y2 - y1


def _team_of(player: dict[str, Any]) -> int | None:
    """Clustered team, else the nearest kit (goalkeepers are colour outliers)."""
    team = player.get("team_id")
    if team in TEAM_IDS:
        return int(team)
    nearest = player.get("nearest_team_id")
    return int(nearest) if nearest in TEAM_IDS else None


class FoulDetector:
    """Stateful foul confirmation, debouncing and player/team attribution."""

    def __init__(
        self,
        enabled: bool = False,
        min_foul_samples: int = 3,
        min_corroborated_samples: int = 2,
        bare_fast_confidence: float = 0.55,
        match_iou: float = 0.15,
        match_distance_pct: float = 10.0,
        match_window_sec: float = 0.5,
        cooldown_sec: float = 5.0,
        player_iou: float = 0.20,
        player_distance_pct: float = 6.0,
        max_box_width_pct: float = 70.0,
        max_box_height_pct: float = 70.0,
        max_box_area_pct: float = 4500.0,
        player_pad_frac: float = 0.15,
        min_overlapping_players: int = 2,
        ball_far_frac: float = 0.25,
        far_from_ball_min_confidence: float = 0.55,
        ball_recent_sec: float = 1.0,
        nominal_sample_sec: float = 0.2,
        max_events: int = 200,
    ):
        self.enabled = enabled
        self.min_foul_samples = max(1, int(min_foul_samples))
        self.min_corroborated_samples = max(1, int(min_corroborated_samples))
        self.bare_fast_confidence = bare_fast_confidence
        self.match_iou = match_iou
        self.match_distance_pct = match_distance_pct
        self.match_window_sec = match_window_sec
        self.cooldown_sec = cooldown_sec
        self.player_iou = player_iou
        self.player_distance_pct = player_distance_pct
        self.max_box_width_pct = max_box_width_pct
        self.max_box_height_pct = max_box_height_pct
        self.max_box_area_pct = max_box_area_pct
        self.player_pad_frac = player_pad_frac
        self.min_overlapping_players = max(0, int(min_overlapping_players))
        self.ball_far_frac = ball_far_frac
        self.far_from_ball_min_confidence = far_from_ball_min_confidence
        self.ball_recent_sec = ball_recent_sec
        # Clock used when frames arrive without a timestamp (live mode).
        self.nominal_sample_sec = nominal_sample_sec
        self.max_events = max_events
        self.reset()

    def reset(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.fouls = dict.fromkeys(TEAM_IDS, 0)
        self.unattributed = 0
        self.flicker_rejections = 0
        self.rejections = {
            "oversized_boxes": 0,
            "too_few_players": 0,
            "same_team": 0,
            "far_from_ball": 0,
        }
        # Foul-model boxes of the last sample that passed the size and player
        # filters: what the overlays draw, so noise boxes are left out.
        self.last_overlay: list[dict[str, Any]] = []
        self._candidate: dict[str, Any] | None = None
        self._last_confirmed_t = -math.inf
        self._ball: tuple[tuple[float, float], float] | None = None
        self._player_reject = False
        self._counter = 0
        self._samples = 0

    # -- matching ---------------------------------------------------------

    @staticmethod
    def _tracked(players: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            p
            for p in players
            if _cls(p) in PLAYER_CLASSES and p.get("track_id") is not None
        ]

    def match_player(
        self, box: Box, players: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Tracked player for a ``fouling_player``/``victim`` box (IoU, else nearest)."""
        tracked = self._tracked(players)
        if not tracked:
            return None
        best = max(tracked, key=lambda p: box_iou(box, _box(p)))
        if box_iou(box, _box(best)) >= self.player_iou:
            return best
        nearest = min(tracked, key=lambda p: _center_distance(box, _box(p)))
        if _center_distance(box, _box(nearest)) <= self.player_distance_pct:
            return nearest
        return None

    def is_oversized(self, box: Box) -> bool:
        """Close-up / replay box (the same guard goal detection uses)."""
        _, _, w, h = box
        return (
            w > self.max_box_width_pct
            or h > self.max_box_height_pct
            or w * h > self.max_box_area_pct
        )

    def _padded(self, box: Box) -> Box:
        x, y, w, h = box
        px, py = w * self.player_pad_frac, h * self.player_pad_frac
        return x - px, y - py, w + 2 * px, h + 2 * py

    def overlapping_players(self, box: Box, players: list[dict[str, Any]]) -> int:
        """Distinct tracked players touching the (padded) box."""
        padded = self._padded(box)
        return len(
            {
                int(p["track_id"])
                for p in self._tracked(players)
                if _intersection(padded, _box(p)) > 0.0
            }
        )

    @staticmethod
    def _strongest(
        dets: list[dict[str, Any]], cls_name: str, near: Box | None = None
    ) -> dict[str, Any] | None:
        """Highest-confidence box of a class (only ones touching ``near``, if given)."""
        cands = [d for d in dets if _cls(d) == cls_name]
        if near is not None:
            cands = [d for d in cands if _intersection(_box(d), near) > 0.0]
        return max(cands, key=lambda d: float(d.get("confidence", 0.0)), default=None)

    def _build(
        self,
        foul_dets: list[dict[str, Any]],
        foul: dict[str, Any] | None,
        players: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Evidence around one ``foul`` box (or the fouler/victim union), or None.

        Sets ``_player_reject`` when the box was rejected for touching too few
        players (rather than for being oversized or missing).
        """
        self._player_reject = False
        near = self._padded(_box(foul)) if foul is not None else None
        fouler = self._strongest(foul_dets, FOULING_PLAYER_CLASS, near)
        victim = self._strongest(foul_dets, VICTIM_CLASS, near)
        if foul is not None:
            box, conf = _box(foul), float(foul.get("confidence", 0.0))
        elif fouler is not None and victim is not None:
            box = _union(_box(fouler), _box(victim))
            conf = min(
                float(fouler.get("confidence", 0.0)),
                float(victim.get("confidence", 0.0)),
            )
            if self.is_oversized(box):
                self.rejections["oversized_boxes"] += 1
                return None
        else:
            return None

        fouler_p = self.match_player(_box(fouler), players) if fouler else None
        victim_p = self.match_player(_box(victim), players) if victim else None
        if fouler_p is not None and victim_p is fouler_p:
            victim_p = None  # one player cannot foul themselves
        two_matched = fouler_p is not None and victim_p is not None
        if (
            not two_matched
            and self.overlapping_players(box, players) < self.min_overlapping_players
        ):
            self._player_reject = True
            return None
        return {
            "box": box,
            "confidence": conf,
            "fouler": fouler_p,
            "victim": victim_p,
            "corroborated": fouler is not None or victim is not None,
            "overlay": [d for d in (foul, fouler, victim) if d is not None],
        }

    def _evidence(
        self, foul_dets: list[dict[str, Any]], players: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """This sample's evidence after the size and player filters."""
        fouls = [d for d in foul_dets if _cls(d) == FOUL_CLASS]
        sized = [d for d in fouls if not self.is_oversized(_box(d))]
        self.rejections["oversized_boxes"] += len(fouls) - len(sized)
        sized.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        for foul in sized:
            evidence = self._build(foul_dets, foul, players)
            if evidence is not None:
                return evidence
        evidence = self._build(foul_dets, None, players)
        if evidence is None and (sized or self._player_reject):
            self.rejections["too_few_players"] += 1
        return evidence

    def _same_foul(self, cand: dict[str, Any], box: Box, t: float) -> bool:
        if t - cand["last_t"] > self.match_window_sec:
            return False
        return (
            box_iou(box, cand["box"]) >= self.match_iou
            or _center_distance(box, cand["box"]) <= self.match_distance_pct
        )

    def _far_from_ball(self, box: Box, t: float) -> bool:
        """True only when a recent ball position is known and far from the box."""
        if self._ball is None or t - self._ball[1] > self.ball_recent_sec:
            return False
        (bx, by), (cx, cy) = self._ball[0], _center(box)
        return math.hypot(cx - bx, cy - by) / math.hypot(100.0, 100.0) > (
            self.ball_far_frac
        )

    # -- update -----------------------------------------------------------

    def update(
        self,
        foul_detections: list[dict[str, Any]] | None,
        players: list[dict[str, Any]],
        timestamp: float | None = None,
        frame_index: int | None = None,
        ball_pos: tuple[float, float] | None = None,
    ) -> dict[str, Any] | None:
        """One analysed sample. Returns the foul confirmed on it, if any.

        ``foul_detections`` are this sample's foul-model boxes (``None`` = the foul
        model did not run). ``players`` are the tracked player detections and
        ``ball_pos`` the ball centre in percent (``None`` = no ball this sample).
        """
        self.last_overlay = []
        if foul_detections is None:
            return None
        self.enabled = True
        self._samples += 1
        t = (
            float(timestamp)
            if timestamp is not None
            else self._samples * self.nominal_sample_sec
        )
        if ball_pos is not None:
            self._ball = ((float(ball_pos[0]), float(ball_pos[1])), t)

        cand = self._candidate
        if cand is not None and t - cand["last_t"] > self.match_window_sec:
            self._drop_candidate()
            cand = None

        evidence = self._evidence(foul_detections, players)
        if evidence is None:
            return None
        self.last_overlay = evidence["overlay"]

        if t - self._last_confirmed_t < self.cooldown_sec:
            return None

        if cand is None or not self._same_foul(cand, evidence["box"], t):
            if cand is not None:
                self._drop_candidate()
            cand = self._candidate = {
                "first_t": t,
                "last_t": t,
                "frame_index": frame_index,
                "box": evidence["box"],
                "best_box": evidence["box"],
                "confidence": evidence["confidence"],
                "samples": 0,
                "corroborated": False,
                "near_ball": False,
                "blocked": None,
                "fouler_votes": Counter(),
                "victim_votes": Counter(),
                "teams": {},
            }

        cand["samples"] += 1
        cand["last_t"] = t
        cand["box"] = evidence["box"]
        cand["corroborated"] |= evidence["corroborated"]
        cand["near_ball"] |= not self._far_from_ball(evidence["box"], t)
        if evidence["confidence"] > cand["confidence"]:
            cand["confidence"] = evidence["confidence"]
            cand["best_box"] = evidence["box"]
        self._vote(cand, evidence)

        if not self._ready(cand):
            return None
        return self._confirm(cand, t)

    def required_samples(self, cand: dict[str, Any]) -> int:
        """Corroborated (or confident) fouls confirm sooner than bare boxes."""
        if cand["corroborated"] or cand["confidence"] >= self.bare_fast_confidence:
            return self.min_corroborated_samples
        return self.min_foul_samples

    def _ready(self, cand: dict[str, Any]) -> bool:
        if cand["samples"] < self.required_samples(cand):
            return False
        if (
            not cand["near_ball"]
            and cand["confidence"] < self.far_from_ball_min_confidence
        ):
            cand["blocked"] = "far_from_ball"
            return False
        cand["blocked"] = None
        return True

    @staticmethod
    def _vote(cand: dict[str, Any], evidence: dict[str, Any]) -> None:
        for role, p in (
            ("fouler_votes", evidence["fouler"]),
            ("victim_votes", evidence["victim"]),
        ):
            if p is None:
                continue
            tid = int(p["track_id"])
            cand[role][tid] += 1
            team = _team_of(p)
            if team is not None:
                cand["teams"][tid] = team

    def _drop_candidate(self) -> None:
        cand = self._candidate
        if cand is not None:
            if cand["blocked"] == "far_from_ball":
                self.rejections["far_from_ball"] += 1
            else:
                self.flicker_rejections += 1
        self._candidate = None

    def _confirm(self, cand: dict[str, Any], t: float) -> dict[str, Any] | None:
        fouler = cand["fouler_votes"].most_common(1)
        fouling_player = fouler[0][0] if fouler else None
        team = cand["teams"].get(fouling_player)
        victims = [
            tid
            for tid, _ in cand["victim_votes"].most_common()
            if tid != fouling_player
        ]
        # Prefer a victim who is not a known teammate of the fouler.
        if team in TEAM_IDS:
            victims.sort(key=lambda tid: cand["teams"].get(tid) == team)
        victim_player = victims[0] if victims else None
        victim_team = cand["teams"].get(victim_player)
        if team in TEAM_IDS and team == victim_team:
            # Teammates colliding or celebrating: never a foul.
            self.rejections["same_team"] += 1
            self._candidate = None
            return None
        # One known team is enough: fouler and victim play for opposite teams.
        if team is None and victim_team in TEAM_IDS:
            team = 3 - victim_team
        if victim_team is None and team in TEAM_IDS:
            victim_team = 3 - team

        self._counter += 1
        if team in TEAM_IDS:
            self.fouls[team] += 1
        else:
            self.unattributed += 1
        event = {
            "id": f"foul-{self._counter}",
            "type": "foul",
            "timestamp": round(cand["first_t"], 3),
            "confirmed_at": round(t, 3),
            "frame_index": cand["frame_index"],
            "team": team,
            "fouling_player": fouling_player,
            "victim_player": victim_player,
            "victim_team": victim_team,
            "confidence": round(cand["confidence"], 3),
            "box": [round(v, 2) for v in cand["best_box"]],
            "samples": cand["samples"],
            "corroborated": cand["corroborated"],
            "description": self.describe(
                team, fouling_player, victim_player, victim_team
            ),
        }
        self.events.append(event)
        del self.events[: -self.max_events]
        self._last_confirmed_t = t
        self._candidate = None
        return event

    @staticmethod
    def describe(
        team: int | None,
        fouling_player: int | None,
        victim_player: int | None,
        victim_team: int | None,
    ) -> str:
        if team is None and fouling_player is None:
            return "Foul"
        by = f"#{fouling_player}" if fouling_player is not None else "unknown player"
        text = f"Foul by {by}" + (f" (Team {team})" if team is not None else "")
        if victim_player is not None:
            text += f" on #{victim_player}" + (
                f" (Team {victim_team})" if victim_team is not None else ""
            )
        return text

    # -- reporting --------------------------------------------------------

    def counts(self) -> dict[str, int]:
        return {f"team_{t}": self.fouls[t] for t in TEAM_IDS}

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fouls": self.counts(),
            "total_fouls": sum(self.fouls.values()) + self.unattributed,
            "unattributed_fouls": self.unattributed,
            "flicker_rejections": self.flicker_rejections,
            "rejections": {"flicker": self.flicker_rejections, **self.rejections},
            "events": list(self.events),
        }


# ---------------------------------------------------------------------------
# Ball-centred crop for foul inference
# ---------------------------------------------------------------------------

ANCHOR_MAX_AGE_SEC = 1.5
"""How long the last ball / carrier position stands in for a hidden ball."""
CROP_PLAYER_HEIGHTS = 2.8
"""Crop side in median player heights (two tangled players plus context)."""
CROP_UPWARD_SHIFT = 0.15
"""Ball anchors sit at the players' feet: move the crop up by this share of it."""
MAX_CROP_BOX_AREA_PCT = 9000.0
"""Foul boxes covering more than 90% of the crop are hallucinations."""


def _best(detections: list[dict[str, Any]], cls_name: str) -> dict[str, Any] | None:
    cands = [d for d in detections if _cls(d) == cls_name]
    return max(cands, key=lambda d: float(d.get("confidence", 0.0)), default=None)


def foul_anchor(
    detections: list[dict[str, Any]] | None,
    anchor_pct: tuple[float, float] | None = None,
) -> tuple[float, float, str] | None:
    """Crop anchor in percent ``(x, y, kind)``, or ``None`` (skip foul inference).

    Priority: the strongest ``football`` box centre (``kind="ball"``), else the
    ``player with ball`` box centre (``"carrier"``), else ``anchor_pct``, the last
    ball/carrier position the caller saw within 1.5 s (``"recent"``).
    """
    detections = detections or []
    ball = _best(detections, BALL_CLASS)
    if ball is not None:
        cx, cy = _center(_box(ball))
        return cx, cy, "ball"
    carrier = _best(detections, CARRIER_CLASS)
    if carrier is not None:
        cx, cy = _center(_box(carrier))
        return cx, cy, "carrier"
    if anchor_pct is not None:
        return float(anchor_pct[0]), float(anchor_pct[1]), "recent"
    return None


def crop_side_px(
    frame_w: int, frame_h: int, detections: list[dict[str, Any]] | None
) -> int:
    """Square crop side: 2.8 median player heights, clamped for any resolution."""
    heights = sorted(
        float(d.get("h", 0.0)) / 100.0 * frame_h
        for d in detections or []
        if _cls(d) in PLAYER_CLASSES and float(d.get("h", 0.0)) > 0
    )
    if heights:
        n = len(heights)
        median = (
            heights[n // 2] if n % 2 else (heights[n // 2 - 1] + heights[n // 2]) / 2
        )
        side = CROP_PLAYER_HEIGHTS * median
    else:
        side = 0.50 * frame_h
    hi = min(frame_w, frame_h, 0.75 * frame_h)
    lo = min(max(256.0, 0.35 * frame_h), hi)
    return round(max(lo, min(side, hi)))


def ball_foul_crop_box(
    frame_w: int,
    frame_h: int,
    detections: list[dict[str, Any]] | None,
    anchor_pct: tuple[float, float] | None = None,
) -> tuple[int, int, int, int] | None:
    """Square ``(x1, y1, x2, y2)`` pixel crop around the ball, or ``None``.

    The window keeps its size near the frame edges: it slides back inside the
    frame instead of shrinking.
    """
    anchor = foul_anchor(detections, anchor_pct)
    if anchor is None or frame_w <= 0 or frame_h <= 0:
        return None
    ax, ay, kind = anchor
    side = min(crop_side_px(frame_w, frame_h, detections), frame_w, frame_h)
    cx = ax / 100.0 * frame_w
    cy = ay / 100.0 * frame_h
    if kind != "carrier":  # ball (or last ball) at the feet: bodies are above
        cy -= CROP_UPWARD_SHIFT * side
    x1 = round(min(max(cx - side / 2.0, 0.0), frame_w - side))
    y1 = round(min(max(cy - side / 2.0, 0.0), frame_h - side))
    return x1, y1, x1 + side, y1 + side


def crop_to_frame_pct(
    det: dict[str, Any],
    crop: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> dict[str, Any]:
    """Remap a detection from crop percent to full-frame percent (in place)."""
    x1, y1, x2, y2 = crop
    cw, ch = x2 - x1, y2 - y1
    det["x"] = (x1 + float(det["x"]) / 100.0 * cw) / frame_w * 100.0
    det["y"] = (y1 + float(det["y"]) / 100.0 * ch) / frame_h * 100.0
    det["w"] = float(det["w"]) / 100.0 * cw / frame_w * 100.0
    det["h"] = float(det["h"]) / 100.0 * ch / frame_h * 100.0
    return det


class FoulAnchorMemory:
    """Last ball / carrier position, to bridge a ball hidden during a tackle."""

    def __init__(self, max_age_sec: float = ANCHOR_MAX_AGE_SEC):
        self.max_age_sec = max_age_sec
        self.reset()

    def reset(self) -> None:
        self._last: tuple[float, float, float] | None = None

    def recent(self, t: float | None) -> tuple[float, float] | None:
        """Position seen within ``max_age_sec`` before ``t`` (``None`` if stale)."""
        if self._last is None or t is None:
            return None
        x, y, seen_t = self._last
        age = float(t) - seen_t
        return (x, y) if 0.0 <= age <= self.max_age_sec else None

    def remember(
        self, detections: list[dict[str, Any]] | None, t: float | None
    ) -> None:
        """Store this frame's ball (else carrier) position, if there is one."""
        if t is None:
            return
        anchor = foul_anchor(detections)
        if anchor is not None:
            self._last = (anchor[0], anchor[1], float(t))
