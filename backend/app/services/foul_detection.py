"""Foul detection from the separate foul YOLO model (``fouldetection.pt``).

The foul model is a 5-epoch YOLOv8n that looks at one frame at a time, with three
classes:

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

Detections use the same percent coordinates as everything else
(``{class, confidence, x, y, w, h}``, top-left origin).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from app.model_config import (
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
        min_foul_samples: int = 2,
        match_iou: float = 0.15,
        match_distance_pct: float = 10.0,
        match_window_sec: float = 0.5,
        cooldown_sec: float = 5.0,
        player_iou: float = 0.20,
        player_distance_pct: float = 6.0,
        nominal_sample_sec: float = 0.2,
        max_events: int = 200,
    ):
        self.enabled = enabled
        self.min_foul_samples = max(1, int(min_foul_samples))
        self.match_iou = match_iou
        self.match_distance_pct = match_distance_pct
        self.match_window_sec = match_window_sec
        self.cooldown_sec = cooldown_sec
        self.player_iou = player_iou
        self.player_distance_pct = player_distance_pct
        # Clock used when frames arrive without a timestamp (live mode).
        self.nominal_sample_sec = nominal_sample_sec
        self.max_events = max_events
        self.reset()

    def reset(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.fouls = dict.fromkeys(TEAM_IDS, 0)
        self.unattributed = 0
        self.flicker_rejections = 0
        self._candidate: dict[str, Any] | None = None
        self._last_confirmed_t = -math.inf
        self._counter = 0
        self._samples = 0

    # -- matching ---------------------------------------------------------

    def match_player(
        self, box: Box, players: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Tracked player for a ``fouling_player``/``victim`` box (IoU, else nearest)."""
        tracked = [
            p
            for p in players
            if _cls(p) in PLAYER_CLASSES and p.get("track_id") is not None
        ]
        if not tracked:
            return None
        best = max(tracked, key=lambda p: box_iou(box, _box(p)))
        if box_iou(box, _box(best)) >= self.player_iou:
            return best
        nearest = min(tracked, key=lambda p: _center_distance(box, _box(p)))
        if _center_distance(box, _box(nearest)) <= self.player_distance_pct:
            return nearest
        return None

    @staticmethod
    def _strongest(
        dets: list[dict[str, Any]], cls_name: str, near: Box | None = None
    ) -> dict[str, Any] | None:
        """Highest-confidence box of a class (overlapping ``near`` preferred)."""
        cands = [d for d in dets if _cls(d) == cls_name]
        if near is not None:
            touching = [d for d in cands if box_iou(_box(d), near) > 0.0]
            cands = touching or cands
        return max(cands, key=lambda d: float(d.get("confidence", 0.0)), default=None)

    def _evidence(self, foul_dets: list[dict[str, Any]]) -> dict[str, Any] | None:
        foul = self._strongest(foul_dets, FOUL_CLASS)
        near = _box(foul) if foul is not None else None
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
        else:
            return None
        return {"box": box, "confidence": conf, "fouler": fouler, "victim": victim}

    def _same_foul(self, cand: dict[str, Any], box: Box, t: float) -> bool:
        if t - cand["last_t"] > self.match_window_sec:
            return False
        return (
            box_iou(box, cand["box"]) >= self.match_iou
            or _center_distance(box, cand["box"]) <= self.match_distance_pct
        )

    # -- update -----------------------------------------------------------

    def update(
        self,
        foul_detections: list[dict[str, Any]] | None,
        players: list[dict[str, Any]],
        timestamp: float | None = None,
        frame_index: int | None = None,
    ) -> dict[str, Any] | None:
        """One analysed sample. Returns the foul confirmed on it, if any.

        ``foul_detections`` are this sample's foul-model boxes (``None`` = the foul
        model did not run). ``players`` are the tracked player detections.
        """
        if foul_detections is None:
            return None
        self.enabled = True
        self._samples += 1
        t = (
            float(timestamp)
            if timestamp is not None
            else self._samples * self.nominal_sample_sec
        )

        cand = self._candidate
        if cand is not None and t - cand["last_t"] > self.match_window_sec:
            self._drop_candidate()
            cand = None

        if t - self._last_confirmed_t < self.cooldown_sec:
            return None

        evidence = self._evidence(foul_detections)
        if evidence is None:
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
                "fouler_votes": Counter(),
                "victim_votes": Counter(),
                "teams": {},
            }

        cand["samples"] += 1
        cand["last_t"] = t
        cand["box"] = evidence["box"]
        if evidence["confidence"] > cand["confidence"]:
            cand["confidence"] = evidence["confidence"]
            cand["best_box"] = evidence["box"]
        self._vote(cand, evidence, players)

        if cand["samples"] < self.min_foul_samples:
            return None
        return self._confirm(cand, t)

    def _vote(
        self,
        cand: dict[str, Any],
        evidence: dict[str, Any],
        players: list[dict[str, Any]],
    ) -> None:
        fouler = (
            self.match_player(_box(evidence["fouler"]), players)
            if evidence["fouler"] is not None
            else None
        )
        victim = (
            self.match_player(_box(evidence["victim"]), players)
            if evidence["victim"] is not None
            else None
        )
        if fouler is not None and victim is fouler:
            victim = None  # one player cannot foul themselves
        for role, p in (("fouler_votes", fouler), ("victim_votes", victim)):
            if p is None:
                continue
            tid = int(p["track_id"])
            cand[role][tid] += 1
            team = _team_of(p)
            if team is not None:
                cand["teams"][tid] = team

    def _drop_candidate(self) -> None:
        if self._candidate is not None and self._candidate["samples"] < (
            self.min_foul_samples
        ):
            self.flicker_rejections += 1
        self._candidate = None

    def _confirm(self, cand: dict[str, Any], t: float) -> dict[str, Any]:
        fouler = cand["fouler_votes"].most_common(1)
        victims = [
            tid
            for tid, _ in cand["victim_votes"].most_common()
            if not fouler or tid != fouler[0][0]
        ]
        fouling_player = fouler[0][0] if fouler else None
        victim_player = victims[0] if victims else None
        team = cand["teams"].get(fouling_player)
        victim_team = cand["teams"].get(victim_player)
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
            "events": list(self.events),
        }
