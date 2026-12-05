"""Wall-pass drill: one player passes the ball against a wall and controls the return.

No wall landmark is needed. Each frame we look at the distance between the ball
and the player's feet, measured in the player's own height so it works close to
or far from the camera:

* AT_PLAYER - ball within ``near_ratio`` x height of the feet;
* AWAY      - ball beyond ``away_ratio`` x height (on its way to / from the wall).

A **rep** is AT_PLAYER -> AWAY -> AT_PLAYER. If the ball stays away longer than
``timeout_sec`` (it got away, missed the wall, rolled off) that kick is a
**miss** and the streak resets. Each state must hold for ``debounce_sec`` so a
single bad ball detection does not create a rep.

The wall side (left / right / far) comes from where the ball went furthest.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2

from drills.passing_drill import DEFAULT_MODEL, Detection

AT_PLAYER, AWAY = "AT_PLAYER", "AWAY"


@dataclass
class WallDrillConfig:
    model_path: str = DEFAULT_MODEL
    drill: str = "wall"  # part of the cache key, keeps it apart from passing drills
    conf: float = 0.3
    debounce_sec: float = 0.15
    near_ratio: float = 0.45  # ball this close (x player height) = at the player
    # Ball this far = gone to the wall. Low enough for a camera close to the player
    # (player tall in frame, wall only ~0.8-1.2 player heights away on screen).
    away_ratio: float = 0.7
    timeout_sec: float = 4.0  # no return within this = miss
    imgsz: int = 640

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WallRep:
    number: int
    kick_t: float
    return_t: float
    hold_sec: float | None  # touch time before the kick
    max_reach: float  # furthest the ball went, in player heights
    wall_side: str

    @property
    def return_sec(self) -> float:
        return self.return_t - self.kick_t

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "kick_time": round(self.kick_t, 3),
            "return_time": round(self.return_t, 3),
            "return_sec": round(self.return_sec, 3),
            "hold_sec": None if self.hold_sec is None else round(self.hold_sec, 3),
            "max_reach": round(self.max_reach, 2),
            "wall_side": self.wall_side,
        }


def pick_player(dets: list[Detection]) -> Detection | None:
    """The drill player: the biggest person in view (nearest the camera)."""
    people = [d for d in dets if d.cls in ("player", "player_with_ball")]
    if not people:
        return None
    return max(people, key=lambda d: (d.box[3] - d.box[1]) * d.conf)


def ball_distance(
    player: Detection, ball: tuple[float, float]
) -> tuple[float, float, float]:
    """(distance in player heights, dx, dy) from the player's feet to the ball."""
    x1, y1, x2, y2 = player.box
    height = max(1.0, y2 - y1)
    fx, fy = (x1 + x2) / 2, y2
    dx, dy = ball[0] - fx, ball[1] - fy
    return math.hypot(dx, dy) / height, dx, dy


def _side(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "far" if dy < 0 else "near"


@dataclass
class WallPassCounter:
    cfg: WallDrillConfig
    fps: float
    state: str | None = None
    candidate: str | None = None
    candidate_since: float | None = None
    at_since: float | None = None  # when the ball came to the player
    kick_t: float | None = None  # when it left
    reach: float = 0.0
    reach_dxdy: tuple[float, float] = (0.0, 0.0)
    reps: list[WallRep] = field(default_factory=list)
    misses: list[float] = field(default_factory=list)
    streak: int = 0
    best_streak: int = 0

    def update(
        self, player: Detection | None, ball: tuple[float, float] | None, t: float
    ) -> WallRep | None:
        # Ball gone for too long after a kick -> miss.
        if (
            self.state == AWAY
            and self.kick_t is not None
            and t - self.kick_t > self.cfg.timeout_sec
        ):
            self.misses.append(round(self.kick_t, 3))
            self.state, self.kick_t, self.streak = None, None, 0
        if player is None or ball is None:
            return None
        dist, dx, dy = ball_distance(player, ball)
        if self.state == AWAY and dist > self.reach:
            self.reach, self.reach_dxdy = dist, (dx, dy)
        zone = (
            AT_PLAYER
            if dist <= self.cfg.near_ratio
            else AWAY
            if dist >= self.cfg.away_ratio
            else None
        )
        if zone is None:  # in between: keep the current state
            self.candidate = None
            return None
        if zone != self.candidate:
            self.candidate, self.candidate_since = zone, t
        if zone == self.state or t - self.candidate_since < self.cfg.debounce_sec:
            return None
        # Confirmed change of state.
        since = self.candidate_since
        rep = None
        if zone == AWAY:
            self.kick_t = since
            self.reach, self.reach_dxdy = dist, (dx, dy)
        elif self.state == AWAY and self.kick_t is not None:
            rep = WallRep(
                len(self.reps) + 1,
                self.kick_t,
                since,
                None if self.at_since is None else self.kick_t - self.at_since,
                self.reach,
                _side(*self.reach_dxdy),
            )
            self.reps.append(rep)
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
        if zone == AT_PLAYER:
            self.at_since = since
            self.kick_t = None
        self.state = zone
        return rep

    def finish(self, t_end: float) -> None:
        """A kick that never came back by the end of the video is a miss."""
        if self.state == AWAY and self.kick_t is not None and t_end - self.kick_t > 1.0:
            self.misses.append(round(self.kick_t, 3))


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(x, nd)


def wall_report(
    reps: list[dict[str, Any]],
    misses: list[float],
    duration_sec: float,
    best_streak: int,
) -> dict[str, Any]:
    """Coaching report for the wall drill."""
    n = len(reps)
    attempts = n + len(misses)
    returns = [r["return_sec"] for r in reps]
    holds = [r["hold_sec"] for r in reps if r["hold_sec"] is not None]
    kicks = [r["kick_time"] for r in reps]
    gaps = [b - a for a, b in itertools.pairwise(kicks)]
    mean_gap = _mean(gaps)
    consistency = None
    if mean_gap and len(gaps) >= 2:
        sd = (sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)) ** 0.5
        consistency = round(100 * max(0.0, 1 - sd / mean_gap))
    minutes = max(1, math.ceil(duration_sec / 60)) if duration_sec else 1
    per_minute = [0] * minutes
    for t in kicks:
        per_minute[min(minutes - 1, int(t // 60))] += 1
    sides: dict[str, int] = {}
    for r in reps:
        sides[r["wall_side"]] = sides.get(r["wall_side"], 0) + 1
    success = round(100 * n / attempts, 1) if attempts else None
    avg_ret, avg_hold = _mean(returns), _mean(holds)

    # Rating 0-10 (each part 0-10, shown so the score is explainable).
    parts: dict[str, float] = {}
    if success is not None:
        parts["accuracy"] = success / 10
    if avg_ret is not None:  # <= 1 s round trip is perfect, 3 s+ is 0
        parts["return_speed"] = 10 * max(0.0, min(1.0, 1 - (avg_ret - 1.0) / 2.0))
    if avg_hold is not None:  # one/two-touch: <= 0.6 s perfect, 2.5 s+ is 0
        parts["first_touch"] = 10 * max(0.0, min(1.0, 1 - (avg_hold - 0.6) / 1.9))
    if consistency is not None:
        parts["rhythm"] = consistency / 10
    weights = {
        "accuracy": 0.35,
        "return_speed": 0.25,
        "first_touch": 0.25,
        "rhythm": 0.15,
    }
    total_w = sum(weights[k] for k in parts)
    score = sum(parts[k] * weights[k] for k in parts) / total_w if total_w else 0.0

    return {
        "reps": n,
        "misses": len(misses),
        "miss_times": misses,
        "success_pct": success,
        "reps_per_min": round(60 * n / duration_sec, 1) if duration_sec else 0.0,
        "best_streak": best_streak,
        "return": {
            "avg_sec": _r(avg_ret),
            "fastest_sec": _r(min(returns)) if returns else None,
            "slowest_sec": _r(max(returns)) if returns else None,
        },
        "touch": {"avg_hold_sec": _r(avg_hold)},
        "tempo": {"avg_gap_sec": _r(mean_gap), "consistency_score": consistency},
        "timeline": {"reps_per_minute": per_minute},
        "wall_sides": sides,
        "avg_reach": _r(_mean([r["max_reach"] for r in reps])),
        "rating": {
            "rating": round(score, 1),
            "parts": {k: round(v, 1) for k, v in parts.items()},
            "verdict": "excellent"
            if score >= 8
            else "good"
            if score >= 6.5
            else "average"
            if score >= 5
            else "needs work",
        },
    }


def draw_wall_overlay(
    frame,
    player: Detection | None,
    ball: tuple[float, float] | None,
    counter: WallPassCounter,
) -> None:
    if player is not None:
        x1, y1, x2, y2 = map(int, player.box)
        color = (60, 200, 60) if counter.state == AT_PLAYER else (40, 160, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if ball is not None:
            cv2.line(
                frame,
                ((x1 + x2) // 2, y2),
                tuple(map(int, ball)),
                color,
                1,
                cv2.LINE_AA,
            )
    if ball is not None:
        cv2.circle(frame, tuple(map(int, ball)), 8, (255, 255, 255), 2, cv2.LINE_AA)
    last = counter.reps[-1] if counter.reps else None
    lines = [
        f"Reps: {len(counter.reps)}   Misses: {len(counter.misses)}",
        f"Streak: {counter.streak}  (best {counter.best_streak})",
        f"Ball: {'at player' if counter.state == AT_PLAYER else 'away' if counter.state == AWAY else '-'}",
        f"Last return: {last.return_sec:.2f}s" if last else "Last return: -",
    ]
    cv2.rectangle(frame, (5, 5), (300, 12 + 22 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (12, 28 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
