"""Single-cone drills: find the cone by its colour, then score the player.

Cone detection
--------------
The cone does not move, so it is found once from a handful of frames at the
start: an HSV mask of the usual training-cone colours (orange, yellow, red,
lime, blue), cleaned up, and the blob that looks most like a cone (small,
solid, at least as tall as ~0.6x its width, not inside a person's box) wins.
The median over the frames gives a stable box.

Drill 1 - run to the cone and back (``ConeCircuitCounter``)
-----------------------------------------------------------
Stand away from the cone, run to it, run back to the start, repeat (target 8
laps). Setting ``circle_deg`` (e.g. 270) also requires going around the cone. Distances are measured in the player's own
height so the drill works near or far from the camera.

* START spot = where the player stood (feet) when first seen away from the cone.
* AT_CONE    = feet within ``near_ratio`` x height of the cone base.
* HOME       = feet back within ``home_ratio`` x the start distance of the start spot.

While at the cone, the angle of the feet around the cone is accumulated; a lap
counts when the player went cone -> around (>= ``circle_deg``) -> home. Going
back home without circling is an *incomplete* lap.

Drill 2 - pass at the cone (``ConeTargetCounter``)
--------------------------------------------------
Pass the ball at the cone from a distance. A kick is the ball leaving the
player's feet; it is a **hit** when the ball reaches the cone (within
``hit_ratio`` x cone height of the cone box), otherwise a **miss** with how far
it passed from the cone.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from drills.passing_drill import DEFAULT_MODEL, Detection
from drills.wall_drill import pick_player

PLAYER_HEIGHT_M = 1.75  # used only to turn "player heights" into rough metres

# (lower HSV, upper HSV) ranges of common training-cone colours (OpenCV H is 0-179).
CONE_COLOURS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "orange": [((5, 120, 120), (22, 255, 255))],
    "yellow": [((22, 110, 130), (35, 255, 255))],
    "red": [((0, 140, 110), (5, 255, 255)), ((170, 140, 110), (179, 255, 255))],
    "lime": [((35, 110, 110), (50, 255, 255))],
    "blue": [((95, 150, 90), (125, 255, 255))],
}


# ----------------------------------------------------------------------------
# Cone detection
# ----------------------------------------------------------------------------


@dataclass
class Cone:
    box: tuple[float, float, float, float]
    colour: str

    @property
    def base(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)

    @property
    def centre(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])

    def to_dict(self) -> dict[str, Any]:
        return {"box": [round(v, 1) for v in self.box], "colour": self.colour}


def _inside_any(box, people: list[tuple[float, float, float, float]]) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in people)


def find_cone_candidates(
    frame: np.ndarray, people: list[tuple[float, float, float, float]] | None = None
) -> list[tuple[float, tuple[float, float, float, float], str]]:
    """[(score, box, colour)] of cone-like coloured blobs in one BGR frame."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)
    min_area = max(20.0, 0.00002 * w * h)
    max_area = 0.02 * w * h
    out = []
    for name, ranges in CONE_COLOURS.items():
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not (min_area <= area <= max_area):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            box = (float(x), float(y), float(x + bw), float(y + bh))
            if people and _inside_any(box, people):
                continue  # a shirt / sock, not a cone
            aspect = bh / max(1, bw)
            if aspect < 0.25:
                continue  # flat stripe (line, banner); flat disc cones are ~0.3-0.5
            solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(c)))
            # Cones: solid, a bit taller than wide, wider at the bottom.
            bottom = mask[y + bh * 2 // 3 : y + bh, x : x + bw].mean()
            top = mask[y : y + max(1, bh // 3), x : x + bw].mean()
            # Taper: a cone fills much more of its bottom third than its top third.
            taper = max(0.0, (bottom - top) / max(1.0, bottom))
            shape = min(1.0, aspect) * solidity * (0.25 + taper)
            out.append((shape * math.sqrt(area), box, name))
    return out


def detect_cone(
    frames: list[np.ndarray], people_per_frame: list[list[tuple]] | None = None
) -> Cone | None:
    """The cone from a few frames: best blob per frame, then the median box."""
    picks: list[tuple[tuple[float, float, float, float], str]] = []
    for i, f in enumerate(frames):
        people = people_per_frame[i] if people_per_frame else None
        cands = find_cone_candidates(f, people)
        if cands:
            _, box, colour = max(cands, key=lambda c: c[0])
            picks.append((box, colour))
    if not picks:
        return None
    # Keep the picks that agree with the most common location (cone is static).
    centres = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b, _ in picks])
    med = np.median(centres, axis=0)
    sizes = np.array([b[3] - b[1] for b, _ in picks])
    tol = max(10.0, 1.5 * float(np.median(sizes)))
    keep = [
        p for p, c in zip(picks, centres, strict=True) if np.hypot(*(c - med)) <= tol
    ]
    boxes = np.array([b for b, _ in keep])
    colours = [c for _, c in keep]
    box = tuple(float(v) for v in np.median(boxes, axis=0))
    return Cone(box, max(set(colours), key=colours.count))


def detect_cones(
    frames: list[np.ndarray],
    people_per_frame: list[list[tuple]] | None = None,
    n: int = 2,
) -> list[Cone]:
    """The n strongest static cones over a few frames, sorted left to right."""
    clusters: list[dict[str, Any]] = []  # {"c": centre, "w": width, "score", "picks"}
    for i, f in enumerate(frames):
        people = people_per_frame[i] if people_per_frame else None
        best: dict[int, tuple] = {}  # best candidate per cluster in this frame
        for score, box, colour in find_cone_candidates(f, people):
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            w = box[2] - box[0]
            for k, cl in enumerate(clusters):
                if math.dist(c, cl["c"]) <= max(15.0, 0.8 * max(w, cl["w"])):
                    break
            else:
                clusters.append({"c": c, "w": w, "score": 0.0, "picks": []})
                k = len(clusters) - 1
            if k not in best or score > best[k][0]:
                best[k] = (score, box, colour)
        for k, (score, box, colour) in best.items():
            clusters[k]["score"] += score
            clusters[k]["picks"].append((box, colour))
    top = sorted(clusters, key=lambda cl: -cl["score"])[:n]
    cones = []
    for cl in top:
        boxes = np.array([b for b, _ in cl["picks"]])
        colours = [c for _, c in cl["picks"]]
        box = tuple(float(v) for v in np.median(boxes, axis=0))
        cones.append(Cone(box, max(set(colours), key=colours.count)))
    return sorted(cones, key=lambda c: c.base[0])


def relocate_cones(
    frame: np.ndarray,
    cones: list[Cone],
    people: list[tuple[float, float, float, float]] | None = None,
    smooth: float = 0.5,
) -> int:
    """Find each cone again in this frame and move it there (in place).

    Cones get kicked, nudged or the camera shifts, so the drills keep looking.
    Only blobs of the cone's own colour near its last spot count; a cone hidden
    by the player (or not seen) keeps its last position. Returns how many moved.
    """
    cands = find_cone_candidates(frame, people)
    taken: set[int] = set()
    moved = 0
    for cone in cones:
        w = cone.box[2] - cone.box[0]
        reach = 3.0 * max(w, cone.height) + 20.0
        best, best_d = None, reach
        for i, (_, box, colour) in enumerate(cands):
            if i in taken or colour != cone.colour:
                continue
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            bw = box[2] - box[0]
            if not 0.4 * w <= bw <= 2.5 * w:  # a fragment or another big blob
                continue
            d = math.dist(c, cone.centre)
            if d < best_d:
                best, best_d = i, d
        if best is None:
            continue
        taken.add(best)
        box = cands[best][1]
        cone.box = tuple(
            float(smooth * old + (1 - smooth) * new)
            for old, new in zip(cone.box, box, strict=True)
        )
        moved += 1
    return moved


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------


def feet(player: Detection) -> tuple[float, float]:
    x1, _, x2, y2 = player.box
    return ((x1 + x2) / 2, y2)


def player_height(player: Detection) -> float:
    return max(1.0, player.box[3] - player.box[1])


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(x, nd)


def _consistency(xs: list[float]) -> int | None:
    m = _mean(xs)
    if not m or len(xs) < 2:
        return None
    sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
    return round(100 * max(0.0, 1 - sd / m))


def _verdict(score: float) -> str:
    return (
        "excellent"
        if score >= 8
        else "good"
        if score >= 6.5
        else "average"
        if score >= 5
        else "needs work"
    )


def _rating(parts: dict[str, float], weights: dict[str, float]) -> dict[str, Any]:
    total_w = sum(weights[k] for k in parts)
    score = sum(parts[k] * weights[k] for k in parts) / total_w if total_w else 0.0
    return {
        "rating": round(score, 1),
        "parts": {k: round(v, 1) for k, v in parts.items()},
        "verdict": _verdict(score),
    }


# ----------------------------------------------------------------------------
# Drill 1: cone circuit
# ----------------------------------------------------------------------------

HOME, TO_CONE, AT_CONE, BACK = "HOME", "TO_CONE", "AT_CONE", "BACK"


@dataclass
class ConeCircuitConfig:
    model_path: str = DEFAULT_MODEL
    drill: str = "cone_circuit"  # part of the cache key
    conf: float = 0.3
    target_laps: int = 8
    near_ratio: float = 0.8  # feet this close (x height) to the cone base = at the cone
    home_ratio: float = 0.2  # back within this share of the start distance = home
    # Angle around the cone needed for a lap. 0 = just run to the cone and back
    # (the default drill); e.g. 270 = must also go around the cone.
    circle_deg: float = 0.0
    debounce_sec: float = 0.2
    imgsz: int = 640

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConeShuttleConfig(ConeCircuitConfig):
    """Sprint to the cone with the ball, turn, sprint back."""

    drill: str = "cone_shuttle"


@dataclass
class ConeLap:
    number: int
    start_t: float  # left the start spot
    cone_t: float  # reached the cone
    leave_cone_t: float  # finished circling, heading back
    home_t: float  # back at the start spot
    circle_deg: float
    direction: str  # "clockwise" / "anticlockwise" (as seen on screen)
    tightness: float | None  # mean distance from the cone while circling (x height)
    ball_control: float | None  # share of frames with the ball at the feet

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "start_time": round(self.start_t, 3),
            "lap_sec": round(self.home_t - self.start_t, 3),
            "out_sec": round(self.cone_t - self.start_t, 3),
            "circle_sec": round(self.leave_cone_t - self.cone_t, 3),
            "back_sec": round(self.home_t - self.leave_cone_t, 3),
            "circle_deg": round(self.circle_deg),
            "direction": self.direction,
            "tightness": _r(self.tightness),
            "ball_control": _r(self.ball_control),
        }


@dataclass
class ConeCircuitCounter:
    cfg: ConeCircuitConfig
    cone: Cone
    home: tuple[float, float] | None = None
    home_dist: float | None = None  # start distance to the cone, in player heights
    state: str | None = None
    candidate: str | None = None
    candidate_since: float = 0.0
    laps: list[ConeLap] = field(default_factory=list)
    incomplete: list[float] = field(default_factory=list)
    # current lap
    lap_start: float | None = None
    cone_t: float | None = None
    leave_t: float | None = None
    angle_sum: float = 0.0
    last_angle: float | None = None
    circle_dists: list[float] = field(default_factory=list)
    ball_frames: int = 0
    ball_near: int = 0

    def _zone(self, f: tuple[float, float], h: float) -> str | None:
        cx, cy = self.cone.base
        d_cone = math.hypot(f[0] - cx, f[1] - cy) / h
        if d_cone <= self.cfg.near_ratio:
            return AT_CONE
        if self.home is not None and self.home_dist:
            d_home = math.hypot(f[0] - self.home[0], f[1] - self.home[1]) / h
            if d_home <= self.cfg.home_ratio * self.home_dist:
                return HOME
        return None  # in between: running out or back

    def update(
        self, player: Detection | None, ball: tuple[float, float] | None, t: float
    ) -> ConeLap | None:
        if player is None:
            return None
        f, h = feet(player), player_height(player)
        cx, cy = self.cone.base
        d_cone = math.hypot(f[0] - cx, f[1] - cy) / h
        if self.home is None:
            # Start spot: first time the player is clearly away from the cone.
            if d_cone > self.cfg.near_ratio * 2:
                self.home, self.home_dist = f, d_cone
                self.state = HOME
            return None

        if self.state in (TO_CONE, AT_CONE, BACK) and ball is not None:
            self.ball_frames += 1
            if math.hypot(ball[0] - f[0], ball[1] - f[1]) / h <= 0.8:
                self.ball_near += 1

        # Angle around the cone while close to it (unwrapped, signed).
        # (Right on top of the cone base the angle is meaningless, so skip it.)
        if (
            self.cfg.circle_deg > 0
            and self.state == AT_CONE
            and 0.25 <= d_cone <= self.cfg.near_ratio * 1.6
        ):
            ang = math.degrees(math.atan2(f[1] - cy, f[0] - cx))
            if self.last_angle is not None:
                step = (ang - self.last_angle + 180) % 360 - 180
                if abs(step) < 120:  # bigger jumps are detection noise, not running
                    self.angle_sum += step
            self.last_angle = ang
            self.circle_dists.append(d_cone)

        zone = self._zone(f, h)
        if zone is None:
            self.candidate = None
            if self.state == HOME:  # left the start spot
                self.state, self.lap_start = TO_CONE, t
                self._reset_lap()
            elif self.state == AT_CONE and abs(self.angle_sum) >= self.cfg.circle_deg:
                self.state, self.leave_t = BACK, t
            return None
        if zone != self.candidate:
            self.candidate, self.candidate_since = zone, t
        if t - self.candidate_since < self.cfg.debounce_sec:
            return None
        since = self.candidate_since
        if zone == AT_CONE and self.state in (TO_CONE, HOME):
            if self.state == HOME:
                self.lap_start = since
                self._reset_lap()
            self.state, self.cone_t, self.last_angle = AT_CONE, since, None
        elif zone == HOME and self.state != HOME:
            lap = None
            circled = abs(self.angle_sum) >= self.cfg.circle_deg
            if self.state in (AT_CONE, BACK) and circled and self.cone_t is not None:
                lap = ConeLap(
                    len(self.laps) + 1,
                    self.lap_start if self.lap_start is not None else self.cone_t,
                    self.cone_t,
                    self.leave_t if self.leave_t is not None else since,
                    since,
                    abs(self.angle_sum),
                    # Image y points down, so a positive angle sum is clockwise on screen.
                    "none"
                    if self.cfg.circle_deg <= 0
                    else "clockwise"
                    if self.angle_sum > 0
                    else "anticlockwise",
                    _mean(self.circle_dists),
                    self.ball_near / self.ball_frames if self.ball_frames else None,
                )
                self.laps.append(lap)
            elif self.lap_start is not None:
                self.incomplete.append(round(self.lap_start, 3))
            self.state = HOME
            self._reset_lap()
            self.lap_start = None
            return lap
        return None

    def _reset_lap(self) -> None:
        self.cone_t = self.leave_t = self.last_angle = None
        self.angle_sum = 0.0
        self.circle_dists = []
        self.ball_frames = self.ball_near = 0


# ----------------------------------------------------------------------------
# Drill: 2-cone roundabout (dribble around both cones, e.g. a figure of 8)
# ----------------------------------------------------------------------------

LEFT_SIDE, RIGHT_SIDE = "LEFT", "RIGHT"


@dataclass
class RoundaboutConfig(ConeCircuitConfig):
    drill: str = "cone_roundabout"
    # Past a cone's outer side by this share of the cone gap = went round it.
    outside_ratio: float = 0.07


@dataclass
class RoundaboutCounter:
    """A lap = round the outside of one cone, then the other, and back again."""

    cfg: RoundaboutConfig
    cones: list[Cone]  # left, right
    side: str | None = None  # last cone gone round
    start_side: str | None = None
    candidate: str | None = None
    candidate_since: float = 0.0
    lap_start: float | None = None
    half_t: float | None = None  # went round the far cone
    laps: list[ConeLap] = field(default_factory=list)
    incomplete: list[float] = field(default_factory=list)
    ball_frames: int = 0
    ball_near: int = 0

    @property
    def cone(self) -> Cone:  # for the shared overlay code
        return self.cones[0]

    @property
    def state(self) -> str | None:
        return self.side

    def _zone(self, f: tuple[float, float]) -> str | None:
        (lx, _), (rx, _) = self.cones[0].base, self.cones[1].base
        margin = self.cfg.outside_ratio * abs(rx - lx)
        if f[0] < lx - margin:
            return LEFT_SIDE
        if f[0] > rx + margin:
            return RIGHT_SIDE
        return None

    def update(
        self, player: Detection | None, ball: tuple[float, float] | None, t: float
    ) -> ConeLap | None:
        if player is None:
            return None
        f, h = feet(player), player_height(player)
        if self.lap_start is not None and ball is not None:
            self.ball_frames += 1
            if math.hypot(ball[0] - f[0], ball[1] - f[1]) / h <= 0.8:
                self.ball_near += 1
        zone = self._zone(f)
        if zone != self.candidate:
            self.candidate, self.candidate_since = zone, t
        if zone is None or zone == self.side:
            return None
        if t - self.candidate_since < self.cfg.debounce_sec:
            return None
        since, self.side = self.candidate_since, zone
        if self.lap_start is None:  # first cone gone round: the lap starts here
            self.lap_start, self.start_side = since, zone
            return None
        if zone != self.start_side:  # round the far cone: half way
            self.half_t = since
            return None
        lap = ConeLap(
            len(self.laps) + 1,
            self.lap_start,
            self.half_t if self.half_t is not None else since,
            self.half_t if self.half_t is not None else since,
            since,
            360.0,
            "none",
            None,
            self.ball_near / self.ball_frames if self.ball_frames else None,
        )
        self.laps.append(lap)
        self.lap_start, self.half_t = since, None
        self.ball_frames = self.ball_near = 0
        return lap


def draw_roundabout_overlay(
    frame, player, ball, counter: RoundaboutCounter | None
) -> None:
    if counter is not None:
        for c in counter.cones:
            _draw_cone(frame, c)
    if player is not None:
        x1, y1, x2, y2 = map(int, player.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 200, 60), 2)
    if ball is not None:
        cv2.circle(frame, tuple(map(int, ball)), 8, (255, 255, 255), 2, cv2.LINE_AA)
    if counter is None:
        _panel(frame, ["Looking for the cones..."])
        return
    last = counter.laps[-1] if counter.laps else None
    side = {LEFT_SIDE: "round the left cone", RIGHT_SIDE: "round the right cone"}
    _panel(
        frame,
        [
            f"Laps: {len(counter.laps)} / {counter.cfg.target_laps}",
            f"Last: {side.get(counter.side or '', '-')}",
            f"Last lap: {last.home_t - last.start_t:.2f}s" if last else "Last lap: -",
        ],
    )


def circuit_report(
    laps: list[dict[str, Any]],
    incomplete: list[float],
    target: int,
    duration_sec: float,
) -> dict[str, Any]:
    n = len(laps)
    times = [lap["lap_sec"] for lap in laps]
    first_half, second_half = times[: n // 2], times[n // 2 :]
    fatigue = None
    if len(first_half) >= 2 and second_half:
        fatigue = round(100 * (_mean(second_half) / _mean(first_half) - 1), 1)
    dirs: dict[str, int] = {}
    for lap in laps:
        if lap["direction"] != "none":
            dirs[lap["direction"]] = dirs.get(lap["direction"], 0) + 1
    tight = [lap["tightness"] for lap in laps if lap["tightness"] is not None]
    control = [lap["ball_control"] for lap in laps if lap["ball_control"] is not None]
    avg_lap = _mean(times)
    consistency = _consistency(times)

    parts: dict[str, float] = {
        "completion": 10 * min(1.0, n / target) if target else 0.0
    }
    if avg_lap is not None:  # <= 6 s per lap perfect, 16 s+ is 0
        parts["speed"] = 10 * max(0.0, min(1.0, 1 - (avg_lap - 6) / 10))
    if tight:  # circling within 0.5 heights is perfect, 1.5+ is 0
        parts["tight_turns"] = 10 * max(0.0, min(1.0, 1 - (_mean(tight) - 0.5)))
    if consistency is not None:
        parts["consistency"] = consistency / 10
    if control:
        parts["ball_control"] = 10 * _mean(control)
    weights = {
        "completion": 0.3,
        "speed": 0.25,
        "tight_turns": 0.15,
        "consistency": 0.15,
        "ball_control": 0.15,
    }

    return {
        "laps": n,
        "target_laps": target,
        "completed_target": n >= target,
        "incomplete": len(incomplete),
        "incomplete_times": incomplete,
        "lap_time": {
            "avg_sec": _r(avg_lap),
            "fastest_sec": _r(min(times)) if times else None,
            "slowest_sec": _r(max(times)) if times else None,
        },
        "phases": {
            "out_sec": _r(_mean([lap["out_sec"] for lap in laps])),
            "circle_sec": _r(_mean([lap["circle_sec"] for lap in laps])),
            "back_sec": _r(_mean([lap["back_sec"] for lap in laps])),
        },
        "fatigue_pct": fatigue,  # + = later laps slower than early ones
        "consistency_score": consistency,
        "directions": dirs,
        "avg_tightness": _r(_mean(tight)),
        "ball_control_pct": _r(100 * _mean(control), 1) if control else None,
        "laps_per_min": round(60 * n / duration_sec, 1) if duration_sec else 0.0,
        "rating": _rating(parts, weights),
    }


# ----------------------------------------------------------------------------
# Drill 2: pass at the cone
# ----------------------------------------------------------------------------

AT_FEET, IN_FLIGHT = "AT_FEET", "IN_FLIGHT"


@dataclass
class ConeTargetConfig:
    model_path: str = DEFAULT_MODEL
    drill: str = "cone_target"  # part of the cache key
    conf: float = 0.3
    near_ratio: float = 0.6  # ball this close (x player height) = at the feet
    away_ratio: float = 1.2  # ball this far = kicked
    hit_ratio: float = 0.5  # ball within this x cone height of the cone box = hit
    flight_sec: float = 3.0  # a pass is judged within this time
    debounce_sec: float = 0.1
    imgsz: int = 640

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConePass:
    number: int
    kick_t: float
    hit: bool
    miss_m: float | None  # closest the ball came to the cone, rough metres (0 = hit)
    side: str | None  # where a miss went: left / right / short / long
    speed_mps: float | None  # rough ball speed just after the kick
    distance_m: float | None  # rough kick distance to the cone

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "kick_time": round(self.kick_t, 3),
            "hit": self.hit,
            "miss_m": _r(self.miss_m),
            "side": self.side,
            "speed_mps": _r(self.speed_mps, 1),
            "distance_m": _r(self.distance_m, 1),
        }


def _box_gap(box, p: tuple[float, float]) -> tuple[float, float]:
    """(dx, dy) from point p to the box (0 inside)."""
    x1, y1, x2, y2 = box
    dx = x1 - p[0] if p[0] < x1 else p[0] - x2 if p[0] > x2 else 0.0
    dy = y1 - p[1] if p[1] < y1 else p[1] - y2 if p[1] > y2 else 0.0
    return dx, dy


@dataclass
class ConeTargetCounter:
    cfg: ConeTargetConfig
    cone: Cone
    state: str | None = None
    candidate: str | None = None
    candidate_since: float = 0.0
    passes: list[ConePass] = field(default_factory=list)
    # current flight
    kick_t: float | None = None
    kick_xy: tuple[float, float] | None = None
    kick_h: float = 1.0
    best_gap: float = math.inf
    best_xy: tuple[float, float] | None = None
    flight: list[tuple[float, tuple[float, float]]] = field(default_factory=list)

    def update(
        self, player: Detection | None, ball: tuple[float, float] | None, t: float
    ) -> ConePass | None:
        done = None
        if self.state == IN_FLIGHT and self.kick_t is not None:
            if ball is not None:
                self.flight.append((t, ball))
                gx, gy = _box_gap(self.cone.box, ball)
                gap = math.hypot(gx, gy)
                if gap < self.best_gap:
                    self.best_gap, self.best_xy = gap, ball
                if gap <= self.cfg.hit_ratio * self.cone.height:
                    done = self._close(hit=True)
            if done is None and t - self.kick_t > self.cfg.flight_sec:
                done = self._close(hit=False)
        if player is None or ball is None:
            return done
        h = player_height(player)
        f = feet(player)
        d = math.hypot(ball[0] - f[0], ball[1] - f[1]) / h
        zone = (
            AT_FEET
            if d <= self.cfg.near_ratio
            else IN_FLIGHT
            if d >= self.cfg.away_ratio
            else None
        )
        if zone is None:
            self.candidate = None
            return done
        if zone != self.candidate:
            self.candidate, self.candidate_since = zone, t
        if zone == self.state or t - self.candidate_since < self.cfg.debounce_sec:
            return done
        if zone == IN_FLIGHT and self.state == AT_FEET:
            self.kick_t, self.kick_xy, self.kick_h = self.candidate_since, f, h
            self.best_gap, self.best_xy, self.flight = math.inf, None, [(t, ball)]
            self.state = IN_FLIGHT
        elif zone == AT_FEET:
            if self.state == IN_FLIGHT and self.kick_t is not None:
                done = self._close(hit=False) or done
            self.state = AT_FEET
        return done

    def _close(self, hit: bool) -> ConePass | None:
        if self.kick_t is None:
            return None
        m_per_px = PLAYER_HEIGHT_M / self.kick_h
        speed = None
        if len(self.flight) >= 2:
            (t0, p0), (t1, p1) = (
                self.flight[0],
                self.flight[min(len(self.flight) - 1, 4)],
            )
            if t1 > t0:
                speed = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (t1 - t0) * m_per_px
        dist = None
        cx, cy = self.cone.base
        if self.kick_xy is not None:
            dist = math.hypot(cx - self.kick_xy[0], cy - self.kick_xy[1]) * m_per_px
        side = None
        if not hit and self.best_xy is not None and self.kick_xy is not None:
            # Which side of the kick->cone line the closest point was on.
            ax, ay = cx - self.kick_xy[0], cy - self.kick_xy[1]
            bx, by = (
                self.best_xy[0] - self.kick_xy[0],
                self.best_xy[1] - self.kick_xy[1],
            )
            along = (ax * bx + ay * by) / max(1e-6, ax * ax + ay * ay)
            cross = ax * by - ay * bx
            if along < 0.8:
                side = "short"
            elif (
                abs(cross) / max(1e-6, math.hypot(ax, ay)) < 0.3 * self.cone.height
                and along > 1
            ):
                side = "long"
            else:
                side = "right" if cross > 0 else "left"
        miss = (
            0.0
            if hit
            else (
                None if not math.isfinite(self.best_gap) else self.best_gap * m_per_px
            )
        )
        p = ConePass(len(self.passes) + 1, self.kick_t, hit, miss, side, speed, dist)
        self.passes.append(p)
        self.kick_t, self.kick_xy, self.flight = None, None, []
        self.best_gap, self.best_xy = math.inf, None
        self.state = None
        return p


def target_report(passes: list[dict[str, Any]], duration_sec: float) -> dict[str, Any]:
    n = len(passes)
    hits = [p for p in passes if p["hit"]]
    misses = [p for p in passes if not p["hit"]]
    miss_m = [p["miss_m"] for p in misses if p["miss_m"] is not None]
    speeds = [p["speed_mps"] for p in passes if p["speed_mps"] is not None]
    sides: dict[str, int] = {}
    for p in misses:
        if p["side"]:
            sides[p["side"]] = sides.get(p["side"], 0) + 1
    streak = best = 0
    for p in passes:
        streak = streak + 1 if p["hit"] else 0
        best = max(best, streak)
    accuracy = round(100 * len(hits) / n, 1) if n else None
    avg_miss = _mean(miss_m)

    parts: dict[str, float] = {}
    if accuracy is not None:
        parts["accuracy"] = accuracy / 10
    if avg_miss is not None:  # misses within 0.5 m are near-perfect, 3 m+ is 0
        parts["near_misses"] = 10 * max(0.0, min(1.0, 1 - (avg_miss - 0.5) / 2.5))
    if speeds:  # firm pass: 8 m/s+ perfect, 2 m/s is 0
        parts["pass_power"] = 10 * max(0.0, min(1.0, (_mean(speeds) - 2) / 6))
    sc = _consistency(speeds)
    if sc is not None:
        parts["consistency"] = sc / 10
    weights = {
        "accuracy": 0.5,
        "near_misses": 0.2,
        "pass_power": 0.15,
        "consistency": 0.15,
    }

    return {
        "passes": n,
        "hits": len(hits),
        "misses": len(misses),
        "accuracy_pct": accuracy,
        "best_streak": best,
        "avg_miss_m": _r(avg_miss),
        "miss_sides": sides,
        "avg_speed_mps": _r(_mean(speeds), 1),
        "avg_distance_m": _r(
            _mean([p["distance_m"] for p in passes if p["distance_m"]]), 1
        ),
        "passes_per_min": round(60 * n / duration_sec, 1) if duration_sec else 0.0,
        "rating": _rating(parts, weights),
    }


# ----------------------------------------------------------------------------
# Overlays
# ----------------------------------------------------------------------------


def _panel(frame, lines: list[str]) -> None:
    cv2.rectangle(frame, (5, 5), (330, 12 + 22 * len(lines)), (0, 0, 0), -1)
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


def _draw_cone(frame, cone: Cone | None) -> None:
    if cone is None:
        return
    x1, y1, x2, y2 = map(int, cone.box)
    cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 165, 255), 2)
    cv2.putText(
        frame,
        "CONE",
        (x1, max(12, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 165, 255),
        1,
        cv2.LINE_AA,
    )


def draw_circuit_overlay(
    frame, player, ball, counter: ConeCircuitCounter | None
) -> None:
    _draw_cone(frame, counter.cone if counter else None)
    if player is not None:
        x1, y1, x2, y2 = map(int, player.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 200, 60), 2)
    if ball is not None:
        cv2.circle(frame, tuple(map(int, ball)), 8, (255, 255, 255), 2, cv2.LINE_AA)
    if counter is None:
        _panel(frame, ["Looking for the cone..."])
        return
    if counter.home is not None:
        cv2.drawMarker(
            frame,
            tuple(map(int, counter.home)),
            (255, 200, 0),
            cv2.MARKER_TILTED_CROSS,
            18,
            2,
        )
    phase = {
        HOME: "at start",
        TO_CONE: "to the cone",
        AT_CONE: "circling" if counter.cfg.circle_deg > 0 else "at the cone",
        BACK: "back to start",
    }.get(counter.state or "", "-")
    last = counter.laps[-1] if counter.laps else None
    _panel(
        frame,
        [
            f"Laps: {len(counter.laps)} / {counter.cfg.target_laps}",
            f"Phase: {phase}",
            f"Around cone: {abs(counter.angle_sum):.0f} deg"
            if counter.state == AT_CONE and counter.cfg.circle_deg > 0
            else f"Incomplete: {len(counter.incomplete)}",
            f"Last lap: {last.home_t - last.start_t:.2f}s" if last else "Last lap: -",
        ],
    )


def draw_target_overlay(frame, player, ball, counter: ConeTargetCounter | None) -> None:
    _draw_cone(frame, counter.cone if counter else None)
    if player is not None:
        x1, y1, x2, y2 = map(int, player.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 200, 60), 2)
    if ball is not None:
        cv2.circle(frame, tuple(map(int, ball)), 8, (255, 255, 255), 2, cv2.LINE_AA)
    if counter is None:
        _panel(frame, ["Looking for the cone..."])
        return
    if counter.state == IN_FLIGHT and len(counter.flight) >= 2:
        pts = np.array([p for _, p in counter.flight], np.int32)
        cv2.polylines(frame, [pts], False, (40, 160, 255), 2, cv2.LINE_AA)
    hits = sum(p.hit for p in counter.passes)
    last = counter.passes[-1] if counter.passes else None
    _panel(
        frame,
        [
            f"Passes: {len(counter.passes)}   Hits: {hits}",
            f"Accuracy: {100 * hits / len(counter.passes):.0f}%"
            if counter.passes
            else "Accuracy: -",
            (
                "Last: HIT"
                if last.hit
                else f"Last: miss {last.miss_m or 0:.1f} m {last.side or ''}"
            )
            if last
            else "Last: -",
        ],
    )


__all__ = [
    "Cone",
    "ConeCircuitConfig",
    "ConeCircuitCounter",
    "ConeShuttleConfig",
    "ConeTargetConfig",
    "ConeTargetCounter",
    "circuit_report",
    "detect_cone",
    "draw_circuit_overlay",
    "draw_target_overlay",
    "pick_player",
    "target_report",
]
