"""Physically plausible ball tracking (one ball per frame).

The detector can fire on shoes, heads, line marks or crowd spots, so the
highest-confidence "football" box can jump across the frame between samples.
A real ball cannot: it moves at most ~35 m/s, and in flight it keeps its
direction - it only changes course when someone touches it.

:class:`BallTracker` runs right after detection, before possession, passes,
goals and analytics. Per sampled frame it keeps **at most one** football
detection: the one consistent with the ball's recent motion, and drops the rest.

* **Speed gate** - distance from the last ball position must be reachable at
  ``max_speed_ms`` (plus a small slack for detection jitter).
* **Direction gate** - with a known velocity, the sighting must be near the
  constant-velocity prediction; a large deviation (e.g. a reversal) is only
  allowed when the ball is at a player's feet (a touch / kick / deflection).
* **Re-acquisition** - after ``lost_reset_sec`` without an accepted sighting
  the gates reset; and if rejected sightings agree with each other for
  ``switch_after`` samples (the tracker locked onto a false ball), it switches.

Distances are in pitch metres when a ``mapper`` (homography) is given;
otherwise in pixels scaled by player box height (~1.8 m), so the gates shrink
for balls far from the camera.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app import model_config

BALL_CLASS = model_config.BALL_CLASS
PLAYER_CLASSES = set(model_config.PLAYER_CLASSES)
PEOPLE_CLASSES = PLAYER_CLASSES | set(model_config.OFFICIAL_CLASSES)
PLAYER_HEIGHT_M = 1.8

# Shoe false positives: a "ball" on the lower legs/feet of a person.
FOOT_ZONE_TOP = 0.65  # lower 35% of the person box
FOOT_ZONE_PAD = 0.15  # horizontal padding (fraction of box width)
SHOE_MAX_ASPECT = 1.4  # shoes are elongated; a ball box is ~square
SHOE_MAX_SIZE_RATIO = 0.25  # ball box side vs person height (ball ~0.12)
DRIBBLE_SPEED_MS = 9.0  # a ball at the feet moves with the player


def _cls(d: dict[str, Any]) -> str:
    return str(d.get("class", "")).lower().strip()


class BallTracker:
    def __init__(
        self,
        mapper: Any = None,
        max_speed_ms: float = 35.0,
        jitter_m: float = 1.0,
        max_accel_ms2: float = 25.0,
        touch_radius_m: float = 1.5,
        lost_reset_sec: float = 1.5,
        switch_after: int = 4,
        switch_radius_m: float = 2.0,
        suspect_confirm: int = 6,
    ):
        self.suspect_confirm = suspect_confirm
        self.mapper = mapper
        self.max_speed_ms = max_speed_ms
        self.jitter_m = jitter_m
        self.max_accel_ms2 = max_accel_ms2
        self.touch_radius_m = touch_radius_m
        self.lost_reset_sec = lost_reset_sec
        self.switch_after = switch_after
        self.switch_radius_m = switch_radius_m
        self.reset()

    def reset(self) -> None:
        self.pos: np.ndarray | None = None  # metres (or metre-equivalent units)
        self.vel: np.ndarray | None = None
        self.t: float | None = None
        self._challenger: list[tuple[float, np.ndarray, bool]] = []
        self.rejected = 0
        self.at_feet = False  # last accepted ball was at a player's feet
        self.shoes_rejected = getattr(self, "shoes_rejected", 0)

    # -- geometry ----------------------------------------------------------
    def _px_per_m(
        self, players: list[dict[str, Any]], near: tuple[float, float], w: int, h: int
    ) -> float:
        """Pixels per metre near ``near`` from the nearest players' box heights."""
        if not players:
            return max(h / 40.0, 1.0)  # ~40 m visible vertically
        ranked = sorted(
            players,
            key=lambda p: abs((float(p["y"]) + float(p["h"])) * h / 100.0 - near[1]),
        )[:3]
        hp = float(np.median([float(p["h"]) * h / 100.0 for p in ranked]))
        return max(hp / PLAYER_HEIGHT_M, 1.0)

    # -- main --------------------------------------------------------------
    def filter(
        self, detections: list[dict[str, Any]], t: float, w: int, h: int
    ) -> list[dict[str, Any]]:
        """Detections with at most one, motion-consistent, football box."""
        balls = [d for d in detections if _cls(d) == BALL_CLASS]
        others = [d for d in detections if _cls(d) != BALL_CLASS]
        players = [d for d in others if _cls(d) in PLAYER_CLASSES]
        people = [d for d in others if _cls(d) in PEOPLE_CLASSES]
        if self.t is not None and t - self.t > self.lost_reset_sec:
            self.reset()  # lost too long: accept a fresh sighting
        if not balls:
            return others

        cands = []
        for d in balls:
            cx = (float(d["x"]) + float(d["w"]) / 2) * w / 100.0
            cy = (float(d["y"]) + float(d["h"]) / 2) * h / 100.0
            shoe = self._shoe_zone(d, people, w, h)
            if shoe == "reject":
                self.shoes_rejected += 1
                continue  # elongated / oversized box on someone's feet: a shoe
            if self.mapper is not None:
                xy = np.asarray(self.mapper.image_to_pitch([(cx, cy)])[0], dtype=float)
                if not np.all(np.isfinite(xy)):
                    continue
            else:
                ppm = self._px_per_m(players, (cx, cy), w, h)
                xy = np.array([cx / ppm, cy / ppm])
            cands.append((d, xy, (cx, cy), shoe == "suspect"))
        if not cands:
            return others
        # Sightings away from anyone's feet: the only ones that may start the
        # track or take it over.
        clear = [c for c in cands if not c[3]]

        if self.pos is None:
            if not clear:
                # A feet sighting only starts the track once it has been seen
                # steadily (a shoe flickers and hops between players).
                return self._challenge(cands, t, others, players, w, h)
            d, xy, _, _ = max(clear, key=lambda c: float(c[0].get("confidence", 0.0)))
            self._accept(xy, t, at_feet=False)
            return [*others, d]

        dt = max(t - self.t, 1e-3)
        best, best_err = None, math.inf
        for d, xy, px, suspect in cands:
            if suspect:
                # Only as the continuation of a ball already at someone's feet
                # (a dribble), never via the "touched by a player" exception.
                if not self._dribble_continuation(xy, dt):
                    continue
            elif not self._plausible(xy, dt, players, px, w, h):
                continue
            err = self._prediction_error(xy, dt)
            score = (
                err - 2.0 * float(d.get("confidence", 0.0)) + (3.0 if suspect else 0.0)
            )
            if score < best_err:
                best, best_err = (d, xy, suspect), score

        if best is not None:
            self._challenger = []
            self._accept(
                best[1], t, at_feet=best[2] or self._near_player(best[1], players, w, h)
            )
            return [*others, best[0]]

        # Everything rejected. If the rejected sightings keep agreeing with each
        # other, the tracker followed a false ball: switch to the newcomer.
        self.rejected += 1
        return self._challenge(cands, t, others, players, w, h)

    def _challenge(self, cands, t, others, players, w, h):
        """Count a rejected/new sighting towards taking over the track.

        A sighting clear of everyone's feet needs ``switch_after`` agreeing
        samples; a feet sighting needs ``suspect_confirm`` and must stay put
        (move no faster than a running player), so a flickering shoe never wins.
        """
        clear = [c for c in cands if not c[3]]
        pool = clear or cands
        d, xy, _, suspect = max(pool, key=lambda c: float(c[0].get("confidence", 0.0)))
        if self._challenger:
            last_t, last_xy, last_suspect = self._challenger[-1]
            speed = DRIBBLE_SPEED_MS if (suspect or last_suspect) else self.max_speed_ms
            if np.linalg.norm(xy - last_xy) > self.switch_radius_m + speed * (
                t - last_t
            ):
                self._challenger = []
        self._challenger.append((t, xy, suspect))
        needed = self.suspect_confirm if suspect else self.switch_after
        if len(self._challenger) >= needed:
            self._challenger = []
            self.reset()
            self._accept(xy, t, at_feet=suspect or self._near_player(xy, players, w, h))
            return [*others, d]
        return others

    # -- shoe false positives ----------------------------------------------
    @staticmethod
    def _shoe_zone(
        d: dict[str, Any], people: list[dict[str, Any]], w: int, h: int
    ) -> str | None:
        """``"reject"`` (shoe-shaped on someone's feet), ``"suspect"`` (on the feet)
        or ``None`` (clear of everyone's feet)."""
        bx, by = float(d["x"]), float(d["y"])
        bw, bh = float(d["w"]), float(d["h"])
        cx, cy = bx + bw / 2, by + bh / 2
        bw_px, bh_px = bw * w / 100.0, bh * h / 100.0
        zone = None
        for p in people:
            x, y, pw, ph = (float(p[k]) for k in ("x", "y", "w", "h"))
            if pw <= 0 or ph <= 0:
                continue
            if not (
                x - FOOT_ZONE_PAD * pw <= cx <= x + (1 + FOOT_ZONE_PAD) * pw
                and y + FOOT_ZONE_TOP * ph <= cy <= y + 1.08 * ph
            ):
                continue
            ph_px = ph * h / 100.0
            aspect = bw_px / max(bh_px, 1e-6)
            if (
                aspect > SHOE_MAX_ASPECT
                or max(bw_px, bh_px) > SHOE_MAX_SIZE_RATIO * ph_px
            ):
                return "reject"
            zone = "suspect"
        return zone

    def _dribble_continuation(self, xy: np.ndarray, dt: float) -> bool:
        """A feet sighting is only the real ball when it continues the track:

        * the ball was already at someone's feet and moved no faster than a
          running player (dribble), or
        * it lies on the incoming ball's path (a pass being received).

        A shoe somewhere else on the pitch does neither.
        """
        err = self._prediction_error(xy, dt)
        if err <= self.jitter_m + 0.5 * self.max_accel_ms2 * dt * dt:
            return True  # on the ball's path (incoming pass / ball rolling through)
        jump = float(np.linalg.norm(xy - self.pos))
        return self.at_feet and jump <= DRIBBLE_SPEED_MS * dt + 0.5 * self.jitter_m

    def _prediction_error(self, xy: np.ndarray, dt: float) -> float:
        pred = self.pos + (self.vel * dt if self.vel is not None else 0.0)
        return float(np.linalg.norm(xy - pred))

    def _plausible(
        self,
        xy: np.ndarray,
        dt: float,
        players: list[dict[str, Any]],
        px: tuple[float, float],
        w: int,
        h: int,
    ) -> bool:
        jump = float(np.linalg.norm(xy - self.pos))
        if jump > self.max_speed_ms * dt + self.jitter_m:
            return False  # faster than any kick
        if self.vel is None or float(np.linalg.norm(self.vel)) < 2.0:
            return True  # (nearly) still ball: any reachable direction
        # Moving ball: must stay near its constant-velocity path ...
        err = self._prediction_error(xy, dt)
        if err <= self.jitter_m + 0.5 * self.max_accel_ms2 * dt * dt + 0.25 * jump:
            return True
        # ... unless it was touched: a reversal / big turn needs a player close by
        # (to the previous or the new position).
        return self._near_player(xy, players, w, h) or self._near_player(
            self.pos, players, w, h
        )

    def _near_player(
        self, xy: np.ndarray, players: list[dict[str, Any]], w: int, h: int
    ) -> bool:
        for p in players:
            fx = (float(p["x"]) + float(p["w"]) / 2) * w / 100.0
            fy = (float(p["y"]) + float(p["h"])) * h / 100.0
            if self.mapper is not None:
                pxy = np.asarray(self.mapper.image_to_pitch([(fx, fy)])[0], dtype=float)
            else:
                ppm = max(float(p["h"]) * h / 100.0 / PLAYER_HEIGHT_M, 1.0)
                pxy = np.array([fx / ppm, fy / ppm])
            if float(np.linalg.norm(pxy - xy)) <= self.touch_radius_m + 0.5:
                return True
        return False

    def _accept(self, xy: np.ndarray, t: float, at_feet: bool = False) -> None:
        self.at_feet = at_feet
        if self.pos is not None and self.t is not None and t > self.t:
            v = (xy - self.pos) / (t - self.t)
            # Smooth the velocity a little against detection jitter.
            self.vel = v if self.vel is None else 0.6 * v + 0.4 * self.vel
        self.pos, self.t = np.asarray(xy, dtype=float), t
