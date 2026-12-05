"""Passing drill counter (2-player LEFT/RIGHT or 3-player triangle with FAR).

Usage:
    python -m drills.passing_drill --source 0                  # live camera
    python -m drills.passing_drill --source drill.mp4 --players 3 --save out.mp4
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2

DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent / "assets" / "best_5.pt")
PLAYER_CLASSES = (
    "player",
    "player_with_ball",
)  # best_5 also has football / football_goal
LEFT, RIGHT, FAR = "LEFT", "RIGHT", "FAR"
ZONE_COLORS = {LEFT: (255, 140, 30), RIGHT: (40, 60, 235), FAR: (60, 200, 60)}


@dataclass
class DrillConfig:
    model_path: str = DEFAULT_MODEL
    num_players: int = 2  # 2 or 3
    conf: float = 0.3
    debounce_frames: int = 4  # consecutive frames to confirm possession
    # Time to confirm possession; when set it replaces debounce_frames, so a
    # 60 fps phone video and a 25 fps camera behave the same.
    debounce_sec: float | None = 0.2
    # Who has the ball:
    # "merged" - per player, a score from how close the slow ball is to their
    #   feet plus the model's player_with_ball confidence (best_5.pt);
    # "ball"   - only the ball position (label used only when the ball is lost);
    # "label"  - only the model's player_with_ball label.
    possession: str = "merged"
    ball_near_ratio: float = 2.0  # ball within this x the player's box width of them
    ball_max_speed: float = 0.5  # frame widths / s; faster = in flight, nobody has it
    ball_weight: float = 0.8  # merged: share of the score from ball proximity
    possession_min_score: float = 0.3  # merged: weaker best score = nobody
    possession_margin: float = 0.1  # merged: best must beat the next player by this
    # Depth checks: the ball must be at the player's feet, not rolling in front
    # of them nearer the camera (e.g. a LEFT <-> RIGHT pass passing the FAR man).
    ball_max_below_feet: float = (
        0.35  # ball centre at most this x height below the feet
    )
    ball_max_size_ratio: float = (
        0.21  # ball diameter at most this x the player's height
    )
    timeout_sec: float = 3.0  # no possession for this long -> reset
    far_y_ratio: float = 0.65  # FAR if feet (y2) above frame_height * ratio
    far_max_height_ratio: float | None = (
        None  # optional: FAR also needs box_h < ratio * frame_h
    )
    imgsz: int = 640


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2


def normalize_class(name: str) -> str:
    return name.lower().strip().replace(" ", "_")


def debounce_for(cfg: DrillConfig, fps: float, stride: int = 1) -> int:
    """Analysed frames needed to confirm possession (from debounce_sec if set)."""
    if cfg.debounce_sec:
        return max(1, round(cfg.debounce_sec * fps / max(1, stride)))
    return cfg.debounce_frames


def classify_zone(box, frame_w: int, frame_h: int, cfg: DrillConfig) -> str:
    x1, y1, x2, y2 = box
    if (
        cfg.num_players == 3
        and y2 < cfg.far_y_ratio * frame_h
        and (
            cfg.far_max_height_ratio is None
            or (y2 - y1) < cfg.far_max_height_ratio * frame_h
        )
    ):
        return FAR
    return LEFT if (x1 + x2) / 2 < frame_w / 2 else RIGHT


class TriangleZones:
    """3-player drill roles from where the players stand, not from a line.

    LEFT and RIGHT are the outer players and FAR is the one in the middle
    (further from the camera). When all three are visible they are simply
    ordered left to right; each role's x position is remembered (smoothed), so
    when someone is hidden or missed the rest keep their roles by nearest spot.
    """

    ROLES = (LEFT, FAR, RIGHT)

    def __init__(self, smoothing: float = 0.15):
        self.anchors: dict[str, float] = {}
        self.smoothing = smoothing

    @staticmethod
    def _cx(d: Detection) -> float:
        return (d.box[0] + d.box[2]) / 2

    def _people(self, dets: list[Detection]) -> list[list[Detection]]:
        """Groups overlapping boxes of the same person (player + player_with_ball)."""
        groups: list[list[Detection]] = []
        for d in sorted(dets, key=lambda d: -d.conf):
            w = d.box[2] - d.box[0]
            for g in groups:
                if abs(self._cx(g[0]) - self._cx(d)) < 0.6 * max(
                    w, g[0].box[2] - g[0].box[0]
                ):
                    g.append(d)
                    break
            else:
                groups.append([d])
        return groups

    def assign(self, dets: list[Detection], frame_w: int) -> dict[int, str]:
        """``id(det) -> role`` for every detection."""
        people = self._people(dets)
        roles: dict[int, str] = {}
        if len(people) >= 3:
            main = sorted(people[:3], key=lambda g: self._cx(g[0]))  # 3 most confident
            for role, g in zip(self.ROLES, main, strict=True):
                x = self._cx(g[0])
                old = self.anchors.get(role)
                self.anchors[role] = (
                    x if old is None else old + self.smoothing * (x - old)
                )
                for d in g:
                    roles[id(d)] = role
            people = people[3:]
        for g in people:
            x = self._cx(g[0])
            if len(self.anchors) == 3:
                role = min(self.anchors, key=lambda r: abs(self.anchors[r] - x))
            else:  # not seen all three yet: thirds of the frame
                role = (
                    LEFT if x < frame_w / 3 else RIGHT if x > 2 * frame_w / 3 else FAR
                )
            for d in g:
                roles[id(d)] = role
        return roles


def assign_zones(
    dets: list[Detection],
    frame_w: int,
    frame_h: int,
    cfg: DrillConfig,
    tri: TriangleZones | None = None,
) -> dict[int, str]:
    """``id(det) -> zone``: by player order for 3 players, centre line for 2."""
    if cfg.num_players == 3 and tri is not None:
        return tri.assign(dets, frame_w)
    return {id(d): classify_zone(d.box, frame_w, frame_h, cfg) for d in dets}


class BallPossession:
    """Possessor from the ball position (see ``DrillConfig.possession``).

    A ball rolling past a player (e.g. right in front of the middle player on a
    LEFT <-> RIGHT pass) is moving fast, so it is not given to anyone.
    """

    SPEED_WINDOW = 0.15  # seconds of ball history used for its speed

    def __init__(self, cfg: DrillConfig):
        self.cfg = cfg
        self.hist: list[tuple[float, tuple[float, float]]] = []

    def __call__(
        self,
        dets: list[Detection],
        zones: dict[int, str],
        ball: tuple[float, float] | None,
        t: float,
        frame_w: int,
    ) -> Detection | None:
        if self.cfg.possession == "label":
            return pick_possessor(dets)
        if self.cfg.possession == "merged":
            return self._merged(dets, zones, ball, t, frame_w)
        if ball is None:
            carriers = [d for d in dets if d.cls == "player_with_ball"]
            if carriers and len({zones.get(id(d)) for d in carriers}) == 1:
                return max(carriers, key=lambda d: d.conf)
            return None
        self.hist.append((t, ball))
        self.hist = [h for h in self.hist if t - h[0] <= self.SPEED_WINDOW]
        t0, b0 = self.hist[0]
        if t > t0:
            speed = math.hypot(ball[0] - b0[0], ball[1] - b0[1]) / frame_w / (t - t0)
            if speed > self.cfg.ball_max_speed:
                return None
        best, best_d = None, None
        for d in dets:
            x1, y1, x2, y2 = d.box
            bw = x2 - x1
            dx = max(x1 - ball[0], 0.0, ball[0] - x2)
            dy = max((y1 + y2) / 2 - ball[1], 0.0, ball[1] - y2 - bw)
            dist = math.hypot(dx, dy)
            if not ball_at_feet_depth(d, ball, self.cfg):
                continue
            if dist < bw * self.cfg.ball_near_ratio and (
                best_d is None or dist < best_d
            ):
                best, best_d = d, dist
        return best

    def _ball_fast(
        self, ball: tuple[float, float] | None, t: float, frame_w: int
    ) -> bool:
        if ball is None:
            return False
        self.hist.append((t, ball))
        self.hist = [h for h in self.hist if t - h[0] <= self.SPEED_WINDOW]
        t0, b0 = self.hist[0]
        if t <= t0:
            return False
        speed = math.hypot(ball[0] - b0[0], ball[1] - b0[1]) / frame_w / (t - t0)
        return speed > self.cfg.ball_max_speed

    def _merged(
        self,
        dets: list[Detection],
        zones: dict[int, str],
        ball: tuple[float, float] | None,
        t: float,
        frame_w: int,
    ) -> Detection | None:
        """Ball position and the possession model's label, combined per player."""
        if self._ball_fast(ball, t, frame_w):
            return None  # in flight: nobody has it
        cfg = self.cfg
        best: dict[str, tuple[float, Detection]] = {}  # per role (merges duplicates)
        for d in dets:
            label = d.conf if d.cls == "player_with_ball" else 0.0
            prox = (
                _proximity(d, ball, cfg.ball_near_ratio)
                if ball is not None and ball_at_feet_depth(d, ball, cfg)
                else 0.0
            )
            if ball is not None and prox <= 0:
                continue  # ball visible but not at this player's feet
            # Ball unseen: the possession model's label decides on its own.
            score = (
                label
                if ball is None
                else cfg.ball_weight * prox + (1 - cfg.ball_weight) * label
            )
            role = zones.get(id(d), str(id(d)))
            if role not in best or score > best[role][0]:
                best[role] = (score, d)
        if not best:
            return None
        ranked = sorted(best.values(), key=lambda sd: -sd[0])
        top_score, top = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
        if (
            top_score < cfg.possession_min_score
            or top_score - runner_up < cfg.possession_margin
        ):
            return None  # nobody clearly has it
        return top


def _proximity(d: Detection, ball: tuple[float, float], near_ratio: float) -> float:
    """1 with the ball at the player's feet, falling to 0 at near_ratio x box width."""
    x1, y1, x2, y2 = d.box
    bw = max(1.0, x2 - x1)
    dx = max(x1 - ball[0], 0.0, ball[0] - x2)
    dy = max((y1 + y2) / 2 - ball[1], 0.0, ball[1] - y2 - bw)
    return max(0.0, 1 - math.hypot(dx, dy) / (bw * near_ratio))


def pick_possessor(dets: list[Detection]) -> Detection | None:
    """Highest-confidence player_with_ball (handles duplicate detections)."""
    carriers = [d for d in dets if d.cls == "player_with_ball"]
    return max(carriers, key=lambda d: d.conf) if carriers else None


@dataclass
class PassEvent:
    number: int
    src: str
    dst: str
    timestamp: float
    travel_sec: float | None
    hold_sec: float | None = None  # how long the passer kept the ball before passing

    @property
    def direction(self) -> str:
        return f"{self.src} -> {self.dst}"


@dataclass
class PassStateMachine:
    debounce_frames: int = 4
    timeout_sec: float = 3.0
    last_possessor: str | None = None
    candidate: str | None = None
    streak: int = 0
    candidate_start_t: float | None = None
    last_seen_t: float | None = None  # last frame the confirmed possessor had the ball
    held_since_t: float | None = None  # when the current possessor got the ball
    passes: list[PassEvent] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    breakdowns: list[float] = field(default_factory=list)  # times the drill broke down

    def update(self, zone: str | None, t: float) -> PassEvent | None:
        if zone is None:
            self.candidate, self.streak = None, 0
            if self.last_seen_t is not None and t - self.last_seen_t > self.timeout_sec:
                # dropped / out of bounds: the rally ends here
                self.breakdowns.append(round(self.last_seen_t, 3))
                self.last_possessor, self.last_seen_t, self.held_since_t = (
                    None,
                    None,
                    None,
                )
            return None

        if zone == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak, self.candidate_start_t = zone, 1, t

        if zone == self.last_possessor:
            self.last_seen_t = t
            return None
        if self.streak < self.debounce_frames:
            return None

        event = None
        if self.last_possessor is not None:
            travel = (
                self.candidate_start_t - self.last_seen_t
                if self.last_seen_t is not None
                else None
            )
            hold = (
                self.last_seen_t - self.held_since_t
                if self.last_seen_t is not None and self.held_since_t is not None
                else None
            )
            event = PassEvent(
                len(self.passes) + 1, self.last_possessor, zone, t, travel, hold
            )
            self.passes.append(event)
            self.counts[event.direction] += 1
        self.last_possessor, self.last_seen_t, self.held_since_t = zone, t, t
        return event


BALL_CLASSES = ("football", "ball")
BALL_MIN_CONF = 0.15  # the ball is small, so it is kept at a lower confidence


class BallPos(tuple):
    """Ball centre ``(x, y)`` that also carries its on-screen diameter ``size``."""

    size: float | None

    def __new__(cls, x: float, y: float, size: float | None = None):
        obj = super().__new__(cls, (x, y))
        obj.size = size
        return obj

    def __reduce__(self):
        return (BallPos, (self[0], self[1], self.size))


def pick_ball(dets: list[Detection]) -> BallPos | None:
    """Centre (and size) of the most confident ball detection."""
    balls = [d for d in dets if d.cls in BALL_CLASSES and d.conf >= BALL_MIN_CONF]
    if not balls:
        return None
    x1, y1, x2, y2 = max(balls, key=lambda d: d.conf).box
    return BallPos((x1 + x2) / 2, (y1 + y2) / 2, ((x2 - x1) + (y2 - y1)) / 2)


def ball_at_feet_depth(
    d: Detection, ball: tuple[float, float], cfg: DrillConfig
) -> bool:
    """False when the ball is clearly nearer the camera than this player.

    A ball at someone's feet sits on their ground line and looks about as big as
    their scale allows; one rolling in front of them is lower in the frame and
    bigger relative to them.
    """
    _x1, y1, _x2, y2 = d.box
    height = max(1.0, y2 - y1)
    if (ball[1] - y2) / height > cfg.ball_max_below_feet:
        return False
    size = getattr(ball, "size", None)
    return not (size and size / height > cfg.ball_max_size_ratio)


def run_inference_all(
    model, frame, cfg: DrillConfig
) -> tuple[list[Detection], tuple[float, float] | None]:
    """Players (at ``cfg.conf``) and the ball position from one model pass."""
    res = model(
        frame, imgsz=cfg.imgsz, conf=min(cfg.conf, BALL_MIN_CONF), verbose=False
    )[0]
    if res.boxes is None:
        return [], None
    names = model.names
    dets = [
        Detection(normalize_class(names[int(c)]), float(s), tuple(map(float, b)))
        for b, s, c in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
            strict=False,
        )
    ]
    players = [d for d in dets if d.cls in PLAYER_CLASSES and d.conf >= cfg.conf]
    return players, pick_ball(dets)


def run_inference(model, frame, cfg: DrillConfig) -> list[Detection]:
    res = model(frame, imgsz=cfg.imgsz, conf=cfg.conf, verbose=False)[0]
    if res.boxes is None:
        return []
    names = model.names
    dets = [
        Detection(normalize_class(names[int(c)]), float(s), tuple(map(float, b)))
        for b, s, c in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
            strict=False,
        )
    ]
    return [d for d in dets if d.cls in PLAYER_CLASSES]


def draw_overlay(
    frame,
    dets,
    possessor,
    sm: PassStateMachine,
    cfg: DrillConfig,
    zones: dict[int, str] | None = None,
) -> None:
    h, w = frame.shape[:2]
    if cfg.num_players == 2:  # 3 players: roles come from positions, no line
        cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1, cv2.LINE_AA)
    if zones is None:
        zones = assign_zones(dets, w, h, cfg)

    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        zone = zones.get(id(d)) or classify_zone(d.box, w, h, cfg)
        color = ZONE_COLORS[zone] if d.cls == "player_with_ball" else (180, 180, 180)
        thick = 3 if d is possessor else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        cv2.putText(
            frame,
            f"{zone} {d.cls} {d.conf:.2f}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    last = sm.passes[-1] if sm.passes else None
    lines = [
        f"Possessor: {sm.last_possessor or '-'}",
        f"Passes: {len(sm.passes)}",
        f"Last: {last.direction if last else '-'}"
        + (
            f" ({last.travel_sec:.2f}s)" if last and last.travel_sec is not None else ""
        ),
    ] + [f"{k}: {v}" for k, v in sorted(sm.counts.items())]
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


def run(
    source: str,
    cfg: DrillConfig,
    save: str | None = None,
    log: str | None = None,
    show: bool = True,
):
    from ultralytics import YOLO

    model = YOLO(cfg.model_path)
    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer, logf, log_writer = None, None, None
    if log:
        logf = open(log, "w", newline="", encoding="utf-8")  # noqa: SIM115
        log_writer = csv.writer(logf)
        log_writer.writerow(["pass", "direction", "timestamp_s", "travel_s"])

    sm = PassStateMachine(debounce_for(cfg, fps), cfg.timeout_sec)
    tri = TriangleZones()
    holder = BallPossession(cfg)
    start, idx = time.monotonic(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - start if is_camera else idx / fps
            idx += 1
            h, w = frame.shape[:2]
            dets, ball = run_inference_all(model, frame, cfg)
            zones = assign_zones(dets, w, h, cfg, tri)
            possessor = holder(dets, zones, ball, t, w)
            zone = zones[id(possessor)] if possessor else None
            event = sm.update(zone, t)
            if event:
                travel = (
                    f"{event.travel_sec:.2f}s" if event.travel_sec is not None else "-"
                )
                print(
                    f"[{t:7.2f}s] Pass #{event.number}: {event.direction} (travel {travel})"
                )
                if log_writer:
                    log_writer.writerow(
                        [
                            event.number,
                            event.direction,
                            round(t, 3),
                            None
                            if event.travel_sec is None
                            else round(event.travel_sec, 3),
                        ]
                    )
            draw_overlay(frame, dets, possessor, sm, cfg, zones)
            if save:
                if writer is None:
                    writer = cv2.VideoWriter(
                        save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                    )
                writer.write(frame)
            if show:
                cv2.imshow("Passing drill", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if logf:
            logf.close()
        if show:
            cv2.destroyAllWindows()
    print(f"Total passes: {len(sm.passes)} {dict(sm.counts)}")
    return sm


def main():
    p = argparse.ArgumentParser(description="YOLO passing drill counter")
    p.add_argument(
        "--source", default="0", help="camera index (e.g. 0) or video file path"
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--players", type=int, choices=(2, 3), default=2)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument(
        "--debounce", type=int, default=4, help="frames (used with --debounce-sec 0)"
    )
    p.add_argument(
        "--debounce-sec", type=float, default=0.4, help="seconds; 0 = use --debounce"
    )
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument(
        "--far-y", type=float, default=0.65, help="FAR line as fraction of frame height"
    )
    p.add_argument(
        "--far-max-h",
        type=float,
        default=None,
        help="optional max box height ratio for FAR",
    )
    p.add_argument("--save", help="write annotated video (mp4)")
    p.add_argument("--log", help="write passes CSV")
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()
    cfg = DrillConfig(
        a.model, a.players, a.conf, a.debounce, a.timeout, a.far_y, a.far_max_h
    )
    cfg.debounce_sec = a.debounce_sec or None
    run(a.source, cfg, a.save, a.log, show=not a.no_show)


if __name__ == "__main__":
    main()
