"""Passing drill counter (2-player LEFT/RIGHT or 3-player triangle with FAR).

Usage:
    python -m drills.passing_drill --source 0                  # live camera
    python -m drills.passing_drill --source drill.mp4 --players 3 --save out.mp4
"""

from __future__ import annotations

import argparse
import csv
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
                self.last_possessor, self.last_seen_t, self.held_since_t = None, None, None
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
    frame, dets, possessor, sm: PassStateMachine, cfg: DrillConfig
) -> None:
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1, cv2.LINE_AA)
    if cfg.num_players == 3:
        fy = int(cfg.far_y_ratio * h)
        cv2.line(frame, (0, fy), (w, fy), (60, 200, 60), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "FAR_Y_THRESHOLD",
            (10, fy - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (60, 200, 60),
            1,
        )

    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        zone = classify_zone(d.box, w, h, cfg)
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

    sm = PassStateMachine(cfg.debounce_frames, cfg.timeout_sec)
    start, idx = time.monotonic(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - start if is_camera else idx / fps
            idx += 1
            h, w = frame.shape[:2]
            dets = run_inference(model, frame, cfg)
            possessor = pick_possessor(dets)
            zone = classify_zone(possessor.box, w, h, cfg) if possessor else None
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
            draw_overlay(frame, dets, possessor, sm, cfg)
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
    p.add_argument("--debounce", type=int, default=4)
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
    run(a.source, cfg, a.save, a.log, show=not a.no_show)


if __name__ == "__main__":
    main()
