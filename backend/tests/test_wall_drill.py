"""Wall-pass drill (synthetic tracks and a synthetic clip only)."""

from types import SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np

from app.services.drill_jobs import process_wall_video, start_drill_job
from drills.passing_drill import Detection
from drills.wall_drill import WallDrillConfig, WallPassCounter, wall_report

PLAYER = Detection(
    "player", 0.9, (380, 100, 420, 300)
)  # 200 px tall, feet at (400, 300)
FPS = 30


def _ball_path(segments):
    """[(seconds, (x, y) or None)] -> per-frame ball positions."""
    out = []
    for secs, pos in segments:
        out += [pos] * round(secs * FPS)
    return out


AT = (410, 295)  # at the feet
WALL = (700, 280)  # 1.5 player heights away, to the right


def _run(path, cfg=None):
    c = WallPassCounter(cfg or WallDrillConfig(), FPS)
    for i, b in enumerate(path):
        c.update(PLAYER, b, i / FPS)
    c.finish(len(path) / FPS)
    return c


def test_counts_reps_side_and_return_time():
    path = _ball_path([(1.0, AT), (0.8, WALL), (1.0, AT), (0.6, WALL), (1.0, AT)])
    c = _run(path)
    assert len(c.reps) == 2 and not c.misses
    r = c.reps[0]
    assert abs(r.return_sec - 0.8) < 0.05  # left at 1.0 s, back at 1.8 s
    assert abs(r.hold_sec - 1.0) < 0.05 and r.wall_side == "right"
    assert c.best_streak == 2


def test_flicker_is_ignored_and_lost_ball_is_a_miss():
    blip = _ball_path([(1.0, AT), (0.05, WALL), (1.0, AT)])  # 1-2 bad frames
    assert len(_run(blip).reps) == 0
    lost = _ball_path(
        [(1.0, AT), (0.5, WALL), (5.0, None), (1.0, AT), (0.7, WALL), (1.0, AT)]
    )
    c = _run(lost)
    assert len(c.misses) == 1 and len(c.reps) == 1
    assert c.best_streak == 1


def test_report_and_rating():
    path = _ball_path([(0.5, AT)] + [(0.9, WALL), (0.5, AT)] * 6)
    c = _run(path)
    reps = [r.to_dict() for r in c.reps]
    rep = wall_report(reps, c.misses, len(path) / FPS, c.best_streak)
    assert rep["reps"] == 6 and rep["success_pct"] == 100.0
    assert rep["wall_sides"] == {"right": 6}
    assert rep["tempo"]["consistency_score"] >= 90
    assert 0 <= rep["rating"]["rating"] <= 10
    assert set(rep["rating"]["parts"]) == {
        "accuracy",
        "return_speed",
        "first_touch",
        "rhythm",
    }
    empty = wall_report([], [], 10.0, 0)
    assert empty["reps"] == 0 and empty["success_pct"] is None


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class BallModel:
    names: ClassVar[dict[int, str]] = {0: "football", 2: "player"}

    def __init__(self, balls):
        self.balls, self.i = balls, 0

    def __call__(self, *a, **k):
        b = self.balls[self.i] if self.i < len(self.balls) else None
        self.i += 1
        boxes = [[380, 100, 420, 300]]
        conf, cls = [0.9], [2]
        if b is not None:
            boxes.append([b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6])
            conf.append(0.8)
            cls.append(0)
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(xyxy=_T(boxes), conf=_T(conf), cls=_T(cls))
            )
        ]


def test_wall_job_end_to_end_and_cache(tmp_path):
    balls = _ball_path([(0.7, AT), (0.8, WALL), (0.7, AT), (0.8, WALL), (0.7, AT)])
    video = tmp_path / "wall.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (800, 400))
    for _ in balls:
        vw.write(np.zeros((400, 800, 3), np.uint8))
    vw.release()
    loads = []

    def loader(_p):
        loads.append(1)
        return BallModel(balls)

    def run():
        return start_drill_job(
            video,
            tmp_path / "drills",
            "/api/videos/drills",
            WallDrillConfig(),
            model_loader=loader,
            run_async=False,
            process_fn=process_wall_video,
        )

    job = run()
    assert job["status"] == "completed", job["error"]
    s = job["summary"]
    assert s["drill"] == "wall" and s["total_reps"] == 2
    assert s["wall_report"]["reps"] == 2
    assert (tmp_path / "drills" / job["job_id"] / "drill_heatmap_ball.png").exists()
    again = run()
    assert again["from_cache"] and len(loads) == 1
    assert process_wall_video  # imported for the API
