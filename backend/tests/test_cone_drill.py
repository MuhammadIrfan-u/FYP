"""Cone drills: colour cone detection and the three counters (synthetic only)."""

import math

import cv2
import numpy as np

from drills.cone_drill import (
    Cone,
    ConeCircuitConfig,
    ConeCircuitCounter,
    ConeShuttleConfig,
    ConeTargetConfig,
    ConeTargetCounter,
    RoundaboutConfig,
    RoundaboutCounter,
    circuit_report,
    detect_cone,
    detect_cones,
    relocate_cones,
    target_report,
)
from drills.passing_drill import Detection

FPS = 30
H = 100  # player height in px
CONE = Cone((395, 280, 415, 300), "orange")  # base at (405, 300)


def _frame_with_cone():
    f = np.full((480, 800, 3), (40, 120, 40), np.uint8)  # grass
    tri = np.array([[400, 250], [380, 300], [420, 300]], np.int32)
    cv2.fillPoly(f, [tri], (0, 140, 255))  # orange cone (BGR)
    cv2.rectangle(f, (600, 100), (640, 140), (0, 140, 255), -1)  # orange shirt...
    return f


def test_detects_cone_and_ignores_shirt_inside_a_person():
    frames = [_frame_with_cone() for _ in range(4)]
    people = [[(590, 60, 650, 300)]] * 4
    cone = detect_cone(frames, people)
    assert cone is not None and cone.colour == "orange"
    x1, y1, x2, y2 = cone.box
    assert (
        375 <= x1 <= 385 and 245 <= y1 <= 255 and 415 <= x2 <= 425 and 295 <= y2 <= 305
    )
    assert detect_cone([np.full((480, 800, 3), (40, 120, 40), np.uint8)]) is None


def _player_at(x, y):
    return Detection("player", 0.9, (x - 15, y - H, x + 15, y))


def _circuit_path(laps, circle=True):
    """Start at (105, 300) -> cone (405, 300) -> circle -> back, `laps` times."""
    pts = [(105, 300)] * 15
    for _ in range(laps):
        pts += [(105 + 300 * i / 30, 300) for i in range(31)]  # run out
        if circle:
            for i in range(40):  # circle at 0.6 heights around the cone base
                a = math.pi + 2 * math.pi * i / 40
                pts.append((405 + 60 * math.cos(a), 300 + 60 * math.sin(a)))
        pts += [(405 - 300 * i / 30, 300) for i in range(31)]  # run back
        pts += [(105, 300)] * 10
    return pts


def _run_circuit(cfg, pts):
    c = ConeCircuitCounter(cfg, CONE)
    for i, p in enumerate(pts):
        c.update(_player_at(*p), None, i / FPS)
    return c


def test_circuit_counts_8_laps_with_circles():
    c = _run_circuit(ConeCircuitConfig(circle_deg=270), _circuit_path(8))
    assert len(c.laps) == 8 and not c.incomplete
    lap = c.laps[0].to_dict()
    assert lap["circle_deg"] >= 300 and lap["direction"] in (
        "clockwise",
        "anticlockwise",
    )
    assert 2.5 < lap["lap_sec"] < 4.5
    rep = circuit_report([x.to_dict() for x in c.laps], c.incomplete, 8, 30.0)
    assert rep["completed_target"] and rep["laps"] == 8
    assert 0 <= rep["rating"]["rating"] <= 10


def test_circling_variant_rejects_laps_without_a_circle_default_counts_them():
    pts = _circuit_path(3, circle=False)
    c = _run_circuit(ConeCircuitConfig(circle_deg=270), pts)
    assert len(c.laps) == 0 and len(c.incomplete) == 3
    s = _run_circuit(ConeShuttleConfig(), pts)
    assert len(s.laps) == 3
    run = _run_circuit(ConeCircuitConfig(), pts)  # default: run to the cone and back
    assert len(run.laps) == 3 and run.laps[0].direction == "none"
    rep = circuit_report([x.to_dict() for x in s.laps], s.incomplete, 8, 20.0)
    assert rep["laps"] == 3 and not rep["completed_target"]


def test_pass_at_cone_hits_and_misses():
    player = _player_at(105, 300)
    c = ConeTargetCounter(ConeTargetConfig(), CONE)
    t = 0.0

    def step(ball):
        nonlocal t
        c.update(player, ball, t)
        t += 1 / FPS

    def kick(end):
        for _ in range(10):
            step((110, 295))  # at the feet
        for i in range(1, 31):  # ball travels from the feet to `end`
            step((110 + (end[0] - 110) * i / 30, 295 + (end[1] - 295) * i / 30))
        for _ in range(100):
            step(None)  # ball gone (fetched off camera)

    kick((405, 295))  # straight at the cone
    kick((405, 180))  # well wide
    kick((405, 292))
    assert [p.hit for p in c.passes] == [True, False, True]
    miss = c.passes[1].to_dict()
    assert miss["miss_m"] > 1.0 and miss["side"] in ("left", "right")
    rep = target_report([p.to_dict() for p in c.passes], 15.0)
    assert rep["hits"] == 2 and rep["accuracy_pct"] == 66.7 and rep["best_streak"] == 1


def test_cone_job_end_to_end(tmp_path):
    from types import SimpleNamespace
    from typing import ClassVar

    from app.services.drill_jobs import process_cone_video, start_drill_job
    from tests.test_wall_drill import _T

    pts = _circuit_path(2)

    class Model:
        names: ClassVar[dict[int, str]] = {0: "football", 2: "player"}

        def __init__(self):
            self.i = 0

        def __call__(self, frame, *a, **k):
            if frame.shape[:2] != (
                480,
                800,
            ):  # a tile: the full-frame pass has the player
                return [
                    SimpleNamespace(
                        boxes=SimpleNamespace(
                            xyxy=_T(np.zeros((0, 4))), conf=_T([]), cls=_T([])
                        )
                    )
                ]
            x, y = pts[min(max(self.i, 0), len(pts) - 1)]
            self.i += 1
            box = [[x - 15, y - H, x + 15, y]]
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(xyxy=_T(box), conf=_T([0.9]), cls=_T([2]))
                )
            ]

    video = tmp_path / "cone.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (800, 480))
    for _ in pts:
        vw.write(_frame_with_cone())
    vw.release()
    model = Model()

    from app.services.drill_jobs import CONE_SCAN_FRAMES, CONE_SCAN_SEC

    span = int(FPS * CONE_SCAN_SEC)
    scans = len(range(0, span, max(1, span // CONE_SCAN_FRAMES)))

    def loader(_p):
        model.i = -scans  # the cone scan runs first
        return model

    job = start_drill_job(
        video,
        tmp_path / "drills",
        "/api/videos/drills",
        ConeCircuitConfig(target_laps=2),
        model_loader=loader,
        run_async=False,
        process_fn=process_cone_video,
    )
    assert job["status"] == "completed", job["error"]
    s = job["summary"]
    assert s["drill"] == "cone_circuit" and s["cone"]["colour"] == "orange"
    assert s["total_reps"] == 2 and s["cone_report"]["completed_target"]


def test_detects_two_cones_left_to_right():
    f = np.full((480, 800, 3), (40, 120, 40), np.uint8)
    for x in (250, 550):
        tri = np.array([[x, 250], [x - 20, 300], [x + 20, 300]], np.int32)
        cv2.fillPoly(f, [tri], (0, 140, 255))
    cones = detect_cones([f] * 4, n=2)
    assert len(cones) == 2
    assert cones[0].base[0] < 300 and cones[1].base[0] > 500


def test_roundabout_counts_figure_of_eight_laps():
    left, right = (
        Cone((240, 280, 260, 300), "orange"),
        Cone((540, 280, 560, 300), "orange"),
    )
    c = RoundaboutCounter(RoundaboutConfig(target_laps=3), [left, right])
    t = 0.0
    # Figure of 8: centre x 400, the loops reach x = 180 and x = 620.
    for _ in range(3):
        for i in range(120):  # 4 s per lap
            a = 2 * math.pi * i / 120
            x, y = 400 + 220 * math.sin(a), 300 + 40 * math.sin(2 * a)
            c.update(Detection("player", 0.9, (x - 15, y - H, x + 15, y)), (x, y), t)
            t += 1 / FPS
    # The first lap starts after the first cone is gone round, so 2 full laps.
    assert len(c.laps) == 2
    assert all(3.5 < lap.to_dict()["lap_sec"] < 4.5 for lap in c.laps)
    # Running back and forth between the cones (never round the outside) = no laps.
    c2 = RoundaboutCounter(RoundaboutConfig(), [left, right])
    for i in range(300):
        x = 400 + 120 * math.sin(i / 10)
        c2.update(Detection("player", 0.9, (x - 15, 200, x + 15, 300)), None, i / FPS)
    assert c2.laps == []


def test_cone_is_followed_when_it_moves_and_kept_when_hidden():
    def frame(x):
        f = np.full((480, 800, 3), (40, 120, 40), np.uint8)
        tri = np.array([[x, 250], [x - 20, 300], [x + 20, 300]], np.int32)
        cv2.fillPoly(f, [tri], (0, 140, 255))
        return f

    cone = detect_cones([frame(400)], n=1)[0]
    for _ in range(6):  # kicked 40 px to the right
        relocate_cones(frame(440), [cone])
    assert abs(cone.base[0] - 440) < 3
    before = cone.box
    assert (
        relocate_cones(frame(440), [cone], [(400, 200, 480, 320)]) == 0
    )  # player on it
    assert cone.box == before
    assert relocate_cones(frame(700), [cone]) == 0  # far blob: another object
