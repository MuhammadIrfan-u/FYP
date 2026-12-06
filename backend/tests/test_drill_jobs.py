import json
from types import SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np

from app.services.drill_jobs import process_drill_video, start_drill_job
from drills.passing_drill import DrillConfig

W, H, FPS = 320, 240, 30.0


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class ScriptedModel:
    """Returns one 'player with ball' box per frame following a script."""

    names: ClassVar[dict[int, str]] = {
        0: "football",
        1: "football goal",
        2: "player",
        3: "player with ball",
    }

    def __init__(self, script):
        self.script, self.i = script, 0

    def __call__(self, *a, **k):
        x = self.script[self.i] if self.i < len(self.script) else None
        self.i += 1
        if x is None:
            boxes = SimpleNamespace(xyxy=_T(np.zeros((0, 4))), conf=_T([]), cls=_T([]))
        else:
            boxes = SimpleNamespace(
                xyxy=_T([[x - 10, 150, x + 10, 230]]), conf=_T([0.9]), cls=_T([3])
            )
        return [SimpleNamespace(boxes=boxes)]


def _make_video(path, n):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for _ in range(n):
        vw.write(np.zeros((H, W, 3), np.uint8))
    vw.release()


def test_process_drill_video_counts_and_writes_logs(tmp_path):
    script = [40] * 10 + [None] * 10 + [280] * 10 + [None] * 10 + [40] * 10
    video = tmp_path / "drill.mp4"
    _make_video(video, len(script))
    out = tmp_path / "out"
    summary = process_drill_video(
        video,
        out,
        DrillConfig(debounce_sec=None),
        ScriptedModel(script),
        write_video=False,
    )
    assert summary["total_passes"] == 2
    assert summary["counts"] == {"LEFT -> RIGHT": 1, "RIGHT -> LEFT": 1}
    assert summary["avg_travel_sec"] is not None
    assert (out / "drill_passes.csv").read_text().count("\n") == 3
    assert json.loads((out / "drill_summary.json").read_text())["total_passes"] == 2


def test_start_drill_job_sync_reports_urls(tmp_path):
    script = [40] * 8 + [280] * 8
    video = tmp_path / "d.mp4"
    _make_video(video, len(script))
    job = start_drill_job(
        video,
        tmp_path / "drills",
        "/api/videos/drills",
        DrillConfig(debounce_sec=None),
        model_loader=lambda _p: ScriptedModel(script),
        run_async=False,
    )
    assert job["status"] == "completed", job["error"]
    assert job["summary"]["total_passes"] == 1
    assert job["video_url"].endswith("/drill_annotated.mp4")
    assert (tmp_path / "drills" / job["job_id"] / "drill_annotated.mp4").exists()


def test_rerun_of_same_drill_comes_from_cache(tmp_path):
    script = [40] * 8 + [280] * 8
    video = tmp_path / "d.mp4"
    _make_video(video, len(script))
    root = tmp_path / "drills"
    loads = []

    def loader(_p):
        loads.append(1)
        return ScriptedModel(script)

    def run(path, cfg):
        return start_drill_job(
            path, root, "/api/videos/drills", cfg, model_loader=loader, run_async=False
        )

    cfg = DrillConfig(num_players=3, debounce_sec=None)
    first = run(video, cfg)
    assert first["status"] == "completed" and not first["from_cache"]

    copy = tmp_path / "reuploaded_copy.mp4"  # the page re-uploads under a new name
    copy.write_bytes(video.read_bytes())
    again = run(copy, cfg)
    assert again["from_cache"] and again["job_id"] == first["job_id"]
    assert again["summary"] == first["summary"]
    assert len(loads) == 1  # the model never ran the second time

    changed = run(video, DrillConfig(num_players=3, debounce_sec=None, far_y_ratio=0.7))
    assert not changed["from_cache"] and len(loads) == 2  # new setting -> new run
