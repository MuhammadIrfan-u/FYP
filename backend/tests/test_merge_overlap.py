"""Overlapping side-by-side merge (Camera 2 dragged over Camera 1), synthetic clips."""

import cv2
import numpy as np
import pytest

from app.services import video_sync as vs

W, H, FPS = 320, 120, 10


def _clip(path, bgr):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        pytest.skip("No mp4v encoder available")
    frame = np.zeros((H, W, 3), np.uint8)
    frame[:] = bgr
    for _ in range(FPS):  # 1 s
        vw.write(frame)
    vw.release()
    return path


@pytest.fixture
def clips(tmp_path):
    return _clip(tmp_path / "a.mp4", (0, 0, 220)), _clip(tmp_path / "b.mp4", (220, 0, 0))


def test_plan_without_overlap_is_plain_side_by_side(clips):
    plan = vs.build_merge_plan(*clips, target_height=H)
    assert plan["overlap_px"] == 0 and plan["output_width"] == 2 * W
    assert vs._join_panes(plan) == ["[v0][v1]hstack=inputs=2[vout]"]


def test_plan_overlap_kept_once_with_seam_in_middle(clips):
    plan = vs.build_merge_plan(*clips, target_height=H, overlap_ratio=0.25)
    assert plan["overlap_px"] == 80
    assert plan["crop_right_a"] == 40 and plan["crop_left_b"] == 40
    assert plan["output_width"] == 2 * W - 80
    filters = vs._join_panes(plan)
    assert "[v0]crop=280:120:0:0[v0c]" in filters
    assert "[v1]crop=280:120:40:0[v1c]" in filters
    assert filters[-1] == "[v0c][v1c]hstack=inputs=2[vout]"


def test_plan_vertical_offset_uses_overlay_and_is_clamped(clips):
    plan = vs.build_merge_plan(
        *clips, target_height=H, overlap_ratio=0.25, offset_y_ratio=0.1
    )
    assert plan["offset_y_px"] == 12
    assert any("overlay=x=280:y=12" in f for f in vs._join_panes(plan))
    huge = vs.build_merge_plan(*clips, target_height=H, overlap_ratio=5.0)
    assert huge["overlap_px"] <= W - 120  # never crops a pane away


def test_merged_video_has_overlap_removed(clips, tmp_path):
    out = tmp_path / "merged.mp4"
    res = vs.merge_side_by_side_video(
        *clips, out, target_height=H, overlap_ratio=0.25
    )
    assert res["success"], res.get("error")
    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (H, 2 * W - 80)
    # Camera 1 (red) up to the seam at x=280, Camera 2 (blue) after it.
    assert frame[60, 270, 2] > 150 and frame[60, 270, 0] < 80
    assert frame[60, 290, 0] > 150 and frame[60, 290, 2] < 80
