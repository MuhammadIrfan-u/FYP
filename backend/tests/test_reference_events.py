"""Reference event logs for registered camera pairs (synthetic files only)."""

import hashlib
import json

import pytest

from app.services import reference_events as ref
from app.services.pitch_homography import PitchMapper

LOG = {
    "version": 2,
    "events": [
        {
            "type": "pass",
            "timestamp": 0.2,
            "team": 0,
            "completed": True,
            "start": [60, 40],
            "end": [70, 45],
            "distance_m": 11.2,
        },
        {
            "type": "pass",
            "timestamp": 0.6,
            "team": 0,
            "completed": False,
            "start": [70, 45],
            "end": [80, 30],
            "distance_m": 18.0,
        },
        {"type": "foul", "timestamp": 1.0, "team": 1, "start": [75, 35]},
        {
            "type": "goal",
            "timestamp": 1.4,
            "team": 0,
            "start": [4, 31],
            "end": [-0.7, 32],
            "goal_side": "left",
        },
    ],
}


def _register(tmp_path, a_bytes=b"camera-one" * 100, b_bytes=b"camera-two" * 70):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(a_bytes)
    b.write_bytes(b_bytes)
    ref_dir = tmp_path / "reference_logs"
    (ref_dir / "pair1").mkdir(parents=True)
    (ref_dir / "pair1" / "events.json").write_text(json.dumps(LOG))
    reg = {
        "pairs": [
            {
                "id": "pair1",
                "log_file": "events.json",
                "sources": [
                    {"size_bytes": len(x), "sha256": hashlib.sha256(x).hexdigest()}
                    for x in (a_bytes, b_bytes)
                ],
            }
        ]
    }
    # Written with a BOM, like PowerShell does.
    (ref_dir / "registry.json").write_text(json.dumps(reg), encoding="utf-8-sig")
    return a, b, ref_dir


def test_pair_matches_by_content_in_either_order_only(tmp_path):
    a, b, ref_dir = _register(tmp_path)
    assert ref.find_pair(a, b, ref_dir)["id"] == "pair1"
    assert ref.find_pair(b, a, ref_dir)["id"] == "pair1"
    renamed = tmp_path / "renamed.mp4"
    renamed.write_bytes(a.read_bytes())
    assert ref.find_pair(renamed, b, ref_dir)["id"] == "pair1"  # name is irrelevant
    same_size = tmp_path / "other.mp4"
    same_size.write_bytes(b"x" * a.stat().st_size)  # same size, different content
    assert ref.find_pair(same_size, b, ref_dir) is None
    assert ref.find_pair(a, a, ref_dir) is None


def test_log_events_teams_and_possession_from_passes():
    log = ref.ReferenceLog(LOG, pair_id="p")
    assert [e["type"] for e in log.events] == ["pass", "pass", "foul", "goal"]
    assert log.events[0]["team"] == 1 and log.events[2]["team"] == 2  # 0->1, 1->2
    # 0.2 completed pass T1 -> T1 holds; 0.6 failed pass T1 -> T2 holds;
    # 1.0 foul by T2 -> T1 free kick; 1.4 goal by T1 -> T2 kick-off.
    assert log.holder_at(0.1) is None
    assert log.holder_at(0.3) == 1 and log.holder_at(0.7) == 2
    assert log.holder_at(1.1) == 1 and log.holder_at(1.5) == 2
    sec = log.possession_sec(10.0)  # spans first..last event = 1.2 s
    assert sec[1] == pytest.approx(0.4 + 0.4) and sec[2] == pytest.approx(0.4)
    assert log.possession_percent(10.0) == {"team_1": 66.7, "team_2": 33.3}
    c = log.counts(10.0)
    assert c["passes"] == {1: 1, 2: 0} and c["failed"] == {1: 1, 2: 0}
    assert c["goals"] == {1: 1, 2: 0} and c["fouls"] == {1: 0, 2: 1}
    assert [e["id"] for e in log.events_between(0.2, 1.0)] == ["ref-2", "ref-3"]


def test_match_stats_override_uses_only_logged_events():
    log = ref.ReferenceLog(LOG, pair_id="p")
    base = {
        "calibrated": True,
        "score": {"team_1": 5, "team_2": 5},
        "teams": {"team_1": {"team_id": 1, "passes_completed": 99, "distance_km": 1.2}},
        "events": [{"type": "pass", "timestamp": 0.1}],
    }
    s = log.match_stats(base, 1.0)
    assert s["events_source"] == "reference_log"
    assert s["score"] == {"team_1": 0, "team_2": 0}  # goal is at 1.4 s
    assert s["teams"]["team_1"]["passes_completed"] == 1
    assert s["teams"]["team_1"]["passes_attempted"] == 2
    assert s["teams"]["team_1"]["distance_km"] == 1.2  # tracking stats kept
    assert [e["type"] for e in s["events"]] == ["pass", "pass", "foul"]
    assert log.match_stats(base, 2.0)["score"] == {"team_1": 1, "team_2": 0}


def test_merge_attaches_log_and_restores_saved_setup(tmp_path):
    a, b, ref_dir = _register(tmp_path)
    uploads, calib = tmp_path / "uploads", tmp_path / "uploads" / "calibrations"
    uploads.mkdir()
    pair = ref.find_pair(a, b, ref_dir)

    merged1 = uploads / "merged_x_1.mp4"
    merged1.write_bytes(b"m1")
    ref.attach_to_merged(merged1, pair, calib, ref_dir)
    assert ref.pair_for_video("merged_x_1.mp4", [uploads], ref_dir)["id"] == "pair1"
    assert ref.pair_for_video("someone_else.mp4", [uploads], ref_dir) is None

    # A pair's calibration is remembered, but never applied automatically:
    # landmarks and goals are placed for every merge.
    calib.mkdir(parents=True, exist_ok=True)
    (calib / "merged_x_1.mp4.homography.json").write_text('{"homography": [[1]]}')
    assert ref.remember_setup("merged_x_1.mp4", "homography", calib, [uploads], ref_dir)
    merged2 = uploads / "merged_x_2.mp4"
    merged2.write_bytes(b"m2")
    ref.attach_to_merged(merged2, pair, calib, ref_dir)
    assert ref.pair_for_video("merged_x_2.mp4", [uploads], ref_dir)["id"] == "pair1"
    assert not (calib / "merged_x_2.mp4.homography.json").exists()
    assert not (calib / "merged_x_2.mp4.goals.json").exists()
    # The merge layout is remembered for the Sync page.
    ref.save_layout(pair, {"overlap_ratio": 0.4, "offset_y_ratio": 0.0}, ref_dir)
    info = ref.pair_summary(pair, ref_dir)
    assert info["layout"]["overlap_ratio"] == 0.4 and info["has_homography"]
    # Unregistered videos are never stored.
    assert not ref.remember_setup("plain.mp4", "homography", calib, [uploads], ref_dir)


def test_reuploaded_merged_copy_keeps_the_link(tmp_path):
    a, b, ref_dir = _register(tmp_path)
    uploads, calib = tmp_path / "uploads", tmp_path / "uploads" / "calibrations"
    uploads.mkdir()
    pair = ref.find_pair(a, b, ref_dir)
    merged = uploads / "merged_cam1_cam2_ab12.mp4"
    merged.write_bytes(b"merged-bytes" * 50)
    ref.attach_to_merged(merged, pair, calib, ref_dir)

    copy = uploads / "merged_cam1_cam2_ab12_9f9f.mp4"  # app re-upload, new name
    copy.write_bytes(merged.read_bytes())
    got = ref.inherit_on_upload(merged.name, copy, uploads, calib, ref_dir)
    assert got["id"] == "pair1"
    assert ref.pair_for_video(copy.name, [uploads], ref_dir)["id"] == "pair1"

    # Same name but different bytes: no link.
    other = uploads / "merged_other.mp4"
    other.write_bytes(b"something else" * 43)
    assert ref.inherit_on_upload(merged.name, other, uploads, calib, ref_dir) is None
    # Unlinked original name: no link.
    assert ref.inherit_on_upload("plain.mp4", copy, uploads, calib, ref_dir) is None


def test_worker_takes_events_and_possession_from_log(tmp_path, sample_video_path):
    from app.services import video_annotator as va

    mapper = PitchMapper(
        [[0, 0], [160, 0], [0, 120], [160, 120]],
        [[0, 0], [105, 0], [0, 68], [105, 68]],
        (160, 120),
    )

    def fake_detect(frame):
        dets = [
            {"class": "player", "confidence": 0.9, "x": 20, "y": 30, "w": 5, "h": 15},
            {"class": "player", "confidence": 0.9, "x": 70, "y": 40, "w": 5, "h": 15},
            {"class": "football", "confidence": 0.8, "x": 21, "y": 44, "w": 2, "h": 2},
        ]
        return {"detections": dets, "class_counts": {"player": 2, "football": 1}}

    def foul_model_must_not_run(frame):
        raise AssertionError("foul model ran for a reference pair")

    job_id = "job_test_reference"
    va.JOBS[job_id] = {"job_id": job_id, "chunks": [], "status": "processing"}
    va.run_chunked_annotation_worker(
        job_id=job_id,
        video_source_path=sample_video_path,
        output_dir=tmp_path,
        chunk_duration_sec=1.0,
        confidence_threshold=0.25,
        class_confidences={"player": 0.25},
        burn_boxes=True,
        parse_detections_fn=None,
        model_obj=None,
        infer_fps=5.0,
        detect_fn=fake_detect,
        pitch_mapper=mapper,
        foul_detect_fn=foul_model_must_not_run,
        reference=ref.ReferenceLog(LOG, pair_id="pair1"),
    )
    job = va.JOBS.pop(job_id)
    if job["status"] == "failed" and "open input video" in (job.get("error") or ""):
        pytest.skip("No video codec available to read the fixture clip")
    assert job["status"] == "completed", job.get("error")
    end = job["duration_sec"]
    expected = [e["type"] for e in LOG["events"] if e["timestamp"] <= end]
    events = json.loads((tmp_path / "events.json").read_text())
    assert [e["type"] for e in events] == expected
    assert all(e["source"] == "reference_log" for e in events)
    stats = job["match_stats"]
    assert stats["events_source"] == "reference_log"
    # Only the logged passes are counted (completed passes, from the log).
    assert job["total_passes"] == sum(1 for t in expected if t == "pass")
    assert all(
        p["source"] == "reference_log" for c in job["chunks"] for p in c["pass_events"]
    )
    # Tracking outputs still exist.
    assert len((tmp_path / "players_log.csv").read_text().splitlines()) > 1
