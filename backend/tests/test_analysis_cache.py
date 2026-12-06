"""Analysis cache: a re-run of the same video reuses the logs, whatever the settings."""

import shutil
import time

import pytest

from app.services import analysis_cache as cache
from app.services import video_annotator as va


def _fake_detect(frame):
    dets = [{"class": "player", "confidence": 0.9, "x": 20, "y": 30, "w": 5, "h": 15}]
    return {"detections": dets, "class_counts": {"player": 1}}


def _run(video, uploads, key, calls):
    def detect(frame):
        calls.append(1)
        return _fake_detect(frame)

    job = va.create_annotation_job(
        video_source_path=video,
        uploads_dir=uploads,
        chunk_duration_sec=1.0,
        class_confidences={"player": 0.25},
        detect_fn=detect,
        infer_fps=5.0,
        cache_key=key,
    )
    for _ in range(600):
        st = va.get_job_status(job["job_id"])
        done = st["status"] == "failed" or (
            st["status"] == "completed"
            and (st.get("from_cache") or cache.lookup(key, uploads) is not None)
        )
        if done:  # completed runs are cached just after the status flips
            return job, st
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_key_depends_on_content_only(tmp_path):
    a = tmp_path / "a.mp4"
    a.write_bytes(b"video-a" * 10)
    renamed = tmp_path / "copy_of_a.mp4"
    renamed.write_bytes(a.read_bytes())
    b = tmp_path / "b.mp4"
    b.write_bytes(b"video-b" * 10)
    s = {"infer_fps": 15.0, "classes": {"player": 0.25}}
    assert cache.cache_key(a, s) == cache.cache_key(renamed, s)  # name irrelevant
    assert cache.cache_key(a, s) != cache.cache_key(b, s)
    assert cache.cache_key(a, s) != cache.cache_key(
        a, {**s, "infer_fps": 10.0}
    )  # drills
    # Match analysis: content only, so re-placed landmarks etc. reuse the run.
    assert cache.video_key(a) == cache.video_key(renamed) != cache.video_key(b)


def test_second_run_comes_from_cache(tmp_path, sample_video_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    video = uploads / "match.mp4"
    shutil.copy(sample_video_path, video)
    key = cache.cache_key(video, {"infer_fps": 5.0})

    calls1: list[int] = []
    job1, st1 = _run(video, uploads, key, calls1)
    if st1["status"] == "failed" and "open input video" in (st1.get("error") or ""):
        pytest.skip("No video codec available to read the fixture clip")
    assert st1["status"] == "completed" and calls1 and not st1["from_cache"]

    calls2: list[int] = []
    job2, st2 = _run(video, uploads, key, calls2)
    assert not calls2  # the model never ran
    assert job2["job_id"] == job1["job_id"] and st2["from_cache"]
    assert st2["chunks"] == st1["chunks"]

    # Outputs deleted -> analysed again.
    shutil.rmtree(uploads / "jobs" / job1["job_id"])
    calls3: list[int] = []
    job3, _st3 = _run(video, uploads, key, calls3)
    assert calls3 and job3["job_id"] != job1["job_id"]


def test_detection_log_saves_each_frame_and_reuses_it(tmp_path):
    import numpy as np

    path = tmp_path / "det.pkl"
    calls: list[int] = []

    def model(frame):
        calls.append(1)
        return {"players": int(frame[0, 0, 0])}

    frames = [np.full((64, 96, 3), i, np.uint8) for i in range(6)]

    # First run stops after 4 frames (e.g. stopped / server restarted).
    log = cache.DetectionLog(path)
    detect = log.wrap(model)
    assert [detect(f)["players"] for f in frames[:4]] == [0, 1, 2, 3]
    log.close()
    assert len(calls) == 4

    # Simulate a crash mid-write: a truncated record at the end is ignored.
    with open(path, "ab") as fh:
        fh.write(b"\x80\x05garbage")

    # Re-run: the 4 saved frames come from the log, only 2 new ones hit the model.
    log2 = cache.DetectionLog(path)
    detect2 = log2.wrap(model)
    assert [detect2(f)["players"] for f in frames] == [0, 1, 2, 3, 4, 5]
    assert log2.hits == 4 and log2.misses == 2 and len(calls) == 6
    log2.close()
    # The garbage was cut off, so all 6 frames are readable next time.
    check = cache.DetectionLog(path)
    assert len(check.cache) == 6
    check.close()

    # A second job on the same file at the same time reads but never writes.
    a = cache.DetectionLog(path)
    b = cache.DetectionLog(path)
    assert a.writable and not b.writable
    a.close()
    b.close()


def test_detection_log_path_depends_on_settings(tmp_path):
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x" * 100)
    p1 = cache.detection_log_path(tmp_path, v, {"conf": 0.25}, "main")
    p2 = cache.detection_log_path(tmp_path, v, {"conf": 0.4}, "main")
    assert p1 != p2 and p1.name.endswith("-main.pkl")
