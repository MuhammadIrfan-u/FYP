"""Foul detection: FoulDetector, tracker / analytics wiring, API and worker."""

import json
import subprocess
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from app import main, model_config
from app.services import team_possession as tp
from app.services.foul_detection import (
    FoulAnchorMemory,
    FoulDetector,
    ball_foul_crop_box,
    box_iou,
    crop_side_px,
    crop_to_frame_pct,
    foul_anchor,
)
from app.services.match_analytics import MatchAnalytics
from app.services.team_possession import TeamPossessionTracker
from tests.conftest import MockBox, MockYOLOResult
from tests.test_pitch_analytics import IMG_H, IMG_W, _frame, _mapper
from tests.test_team_possession import POS_A, POS_C, four_player_frame

FOUL_NAMES = {0: "foul", 1: "fouling_player", 2: "victim"}


def fdet(cls, box, conf=0.8):
    x, y, w, h = box
    return {"class": cls, "confidence": conf, "x": x, "y": y, "w": w, "h": h}


def player(track, team, box, cls="player", nearest=None):
    return {
        **fdet(cls, box, 0.9),
        "track_id": track,
        "team_id": team,
        "nearest_team_id": nearest if nearest is not None else team,
    }


FOULER_BOX = (40.0, 40.0, 6.0, 20.0)
VICTIM_BOX = (45.0, 41.0, 6.0, 20.0)
FOUL_BOX = (39.0, 39.0, 13.0, 22.0)
PLAYERS = [
    player(7, 1, FOULER_BOX),
    player(12, 2, VICTIM_BOX),
    player(3, 1, (10.0, 40.0, 6.0, 20.0)),
]


def foul_frame(dx=0.0, conf=0.8):
    def shift(b):
        return (b[0] + dx, b[1], b[2], b[3])

    return [
        fdet("foul", shift(FOUL_BOX), conf),
        fdet("fouling_player", shift(FOULER_BOX), 0.7),
        fdet("victim", shift(VICTIM_BOX), 0.7),
    ]


def run(det, frames, dt=0.2, t0=0.0, players=PLAYERS):
    events = []
    for i, fouls in enumerate(frames):
        e = det.update(fouls, players, timestamp=t0 + i * dt, frame_index=i)
        if e:
            events.append(e)
    return events


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_foul_classes_stay_out_of_player_and_official_classes():
    assert model_config.FOUL_CLASSES == ("foul", "fouling_player", "victim")
    for c in model_config.FOUL_CLASSES:
        assert not model_config.is_player(c)
        assert not model_config.is_official(c)
        assert model_config.is_foul_class(c)
    assert model_config.FOUL_INFER_IMGSZ == 640
    assert model_config.FOUL_MODEL_FILENAME == "foul_detection.pt"


def test_split_class_confidences_separates_models():
    main_c, foul_c = model_config.split_class_confidences(
        {"player": 0.25, "foul": 0.5, "Victim": 0.2}
    )
    assert main_c == {"player": 0.25}
    assert foul_c == {"foul": 0.5, "fouling_player": 0.30, "victim": 0.2}
    assert model_config.split_class_confidences(None) == (
        {},
        model_config.DEFAULT_FOUL_CLASS_CONFIDENCES,
    )


def test_foul_model_file_loads():
    """Load the real weights in a subprocess (conftest mocks ultralytics here)."""
    path = model_config.ASSETS_DIR / model_config.FOUL_MODEL_FILENAME
    if not path.exists():
        pytest.skip("foul_detection.pt is not in backend/assets")
    code = (
        "import json, sys; from ultralytics import YOLO; "
        "m = YOLO(sys.argv[1], task='detect'); "
        "print(json.dumps({'task': m.task, 'names': m.names}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0 and "No module named" in proc.stderr:
        pytest.skip("ultralytics is not installed")
    assert proc.returncode == 0, proc.stderr[-2000:]
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["task"] == "detect"
    assert info["names"] == {str(k): v for k, v in FOUL_NAMES.items()}


# ---------------------------------------------------------------------------
# FoulDetector
# ---------------------------------------------------------------------------


def test_single_frame_flicker_is_rejected():
    det = FoulDetector()
    events = run(det, [foul_frame(), [], [], [], foul_frame(), [], [], [], []])
    assert events == []
    assert det.flicker_rejections == 2
    assert det.summary()["total_fouls"] == 0


def test_two_nearby_samples_confirm_a_foul():
    det = FoulDetector()
    events = run(det, [[], foul_frame(), foul_frame(dx=1.0)])
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "foul" and e["id"] == "foul-1"
    assert e["timestamp"] == pytest.approx(0.2)
    assert e["confirmed_at"] == pytest.approx(0.4)
    assert e["frame_index"] == 1
    assert e["fouling_player"] == 7 and e["team"] == 1
    assert e["victim_player"] == 12 and e["victim_team"] == 2
    assert e["confidence"] == pytest.approx(0.8)
    assert e["box"] == list(FOUL_BOX)
    assert e["description"] == "Foul by #7 (Team 1) on #12 (Team 2)"
    summary = det.summary()
    assert summary["enabled"] is True
    assert summary["fouls"] == {"team_1": 1, "team_2": 0}
    assert summary["total_fouls"] == 1 and summary["unattributed_fouls"] == 0
    assert summary["events"] == [e]


def test_samples_too_far_apart_in_time_or_place_do_not_confirm():
    det = FoulDetector()
    # 0.8 s gap > 0.5 s window.
    assert run(det, [foul_frame(), foul_frame()], dt=0.8) == []
    # Same moment, other side of the pitch (no overlap, far centres).
    det = FoulDetector()
    assert run(det, [foul_frame(), foul_frame(dx=40.0)]) == []


def test_cooldown_counts_one_long_foul_once():
    det = FoulDetector()
    # 4 s of continuous foul boxes, then a new foul 6 s after the first.
    events = run(det, [foul_frame()] * 20)
    assert len(events) == 1
    events += run(det, [foul_frame(), foul_frame()], t0=6.0)
    assert len(events) == 2
    assert det.summary()["fouls"]["team_1"] == 2


def test_attribution_falls_back_to_nearest_centre():
    det = FoulDetector()
    # Small fouler box with no IoU >= 0.2, centre ~1% from player 7.
    frames = [
        [fdet("foul", FOUL_BOX), fdet("fouling_player", (42.0, 49.0, 1.0, 1.0))]
    ] * 2
    e = run(det, frames)[0]
    assert e["fouling_player"] == 7 and e["team"] == 1
    # No victim box: the victim team is inferred from the fouler's team.
    assert e["victim_player"] is None and e["victim_team"] == 2


def test_team_inferred_from_victim_and_goalkeeper_uses_nearest_kit():
    det = FoulDetector()
    keeper = player(1, 0, FOULER_BOX, nearest=2)  # colour outlier, nearest kit 2
    players = [keeper, player(12, 1, VICTIM_BOX)]
    e = run(det, [foul_frame(), foul_frame()], players=players)[0]
    assert e["fouling_player"] == 1 and e["team"] == 2 and e["victim_team"] == 1

    det = FoulDetector()
    players = [player(7, None, FOULER_BOX), player(12, 2, VICTIM_BOX)]
    e = run(det, [foul_frame(), foul_frame()], players=players)[0]
    assert e["team"] == 1  # opposite of the victim's team


def test_unmatched_players_give_an_unattributed_foul():
    det = FoulDetector()
    # A bare foul box over two players, no fouler/victim box: nobody to credit.
    e = run(det, [[fdet("foul", FOUL_BOX, 0.6)]] * 2)[0]
    assert e["team"] is None and e["fouling_player"] is None
    assert e["description"] == "Foul"
    s = det.summary()
    assert s["unattributed_fouls"] == 1 and s["total_fouls"] == 1
    assert s["fouls"] == {"team_1": 0, "team_2": 0}


def test_fouler_and_victim_boxes_without_foul_box_are_evidence():
    det = FoulDetector()
    frame = [fdet("fouling_player", FOULER_BOX, 0.6), fdet("victim", VICTIM_BOX, 0.5)]
    e = run(det, [frame, frame])[0]
    assert e["confidence"] == pytest.approx(0.5)
    assert e["box"] == [40.0, 40.0, 11.0, 21.0]
    # A lone fouler (or victim) box is not enough.
    det = FoulDetector()
    assert run(det, [[fdet("victim", VICTIM_BOX)]] * 3) == []


def test_same_player_is_never_both_fouler_and_victim():
    det = FoulDetector()
    frame = [fdet("foul", FOUL_BOX), fdet("fouling_player", FOULER_BOX)]
    frame.append(fdet("victim", FOULER_BOX))
    e = run(det, [frame, frame])[0]
    assert e["fouling_player"] == 7 and e["victim_player"] is None


def test_no_foul_model_is_a_noop():
    det = FoulDetector()
    assert run(det, [None] * 5) == []
    assert det.summary()["enabled"] is False


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 1, 1), (5, 5, 1, 1)) == 0.0


# ---------------------------------------------------------------------------
# TeamPossessionTracker + MatchAnalytics
# ---------------------------------------------------------------------------


def test_tracker_attributes_foul_to_tracked_players():
    tracker = TeamPossessionTracker()
    fouls = [
        fdet("foul", (POS_A[0], POS_A[1], POS_C[0] + 6 - POS_A[0], 22.0)),
        fdet("fouling_player", POS_A),
        fdet("victim", POS_C),
    ]
    states = []
    for i in range(3):
        frame, dets = four_player_frame()
        states.append(
            tracker.process_frame(frame, dets, timestamp=i * 0.2, foul_detections=fouls)
        )
        by_pos = {(d["x"], d["y"]): d for d in dets}
    assert states[0]["foul_event"] is None
    event = states[1]["foul_event"]
    assert event is not None and states[2]["foul_event"] is None  # cooldown
    fouler, victim = by_pos[POS_A[:2]], by_pos[POS_C[:2]]
    assert event["fouling_player"] == fouler["track_id"]
    assert event["victim_player"] == victim["track_id"]
    assert event["team"] == fouler["team_id"] and event["team"] in (1, 2)
    assert event["victim_team"] == victim["team_id"] != event["team"]
    assert states[2]["fouls_enabled"] is True
    assert sum(states[2]["fouls"].values()) == 1
    summary = tracker.get_summary()["fouls"]
    assert summary["total_fouls"] == 1 and summary["events"][0] == event
    # Foul boxes never become players.
    assert len(tracker.tracks) == 4

    tracker.reset()
    assert tracker.get_summary()["fouls"]["total_fouls"] == 0


def test_tracker_without_foul_model_reports_fouls_disabled():
    frame, dets = four_player_frame()
    state = TeamPossessionTracker().process_frame(frame, dets, timestamp=0.0)
    assert state["foul_event"] is None and state["fouls_enabled"] is False


def test_match_analytics_logs_and_counts_fouls(tmp_path):
    a = MatchAnalytics(_mapper(), log_dir=tmp_path)
    foul = {
        "id": "foul-1",
        "type": "foul",
        "timestamp": 0.2,
        "team": 2,
        "fouling_player": 11,
        "victim_player": 1,
        "victim_team": 1,
        "confidence": 0.7,
        "box": [1, 2, 3, 4],
        "description": "Foul by #11 (Team 2) on #1 (Team 1)",
    }
    state = None
    for i in range(10):
        state = a.process(
            _frame((30.5, 30)),
            i * 0.2,
            i,
            IMG_W,
            IMG_H,
            foul_event=foul if i == 3 else None,
        )
        if i == 3:
            logged = [e for e in state["events"] if e["type"] == "foul"]
            assert len(logged) == 1
            assert logged[0]["start"] == [70.0, 30.0]  # fouler's pitch position
    a.close()
    assert state["fouls"] == {"team_1": 0, "team_2": 1}
    s = a.summary()
    assert s["teams"]["team_2"]["fouls"] == 1 and s["teams"]["team_1"]["fouls"] == 0
    assert s["fouls"]["total"] == 1 and s["fouls"]["unattributed"] == 0
    assert s["event_counts"]["foul"] == 1
    players = {p["track_id"]: p for p in s["players"]}
    assert players[11]["fouls_committed"] == 1 and players[11]["fouls_suffered"] == 0
    assert players[1]["fouls_suffered"] == 1


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def crop_aware_foul_model(monkeypatch, frame_boxes):
    """Mock foul model whose boxes are given in *full-frame* normalised coordinates.

    It records the crop ``run_foul_model`` picked and returns the boxes in that
    crop's normalised coordinates, like the real model would see them.
    """
    seen: dict = {}
    real_crop = main.ball_foul_crop_box

    def spy_crop(frame_w, frame_h, detections, anchor_pct=None):
        box = real_crop(frame_w, frame_h, detections, anchor_pct)
        seen.update(crop=box, frame=(frame_w, frame_h))
        return box

    def infer(image, **kwargs):
        if seen.get("crop") is None:
            fx1, fy1, cw, ch = 0, 0, image.shape[1], image.shape[0]
            fw, fh = cw, ch
        else:
            fx1, fy1, x2, y2 = seen["crop"]
            cw, ch = x2 - fx1, y2 - fy1
            fw, fh = seen["frame"]
        boxes = [
            MockBox(
                cls,
                conf,
                [
                    (cx * fw - fx1) / cw,
                    (cy * fh - fy1) / ch,
                    w * fw / cw,
                    h * fh / ch,
                ],
            )
            for cls, conf, (cx, cy, w, h) in frame_boxes
        ]
        return [MockYOLOResult(boxes)]

    model = MagicMock(side_effect=infer)
    model.names = FOUL_NAMES
    monkeypatch.setattr(main, "ball_foul_crop_box", spy_crop)
    monkeypatch.setattr(main, "foul_model", model)
    monkeypatch.setattr(main, "FOUL_MODEL_LOADED", True)
    monkeypatch.setattr(main, "FOUL_MODEL_CLASSES", FOUL_NAMES)
    model.seen = seen
    return model


@pytest.fixture
def mock_foul_model(monkeypatch):
    # Full-frame normalised centre boxes over the mocked main model's player
    # (0.2, 0.3) and "player with ball" (0.4, 0.6) detections (see conftest).
    return crop_aware_foul_model(
        monkeypatch,
        [
            (0, 0.80, (0.32, 0.45, 0.45, 0.6)),
            (1, 0.70, (0.2, 0.3, 0.15, 0.4)),
            (2, 0.65, (0.4, 0.6, 0.2, 0.5)),
            (0, 0.10, (0.6, 0.5, 0.05, 0.05)),  # below 0.35: dropped
        ],
    )


def test_model_info_reports_foul_model(client, mock_foul_model):
    info = client.get("/api/model-info").json()
    assert info["foul_model_loaded"] is True
    assert info["foul_model_filename"] == "foul_detection.pt"
    assert info["foul_classes"] == {str(k): v for k, v in FOUL_NAMES.items()}


def test_analyze_frame_confirms_and_attributes_foul(
    client, mock_foul_model, sample_base64_image
):
    payload = {"image": sample_base64_image, "session_id": "foul-sess"}
    first = client.post("/api/analyze-frame", json={**payload, "timestamp": 0.0})
    res = first.json()
    assert res["fouls_enabled"] is True
    assert sorted(d["class"] for d in res["foul_detections"]) == [
        "foul",
        "fouling_player",
        "victim",
    ]
    assert all(d["source"] == "foul_model" for d in res["foul_detections"])
    assert all(d["id"].startswith("foul-") for d in res["foul_detections"])
    # Foul boxes stay out of the main detections.
    assert not any(model_config.is_foul_class(d["class"]) for d in res["detections"])
    assert res["possession"]["foul_event"] is None
    args, kwargs = mock_foul_model.call_args
    assert kwargs["imgsz"] == 640
    # 160x120 frame, ball at the centre: a 90 px square crop, shifted up.
    assert mock_foul_model.seen["crop"] == (35, 2, 125, 92)
    assert args[0].shape[:2] == (90, 90)

    res = client.post("/api/analyze-frame", json={**payload, "timestamp": 0.2}).json()
    event = res["possession"]["foul_event"]
    assert event is not None
    tracks = {d["class"]: d["track_id"] for d in res["detections"] if "track_id" in d}
    assert event["fouling_player"] == tracks["player"]
    assert event["victim_player"] == tracks["player with ball"]
    tracker = tp.get_or_create_session_tracker("foul-sess")
    assert tracker.get_summary()["fouls"]["total_fouls"] == 1


def test_analyze_frame_foul_confidences_and_opt_out(
    client, mock_foul_model, sample_base64_image
):
    res = client.post(
        "/api/analyze-frame",
        json={"image": sample_base64_image, "class_confidences": {"victim": 0.9}},
    ).json()
    assert "victim" not in [d["class"] for d in res["foul_detections"]]

    mock_foul_model.reset_mock()
    res = client.post(
        "/api/analyze-frame",
        json={"image": sample_base64_image, "detect_fouls": False},
    ).json()
    assert res["fouls_enabled"] is False and res["foul_detections"] == []
    mock_foul_model.assert_not_called()


def test_analyze_frame_without_foul_model(client, sample_base64_image):
    res = client.post("/api/analyze-frame", json={"image": sample_base64_image})
    assert res.status_code == 200
    body = res.json()
    assert body["fouls_enabled"] is False and body["foul_detections"] == []
    assert body["possession"]["fouls_enabled"] is False


@pytest.mark.parametrize(
    ("extra", "expected"),
    [({}, True), ({"passes_only": "true"}, False), ({"detect_fouls": "false"}, False)],
)
def test_background_annotate_foul_flag(client, mock_foul_model, extra, expected):
    res = client.post(
        "/api/background-annotate",
        data={
            "video_filename": "football_match_demo.mp4",
            "burn_boxes": "false",
            "max_duration": "1",
            "class_confidences": json.dumps({"player": 0.3, "foul": 0.5}),
            **extra,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["detect_fouls"] is expected
    assert body["foul_model_loaded"] is True
    # The main model's confidences never carry the foul classes.
    assert "foul" not in body["class_confidences"]


def test_background_annotate_without_foul_model(client):
    res = client.post(
        "/api/background-annotate",
        data={"video_filename": "football_match_demo.mp4", "max_duration": "1"},
    ).json()
    assert res["detect_fouls"] is False and res["foul_model_loaded"] is False


def test_worker_reports_fouls_in_chunks_and_match_stats(tmp_path, sample_video_path):
    from app.services import video_annotator as va
    from app.services.pitch_homography import PitchMapper

    mapper = PitchMapper(
        [[0, 0], [160, 0], [0, 120], [160, 120]],
        [[0, 0], [105, 0], [0, 68], [105, 68]],
        (160, 120),
    )
    fouler, victim = (20, 30, 5, 15), (24, 31, 5, 15)

    def fake_detect(frame):
        dets = [
            fdet("player", fouler, 0.9),
            fdet("player", victim, 0.9),
            fdet("player", (70, 40, 5, 15), 0.9),
            fdet("football", (21, 44, 2, 2), 0.8),
        ]
        return {"detections": dets, "class_counts": {"player": 3, "football": 1}}

    def fake_fouls(frame, detections=None, anchor_pct=None):
        assert any(d["class"] == "football" for d in detections)
        return [
            fdet("foul", (19, 29, 11, 17)),
            fdet("fouling_player", fouler, 0.7),
            fdet("victim", victim, 0.7),
        ]

    job_id = "job_test_fouls"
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
        foul_detect_fn=fake_fouls,
    )
    job = va.JOBS.pop(job_id)
    if job["status"] == "failed" and "open input video" in (job.get("error") or ""):
        pytest.skip("No video codec available to read the fixture clip")
    assert job["status"] == "completed", job.get("error")
    # 1.5 s clip, one continuous foul -> one event (cooldown).
    assert job["fouls"]["total_fouls"] == 1
    assert job["possession_summary"]["fouls"]["total_fouls"] == 1
    assert job["match_stats"]["fouls"]["total"] == 1
    first = job["chunks"][0]
    assert first["fouls"] == 1 and first["foul_events"][0]["type"] == "foul"
    assert first["foul_counts"]["foul"] > 0
    # Foul boxes are not counted as main-model classes.
    assert "foul" not in first["counts"]
    assert first["possession"]["fouls"] == job["fouls"]["fouls"]
    assert [e["type"] for e in first["match_events"]].count("foul") == 1
    events = json.loads((tmp_path / "events.json").read_text())
    assert [e["type"] for e in events].count("foul") == 1


# ---------------------------------------------------------------------------
# Precision filters
# ---------------------------------------------------------------------------


def bare(box=FOUL_BOX, conf=0.4):
    return [fdet("foul", box, conf)]


@pytest.mark.parametrize(
    "box",
    [
        (5.0, 5.0, 75.0, 40.0),  # too wide
        (30.0, 5.0, 30.0, 80.0),  # too tall
        (10.0, 10.0, 68.0, 68.0),  # 4624 > 4500: covers too much of the frame
    ],
)
def test_oversized_close_up_box_is_rejected(box):
    det = FoulDetector()
    # Close-up / replay: big boxes everywhere, even "matching" players.
    players = [player(7, 1, (20, 20, 20, 50)), player(12, 2, (40, 20, 20, 50))]
    frame = [fdet("foul", box, 0.9)]
    assert run(det, [frame] * 6, players=players) == []
    s = det.summary()
    assert s["rejections"]["oversized_boxes"] == 6 and s["total_fouls"] == 0
    assert det.last_overlay == []


def test_large_but_not_oversized_box_is_kept():
    det = FoulDetector()
    players = [player(7, 1, (20, 20, 10, 30)), player(12, 2, (40, 20, 10, 30))]
    assert (
        len(run(det, [[fdet("foul", (15, 15, 60, 60), 0.6)]] * 2, players=players)) == 1
    )


@pytest.mark.parametrize(
    ("players", "confirmed"),
    [
        ([], False),  # empty grass / crowd
        ([player(7, 1, FOULER_BOX)], False),  # lone runner
        ([player(7, 1, FOULER_BOX), player(3, 1, (90.0, 40.0, 6.0, 20.0))], False),
        ([player(7, 1, FOULER_BOX), player(12, 2, VICTIM_BOX)], True),
    ],
)
def test_foul_box_needs_two_overlapping_players(players, confirmed):
    det = FoulDetector()
    events = run(det, [bare()] * 3, players=players)
    assert bool(events) is confirmed
    if not confirmed:
        assert det.summary()["rejections"]["too_few_players"] == 3
        assert det.last_overlay == []
    else:
        assert det.last_overlay and det.last_overlay[0]["class"] == "foul"


def test_padding_counts_a_player_just_outside_the_box():
    det = FoulDetector()
    box = (40.0, 40.0, 10.0, 20.0)
    # Second player 1% right of the box: inside the 15% padding (1.5%).
    players = [
        player(7, 1, (41.0, 40.0, 6.0, 20.0)),
        player(12, 2, (51.0, 40.0, 6.0, 20.0)),
    ]
    assert det.overlapping_players(box, players) == 2
    assert det.overlapping_players(box, players[:1]) == 1


def test_two_matched_players_pass_without_overlap():
    det = FoulDetector(min_overlapping_players=5)
    # The overlap rule cannot pass, but fouler and victim matched two players.
    assert len(run(det, [foul_frame(), foul_frame()])) == 1


def test_same_team_fouler_and_victim_is_rejected():
    det = FoulDetector()
    teammates = [player(7, 1, FOULER_BOX), player(12, 1, VICTIM_BOX)]
    assert run(det, [foul_frame()] * 2, players=teammates) == []
    assert det.summary()["rejections"]["same_team"] >= 1
    assert det.summary()["total_fouls"] == 0


def test_opposite_and_partly_unknown_teams_are_kept():
    det = FoulDetector()
    e = run(det, [foul_frame()] * 2)[0]
    assert (e["team"], e["victim_team"]) == (1, 2)

    det = FoulDetector()
    unknown = [player(7, 1, FOULER_BOX), player(12, None, VICTIM_BOX)]
    e = run(det, [foul_frame()] * 2, players=unknown)[0]
    assert e["team"] == 1 and e["victim_team"] == 2  # inferred, not rejected

    det = FoulDetector()
    none = [player(7, None, FOULER_BOX), player(12, None, VICTIM_BOX)]
    e = run(det, [foul_frame()] * 2, players=none)[0]
    assert e["team"] is None and e["fouling_player"] == 7


def test_opponent_preferred_over_teammate_as_victim():
    det = FoulDetector()
    mate_box = (45.0, 41.0, 6.0, 20.0)
    opp_box = (47.0, 41.0, 6.0, 20.0)
    players = [player(7, 1, FOULER_BOX), player(5, 1, mate_box), player(12, 2, opp_box)]
    # Victim votes split 1-1 between a teammate and an opponent.
    frames = [
        [fdet("foul", FOUL_BOX), fdet("fouling_player", FOULER_BOX), fdet("victim", b)]
        for b in (mate_box, opp_box)
    ]
    e = run(det, frames, players=players)
    assert e and e[0]["team"] == 1 and e[0]["victim_team"] == 2


def test_bare_low_confidence_needs_three_samples():
    det = FoulDetector()
    assert run(det, [bare(), bare(), [], [], []]) == []  # 2-sample flicker
    assert det.flicker_rejections == 1
    det = FoulDetector()
    events = run(det, [bare(), bare(), bare()])
    assert len(events) == 1 and events[0]["samples"] == 3
    assert events[0]["corroborated"] is False


def test_bare_confident_or_corroborated_needs_two_samples():
    det = FoulDetector()
    assert len(run(det, [bare(conf=0.6)] * 2)) == 1
    det = FoulDetector()
    events = run(det, [foul_frame(conf=0.4)] * 2)
    assert len(events) == 1 and events[0]["corroborated"] is True


def run_ball(det, frames, ball_pos, dt=0.2):
    out = []
    for i, f in enumerate(frames):
        e = det.update(f, PLAYERS, timestamp=i * dt, frame_index=i, ball_pos=ball_pos)
        if e:
            out.append(e)
    return out


def test_far_from_ball_needs_higher_confidence():
    far, near = (95.0, 95.0), (46.0, 52.0)
    det = FoulDetector()
    assert run_ball(det, [foul_frame(conf=0.45)] * 3 + [[]] * 4, far) == []
    assert det.summary()["rejections"]["far_from_ball"] == 1
    det = FoulDetector()
    assert len(run_ball(det, [foul_frame(conf=0.45)] * 2, near)) == 1
    det = FoulDetector()
    assert len(run_ball(det, [foul_frame(conf=0.7)] * 2, far)) == 1
    det = FoulDetector()  # no ball known: no ball rule
    assert len(run_ball(det, [foul_frame(conf=0.45)] * 2, None)) == 1


def test_stale_ball_position_is_ignored():
    det = FoulDetector()
    det.update([], PLAYERS, timestamp=0.0, ball_pos=(95.0, 95.0))
    events = run(det, [foul_frame(conf=0.45)] * 2, t0=3.0)
    assert len(events) == 1


def test_summary_reports_rejections():
    s = FoulDetector().summary()
    assert s["rejections"] == {
        "flicker": 0,
        "oversized_boxes": 0,
        "too_few_players": 0,
        "same_team": 0,
        "far_from_ball": 0,
    }


# ---------------------------------------------------------------------------
# Isolation from goals, possession, passes and pitch analytics
# ---------------------------------------------------------------------------


def _isolation_run(with_fouls):
    from tests.test_goal_detection import IN_NET, MOUTH, approach
    from tests.test_team_possession import POS_B, POS_D

    tracker = TeamPossessionTracker(goal_mouths=[MOUTH])
    analytics = MatchAnalytics(_mapper())
    carriers = [POS_A] * 4 + [POS_B] * 4 + [POS_C] * 4 + [POS_D] * 4 + [None] * 10
    balls = [[]] * 16 + approach() + [IN_NET] * 6
    # Noisy, continuous foul-model output: a valid-looking foul over B/C, a
    # close-up box, a lone-player box, and boxes far away.
    noisy = [
        fdet("foul", (29.0, 9.0, 33.0, 26.0), 0.7),
        fdet("fouling_player", POS_B, 0.6),
        fdet("victim", POS_C, 0.6),
        fdet("foul", (0.0, 0.0, 95.0, 95.0), 0.9),
        fdet("foul", (75.0, 12.0, 6.0, 22.0), 0.8),
        fdet("victim", (80.0, 50.0, 5.0, 10.0), 0.5),
    ]
    states, a_states = [], []
    for i, (carrier, ball_dets) in enumerate(zip(carriers, balls, strict=True)):
        frame, dets = four_player_frame(carrier_pos=carrier)
        dets += [dict(b) for b in ball_dets]
        fouls = [dict(f) for f in noisy] if with_fouls else None
        t = round(i * 0.1, 3)
        st = tracker.process_frame(frame, dets, timestamp=t, foul_detections=fouls)
        states.append(st)
        a_states.append(
            analytics.process(
                dets,
                t,
                i,
                IMG_W,
                IMG_H,
                goal_event=st["goal_event"],
                foul_event=st["foul_event"],
            )
        )
    return tracker, analytics, states, a_states


def _strip_ids(events):
    return [
        {k: v for k, v in e.items() if k not in ("id", "event_id")}
        for e in events
        if e.get("type") != "foul"
    ]


def test_noisy_fouls_never_change_goals_possession_passes_or_analytics():
    t_clean, a_clean, s_clean, as_clean = _isolation_run(with_fouls=False)
    t_noisy, a_noisy, s_noisy, as_noisy = _isolation_run(with_fouls=True)

    # The noisy run did produce fouls, otherwise the test proves nothing.
    assert t_noisy.get_summary()["fouls"]["total_fouls"] >= 1
    assert t_clean.get_summary()["goals"]["total_goals"] == 1

    keys = (
        "goal_event",
        "score",
        "possession_percent",
        "total_passes",
        "total_losses",
        "status",
        "carrier",
        "curr_team",
        "event",
    )
    for a, b in zip(s_clean, s_noisy, strict=True):
        assert {k: a[k] for k in keys} == {k: b[k] for k in keys}
    assert len(t_clean.tracks) == len(t_noisy.tracks) == 4
    assert t_clean.get_summary()["goals"] == t_noisy.get_summary()["goals"]

    a_keys = ("score", "ball_in_play", "carrier", "possession_team")
    for a, b in zip(as_clean, as_noisy, strict=True):
        assert {k: a.get(k) for k in a_keys} == {k: b.get(k) for k in a_keys}
        assert _strip_ids(a["events"]) == _strip_ids(b["events"])
    sa, sb = a_clean.summary(), a_noisy.summary()
    assert sa["score"] == sb["score"]
    for team in ("team_1", "team_2"):
        clean = {k: v for k, v in sa["teams"][team].items() if k != "fouls"}
        noisy = {k: v for k, v in sb["teams"][team].items() if k != "fouls"}
        assert clean == noisy


def test_foul_boxes_mixed_into_main_detections_are_ignored():
    tracker = TeamPossessionTracker()
    frame, dets = four_player_frame()
    mixed = dets + [
        fdet("foul", (40.0, 40.0, 10.0, 20.0)),
        {**fdet("player", (60.0, 60.0, 6.0, 20.0)), "source": "foul_model"},
    ]
    tracker.process_frame(frame, mixed, timestamp=0.0)
    assert len(tracker.tracks) == 4
    assert model_config.without_foul_detections(mixed) == dets


def test_foul_detector_failure_does_not_break_the_frame(monkeypatch):
    tracker = TeamPossessionTracker()

    def boom(*args, **kwargs):
        raise RuntimeError("bad foul boxes")

    monkeypatch.setattr(tracker.foul_detector, "update", boom)
    frame, dets = four_player_frame(carrier_pos=POS_A)
    state = tracker.process_frame(frame, dets, timestamp=0.0, foul_detections=[{}])
    assert state["foul_event"] is None
    assert state["carrier"] is not None and "score" in state


def test_match_analytics_ignores_a_broken_foul_event(tmp_path):
    a = MatchAnalytics(_mapper(), log_dir=tmp_path)
    state = a.process(
        _frame((30.5, 30)),
        0.0,
        0,
        IMG_W,
        IMG_H,
        foul_event={"team": 1, "fouling_player": "x"},
    )
    a.close()
    assert state["ball_in_play"] is True
    assert not [e for e in state["events"] if e["type"] == "foul"]


def test_run_foul_model_errors_return_no_boxes(monkeypatch):
    import numpy as np

    broken = MagicMock(side_effect=RuntimeError("CUDA error"))
    broken.names = FOUL_NAMES
    monkeypatch.setattr(main, "foul_model", broken)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    assert main.run_foul_model(frame) == []
    # Garbage results fail in parsing: still no exception.
    garbage = MagicMock(return_value=[object()])
    garbage.names = FOUL_NAMES
    monkeypatch.setattr(main, "foul_model", garbage)
    assert main.run_foul_model(frame) == []


# ---------------------------------------------------------------------------
# Video banners
# ---------------------------------------------------------------------------


def test_goal_banner_is_never_replaced_by_a_foul_while_showing():
    from app.services.video_annotator import should_replace_banner

    goal, foul, pas = {"type": "goal"}, {"type": "foul"}, {"type": "pass"}
    assert should_replace_banner(goal, 5, 60, foul) is False
    assert should_replace_banner(goal, 5, 60, pas) is False
    assert should_replace_banner(goal, 5, 60, {"type": "goal", "id": 2}) is True
    assert should_replace_banner(goal, 60, 60, foul) is True  # goal banner expired
    assert should_replace_banner(foul, 5, 60, goal) is True
    assert should_replace_banner(foul, 5, 60, pas) is False
    assert should_replace_banner(pas, 5, 60, foul) is True
    assert should_replace_banner(None, 0, 60, pas) is True
    assert should_replace_banner(goal, 5, 60, None) is False


# ---------------------------------------------------------------------------
# Ball-centred crop for foul inference
# ---------------------------------------------------------------------------


def ball_at(cx, cy, conf=0.8):
    return fdet("football", (cx - 0.25, cy - 0.5, 0.5, 1.0), conf)


def _box_of(d):
    return (d["x"], d["y"], d["w"], d["h"])


def assert_square_inside(box, fw, fh):
    x1, y1, x2, y2 = box
    assert x2 - x1 == y2 - y1 > 0
    assert x1 >= 0 and y1 >= 0 and x2 <= fw and y2 <= fh


def test_crop_centres_on_ball_with_upward_shift_at_1080p():
    fw, fh = 1920, 1080
    players = [fdet("player", (40.0, 40.0, 3.0, 20.0)) for _ in range(3)]  # 216 px
    box = ball_foul_crop_box(fw, fh, [*players, ball_at(50.0, 60.0)])
    side = round(2.8 * 216)  # 605, inside [378, 810]
    assert box[2] - box[0] == side
    assert_square_inside(box, fw, fh)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert cx == pytest.approx(960, abs=1)
    assert cy == pytest.approx(648 - 0.15 * side, abs=1)  # moved up from the ball


@pytest.mark.parametrize(
    ("fw", "fh", "players", "expected"),
    [
        (854, 480, [], 256),  # 0.5*480=240 -> floor 256
        (1280, 720, [], 360),  # 0.5*720
        (1920, 1080, [], 540),
        (3840, 2160, [], 1080),
        (1920, 1080, [fdet("player", (0, 0, 2, 5))], 378),  # tiny players: floor
        (1920, 1080, [fdet("player", (0, 0, 2, 60))], 810),  # close-up: 0.75*h cap
        (300, 200, [], 150),  # never larger than 0.75*h / the frame
    ],
)
def test_crop_side_scales_with_resolution(fw, fh, players, expected):
    assert crop_side_px(fw, fh, players) == expected
    box = ball_foul_crop_box(fw, fh, [*players, ball_at(50.0, 50.0)])
    assert box[2] - box[0] == expected
    assert_square_inside(box, fw, fh)


@pytest.mark.parametrize(
    "ball", [(0.5, 0.5), (99.5, 0.5), (0.5, 99.5), (99.5, 99.5), (50.0, 2.0)]
)
def test_crop_slides_inside_frame_near_edges(ball):
    for fw, fh in ((854, 480), (1920, 1080)):
        box = ball_foul_crop_box(fw, fh, [ball_at(*ball)])
        assert box[2] - box[0] == crop_side_px(fw, fh, [])  # not shrunk
        assert_square_inside(box, fw, fh)


def test_anchor_priority_ball_then_carrier_then_recent():
    carrier = fdet("player with ball", (20.0, 30.0, 4.0, 20.0))
    weak, strong = ball_at(70.0, 70.0, 0.3), ball_at(60.0, 50.0, 0.9)
    assert foul_anchor([carrier, weak, strong], (5.0, 5.0)) == (60.0, 50.0, "ball")
    assert foul_anchor([carrier], (5.0, 5.0)) == (22.0, 40.0, "carrier")
    lone = [fdet("player", (1, 1, 2, 2))]
    assert foul_anchor(lone, (5.0, 5.0)) == (5.0, 5.0, "recent")
    assert foul_anchor([], None) is None
    assert ball_foul_crop_box(1920, 1080, [], None) is None

    # The carrier anchor is the body centre already: no upward shift.
    box = ball_foul_crop_box(1920, 1080, [carrier])
    assert (box[1] + box[3]) / 2 == pytest.approx(0.40 * 1080, abs=1)


def test_anchor_memory_bridges_a_hidden_ball_for_1_5_s():
    mem = FoulAnchorMemory()
    assert mem.recent(0.0) is None
    mem.remember([ball_at(30.0, 40.0)], 10.0)
    mem.remember([fdet("player", (1, 1, 2, 2))], 10.2)  # no ball: kept
    assert mem.recent(11.0) == (30.0, 40.0)
    assert mem.recent(11.5) == (30.0, 40.0)
    assert mem.recent(11.6) is None  # stale
    assert mem.recent(9.0) is None  # seek backwards
    mem.reset()
    assert mem.recent(10.5) is None


def test_crop_to_frame_pct_formula():
    det = {"x": 10.0, "y": 20.0, "w": 50.0, "h": 25.0}
    crop_to_frame_pct(det, (100, 50, 300, 250), 1000, 500)
    assert det == pytest.approx({"x": 12.0, "y": 18.0, "w": 10.0, "h": 10.0})


def _norm(b):
    x, y, w, h = b
    return ((x + w / 2) / 100, (y + h / 2) / 100, w / 100, h / 100)


def test_cropped_boxes_map_back_onto_tracked_players(monkeypatch):
    fw, fh = 1920, 1080
    frame = np.zeros((fh, fw, 3), dtype=np.uint8)
    fouler = player(7, 1, (44.0, 40.0, 3.0, 20.0))
    victim = player(12, 2, (47.0, 41.0, 3.0, 20.0))
    far = player(3, 1, (5.0, 40.0, 3.0, 20.0))
    dets = [fouler, victim, far, ball_at(47.0, 60.0)]
    model = crop_aware_foul_model(
        monkeypatch,
        [
            (0, 0.8, _norm((43.0, 39.0, 8.0, 23.0))),
            (1, 0.7, _norm(_box_of(fouler))),
            (2, 0.7, _norm(_box_of(victim))),
        ],
    )
    out = main.run_foul_model(frame, detections=dets)
    crop = model.seen["crop"]
    args, _ = model.call_args
    assert args[0].shape[:2] == (crop[3] - crop[1], crop[2] - crop[0])
    assert args[0].shape[:2] != (fh, fw)
    by_cls = {d["class"]: d for d in out}
    assert by_cls.keys() == {"foul", "fouling_player", "victim"}
    for cls, p in (("fouling_player", fouler), ("victim", victim)):
        assert _box_of(by_cls[cls]) == pytest.approx(_box_of(p), abs=0.05)
    det = FoulDetector()
    assert det.match_player(_box_of(by_cls["fouling_player"]), dets) is fouler
    assert det.match_player(_box_of(by_cls["victim"]), dets) is victim
    # The whole pipeline confirms the foul on the right players.
    events = [det.update(out, dets, timestamp=t) for t in (0.0, 0.2)]
    assert events[-1]["fouling_player"] == 7 and events[-1]["victim_player"] == 12


def test_box_filling_the_crop_is_rejected(monkeypatch):
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    model = crop_aware_foul_model(monkeypatch, [])
    model.side_effect = lambda image, **kw: [
        MockYOLOResult(
            [
                MockBox(0, 0.9, [0.5, 0.5, 0.97, 0.97]),  # 94% of the crop
                MockBox(0, 0.9, [0.5, 0.5, 0.5, 0.5]),
            ]
        )
    ]
    out = main.run_foul_model(frame, detections=[ball_at(50.0, 50.0)])
    assert len(out) == 1 and out[0]["source"] == "foul_model"


def test_no_anchor_skips_the_foul_model(monkeypatch):
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    model = crop_aware_foul_model(monkeypatch, [(0, 0.9, (0.5, 0.5, 0.1, 0.1))])
    # No ball, no carrier, no recent position: [] (detector still ticks), no call.
    lone = [fdet("player", (1, 1, 2, 9))]
    assert main.run_foul_model(frame, detections=lone) == []
    model.assert_not_called()
    # A recent position alone is enough.
    out = main.run_foul_model(frame, detections=[], anchor_pct=(50.0, 50.0))
    assert len(out) == 1 and model.call_count == 1


def test_without_detections_runs_on_the_full_frame(monkeypatch):
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    model = crop_aware_foul_model(monkeypatch, [(0, 0.9, (0.5, 0.5, 0.1, 0.1))])
    out = main.run_foul_model(frame)
    args, _ = model.call_args
    assert args[0].shape[:2] == (480, 854)
    assert out[0]["x"] == pytest.approx(45.0) and out[0]["w"] == pytest.approx(10.0)


def test_live_session_remembers_the_ball_for_foul_crops(
    client, mock_foul_model, sample_base64_image
):
    payload = {"image": sample_base64_image, "session_id": "foul-anchor"}
    client.post("/api/analyze-frame", json={**payload, "timestamp": 1.0})
    tracker = tp.get_or_create_session_tracker("foul-anchor")
    assert tracker.foul_anchor.recent(2.0) == pytest.approx((50.0, 50.0))
    assert tracker.foul_anchor.recent(3.0) is None
