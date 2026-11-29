"""Foul detection: FoulDetector, tracker / analytics wiring, API and worker."""

import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from app import main, model_config
from app.services import team_possession as tp
from app.services.foul_detection import FoulDetector, box_iou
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
    assert model_config.FOUL_MODEL_FILENAME == "fouldetection.pt"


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
        pytest.skip("fouldetection.pt is not in backend/assets")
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
    events = run(det, [foul_frame(), [], [], [], foul_frame(dx=30.0), [], [], [], []])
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
    e = run(det, [foul_frame(), foul_frame()], players=[])[0]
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


@pytest.fixture
def mock_foul_model(monkeypatch):
    model = MagicMock()
    model.names = FOUL_NAMES
    # Normalised centre boxes over the mocked main model's player (0.2, 0.3) and
    # "player with ball" (0.4, 0.6) detections (see conftest).
    model.return_value = [
        MockYOLOResult(
            [
                MockBox(0, 0.80, [0.32, 0.45, 0.45, 0.75]),
                MockBox(1, 0.70, [0.2, 0.3, 0.15, 0.4]),
                MockBox(2, 0.65, [0.4, 0.6, 0.2, 0.5]),
                MockBox(0, 0.10, [0.9, 0.9, 0.05, 0.05]),  # below 0.35: dropped
            ]
        )
    ]
    monkeypatch.setattr(main, "foul_model", model)
    monkeypatch.setattr(main, "FOUL_MODEL_LOADED", True)
    monkeypatch.setattr(main, "FOUL_MODEL_CLASSES", FOUL_NAMES)
    return model


def test_model_info_reports_foul_model(client, mock_foul_model):
    info = client.get("/api/model-info").json()
    assert info["foul_model_loaded"] is True
    assert info["foul_model_filename"] == "fouldetection.pt"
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
    _, kwargs = mock_foul_model.call_args
    assert kwargs["imgsz"] == 640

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

    def fake_fouls(frame):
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
