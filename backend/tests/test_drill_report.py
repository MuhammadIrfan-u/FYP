"""Drill coaching report (synthetic pass logs only)."""

from app.services.drill_jobs import drill_report
from drills.passing_drill import PassStateMachine


def _p(n, src, dst, t, hold=0.5):
    return {
        "number": n,
        "src": src,
        "dst": dst,
        "direction": f"{src} -> {dst}",
        "timestamp": t,
        "travel_sec": 0.4,
        "hold_sec": hold,
    }


def test_two_player_report_players_tempo_rallies():
    passes = [
        _p(1, "LEFT", "RIGHT", 10.0, 1.0),
        _p(2, "RIGHT", "LEFT", 12.0, 0.5),
        _p(3, "LEFT", "RIGHT", 14.0, 1.0),
        # drill breaks down at 20 s
        _p(4, "RIGHT", "LEFT", 70.0, 0.5),
        _p(5, "LEFT", "RIGHT", 72.0, 1.0),
    ]
    r = drill_report(passes, 120.0, 2, breakdowns=[20.0])
    assert r["players"]["LEFT"]["passes_made"] == 3
    assert r["players"]["RIGHT"]["passes_received"] == 3
    assert r["players"]["LEFT"]["avg_hold_sec"] == 1.0
    assert r["rallies"]["lengths"] == [3, 2] and r["rallies"]["longest"] == 3
    assert r["rallies"]["breakdowns"] == 1
    assert r["tempo"]["avg_gap_sec"] == 2.0  # the 56 s gap is across a breakdown
    assert r["tempo"]["consistency_score"] == 100
    assert r["tempo"]["passes_per_min"] == 2.5
    assert r["timeline"]["passes_per_minute"] == [3, 2]
    assert r["balance"]["by_direction"] == {"LEFT -> RIGHT": 3, "RIGHT -> LEFT": 2}
    assert r["balance"]["balance_pct"] == 67
    assert "triangle" not in r


def test_triangle_rotations_and_far_share():
    seq = [
        ("LEFT", "RIGHT"),
        ("RIGHT", "FAR"),
        ("FAR", "LEFT"),
        ("LEFT", "FAR"),
        ("FAR", "RIGHT"),
        ("RIGHT", "LEFT"),
    ]
    passes = [_p(i + 1, s, d, 2.0 * i) for i, (s, d) in enumerate(seq)]
    r = drill_report(passes, 30.0, 3)
    assert r["triangle"]["full_rotations"] == 2
    assert r["triangle"]["clockwise_passes"] == 3
    assert r["triangle"]["far_involvement_pct"] == 66.7
    assert set(r["players"]) == {"LEFT", "RIGHT", "FAR"}


def test_empty_log():
    r = drill_report([], 10.0, 2)
    assert r["rallies"]["count"] == 0 and r["balance"]["most_used"] is None


def test_state_machine_records_hold_and_breakdowns():
    sm = PassStateMachine(debounce_frames=1, timeout_sec=1.0)
    sm.update("LEFT", 0.0)
    sm.update("LEFT", 0.8)  # LEFT keeps it 0.8 s
    ev = sm.update("RIGHT", 1.2)
    assert ev and abs(ev.hold_sec - 0.8) < 1e-9
    sm.update(None, 3.0)  # no possession for > 1 s -> breakdown
    assert sm.breakdowns == [1.2]


def test_ball_travel_positions_and_ratings(tmp_path):
    import numpy as np

    from drills.drill_metrics import (
        FrameSample,
        ball_travel_times,
        position_stats,
        rate_players,
        render_heatmaps,
    )

    left, right = (100, 100, 140, 200), (600, 100, 640, 200)
    track = []
    for i in range(60):  # 30 fps, 2 s
        t = i / 30
        if t < 0.5:
            ball = (120, 190)  # at LEFT's feet
        elif t < 1.5:
            ball = (120 + (t - 0.5) * 500, 190)  # rolling across
        else:
            ball = (620, 190)  # at RIGHT's feet
        track.append(FrameSample(t, ball, [("LEFT", left), ("RIGHT", right)]))
    passes = [_p(1, "LEFT", "RIGHT", 1.6)]
    flight = ball_travel_times(track, passes)[0]
    assert 0.8 < flight < 1.2  # left the passer ~0.5 s, reached the receiver ~1.4 s

    pos = position_stats(track, 800, 400)
    assert pos["LEFT"]["stability"] == 100  # never moved
    paths = render_heatmaps(track, np.zeros((400, 800, 3), np.uint8), tmp_path, pos)
    assert (tmp_path / paths["ball"]).exists() and (
        tmp_path / paths["players"]
    ).exists()

    passes[0]["ball_travel_sec"] = flight
    r = drill_report(passes, 2.0, 2, positions=pos)
    assert r["ball_travel"]["measured_passes"] == 1
    assert r["players"]["LEFT"]["avg_ball_travel_sec"] == round(flight, 2)
    ratings = r["ratings"]
    assert set(ratings) == {"LEFT", "RIGHT"}
    assert 0 <= ratings["LEFT"]["rating"] <= 10
    assert "pass_speed" in ratings["LEFT"]["parts"]
    assert "pass_speed" not in ratings["RIGHT"]["parts"]  # made no passes
    assert rate_players({}, {}, 2) == {}
