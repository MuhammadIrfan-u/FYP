from drills.passing_drill import (
    FAR,
    LEFT,
    RIGHT,
    Detection,
    DrillConfig,
    PassStateMachine,
    classify_zone,
    normalize_class,
    pick_possessor,
)

W, H = 1280, 720


def feed(sm, zones, fps=30.0, t0=0.0):
    events = []
    for i, z in enumerate(zones):
        e = sm.update(z, t0 + i / fps)
        if e:
            events.append(e)
    return events


def test_zone_assignment_two_and_three_players():
    two = DrillConfig(num_players=2)
    three = DrillConfig(num_players=3)
    assert classify_zone((100, 300, 200, 700), W, H, two) == LEFT
    assert classify_zone((900, 300, 1000, 700), W, H, two) == RIGHT
    far_box = (600, 200, 640, 400)  # feet at y=400 < 0.65*720
    assert classify_zone(far_box, W, H, two) == LEFT  # no FAR in 2-player mode
    assert classify_zone(far_box, W, H, three) == FAR
    assert classify_zone((900, 300, 1000, 700), W, H, three) == RIGHT
    # Optional height constraint: tall box above the line is not FAR.
    strict = DrillConfig(num_players=3, far_max_height_ratio=0.2)
    assert classify_zone((600, 100, 640, 450), W, H, strict) == LEFT
    assert (
        classify_zone(
            far_box, W, H, DrillConfig(num_players=3, far_max_height_ratio=0.3)
        )
        == FAR
    )


def test_run_inference_maps_best5_classes_and_drops_ball_and_goal():
    from types import SimpleNamespace

    import numpy as np

    from drills.passing_drill import run_inference

    class T:  # minimal tensor stand-in
        def __init__(self, a):
            self.a = np.asarray(a, dtype=float)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    boxes = SimpleNamespace(
        xyxy=T([[0, 0, 10, 10]] * 4), conf=T([0.9, 0.8, 0.7, 0.6]), cls=T([0, 1, 2, 3])
    )

    class FakeModel:
        def __init__(self):
            self.names = {
                0: "football",
                1: "football goal",
                2: "player",
                3: "player with ball",
            }

        def __call__(self, *a, **k):
            return [SimpleNamespace(boxes=boxes)]

    dets = run_inference(FakeModel(), None, DrillConfig())
    assert [d.cls for d in dets] == ["player", "player_with_ball"]
    assert DrillConfig().model_path.endswith("best_5.pt")


def test_pick_highest_confidence_possessor():
    dets = [
        Detection("player", 0.99, (0, 0, 1, 1)),
        Detection("player_with_ball", 0.6, (0, 0, 1, 1)),
        Detection("player_with_ball", 0.8, (900, 0, 1000, 1)),
    ]
    assert pick_possessor(dets).conf == 0.8
    assert pick_possessor([Detection("player", 0.9, (0, 0, 1, 1))]) is None
    assert normalize_class("player with ball") == "player_with_ball"


def test_back_and_forth_passes_with_travel_time():
    sm = PassStateMachine(debounce_frames=4, timeout_sec=3.0)
    zones = [LEFT] * 10 + [None] * 15 + [RIGHT] * 10 + [None] * 15 + [LEFT] * 10
    events = feed(sm, zones)
    assert [e.direction for e in events] == ["LEFT -> RIGHT", "RIGHT -> LEFT"]
    assert sm.last_possessor == LEFT
    # Release at frame 9, reception starts at frame 25 -> 16 frames.
    assert abs(events[0].travel_sec - 16 / 30) < 1e-9
    assert sm.counts["LEFT -> RIGHT"] == 1


def test_debounce_ignores_flicker():
    sm = PassStateMachine(debounce_frames=4)
    events = feed(
        sm, [LEFT] * 6 + [RIGHT] * 3 + [LEFT] * 3 + [RIGHT, None, RIGHT, RIGHT, RIGHT]
    )
    assert events == []
    assert sm.last_possessor == LEFT


def test_timeout_resets_possessor():
    sm = PassStateMachine(debounce_frames=4, timeout_sec=3.0)
    events = feed(sm, [LEFT] * 6 + [None] * 100 + [RIGHT] * 6)  # 3.3 s gap
    assert events == []
    assert sm.last_possessor == RIGHT
    # A short gap (< timeout) still counts as a pass.
    events = feed(sm, [None] * 30 + [LEFT] * 6, t0=112 / 30)  # 1 s gap, clock continues
    assert [e.direction for e in events] == ["RIGHT -> LEFT"]


def test_three_player_all_six_directions():
    sm = PassStateMachine(debounce_frames=4)
    order = [LEFT, FAR, RIGHT, LEFT, RIGHT, FAR, LEFT]
    zones = []
    for z in order:
        zones += [z] * 6 + [None] * 5
    events = feed(sm, zones)
    assert [e.direction for e in events] == [
        "LEFT -> FAR",
        "FAR -> RIGHT",
        "RIGHT -> LEFT",
        "LEFT -> RIGHT",
        "RIGHT -> FAR",
        "FAR -> LEFT",
    ]
    assert len(sm.counts) == 6 and sum(sm.counts.values()) == 6
