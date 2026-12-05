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


def test_debounce_is_time_based():
    from drills.passing_drill import DrillConfig, debounce_for

    cfg = DrillConfig(debounce_sec=0.4)
    assert debounce_for(DrillConfig(), 60) == 12  # 0.2 s default
    assert debounce_for(cfg, 60) == 24 and debounce_for(cfg, 25) == 10
    assert debounce_for(cfg, 60, stride=2) == 12  # counts analysed frames
    assert debounce_for(DrillConfig(debounce_sec=None, debounce_frames=4), 60) == 4


def test_triangle_roles_from_positions_not_a_line():
    from drills.passing_drill import Detection, TriangleZones

    def p(cx, y2, conf=0.9, cls="player"):
        return Detection(cls, conf, (cx - 20, y2 - 150, cx + 20, y2))

    tri = TriangleZones()
    # Middle player stands *lower* in the frame than the outer two: a FAR line
    # would miss him, ordering does not.
    left, mid, right = p(150, 380), p(450, 400), p(750, 380)
    roles = tri.assign([right, left, mid], 900)
    assert (roles[id(left)], roles[id(mid)], roles[id(right)]) == (LEFT, FAR, RIGHT)

    # Duplicate box for the same person (player + player_with_ball) is one person.
    dup = p(452, 400, 0.8, "player_with_ball")
    roles = tri.assign([left, mid, dup, right], 900)
    assert roles[id(dup)] == FAR and roles[id(right)] == RIGHT

    # Only two visible: roles kept by nearest remembered spot.
    roles = tri.assign([p(455, 400), p(745, 380)], 900)
    assert sorted(roles.values()) == sorted([FAR, RIGHT])

    # Before all three were ever seen: thirds of the frame.
    fresh = TriangleZones()
    assert list(fresh.assign([p(450, 300)], 900).values()) == [FAR]


def test_ball_position_decides_possession_not_the_label():
    from drills.passing_drill import BallPossession, Detection

    cfg = DrillConfig(num_players=3, possession="ball", ball_near_ratio=1.2)
    left = Detection("player_with_ball", 0.9, (100, 200, 140, 350))
    mid = Detection("player_with_ball", 0.9, (430, 150, 460, 260))  # label on 2 people
    zones = {id(left): LEFT, id(mid): FAR}
    hold = BallPossession(cfg)
    # Ball resting at LEFT's feet -> LEFT, despite FAR also being labelled.
    assert hold([left, mid], zones, (125, 345), 0.0, 900) is left
    assert hold([left, mid], zones, (125, 345), 0.1, 900) is left
    # Ball rolling fast past FAR's feet -> nobody (in flight).
    roll = BallPossession(cfg)
    roll([left, mid], zones, (300, 260), 0.0, 900)
    assert roll([left, mid], zones, (445, 258), 0.1, 900) is None
    # Ball not seen: label used only if it points at one player.
    assert BallPossession(cfg)([left, mid], zones, None, 0.0, 900) is None
    assert BallPossession(cfg)([left], zones, None, 0.0, 900) is left


def test_merged_possession_combines_ball_and_label():
    from drills.passing_drill import BallPossession, Detection

    cfg = DrillConfig(num_players=3)  # merged is the default
    left = Detection("player", 0.9, (100, 200, 140, 350))  # model: no ball
    mid = Detection("player_with_ball", 0.95, (430, 150, 460, 260))  # model: has ball
    zones = {id(left): LEFT, id(mid): FAR}
    # Ball resting at LEFT's feet outweighs the label on FAR.
    assert BallPossession(cfg)([left, mid], zones, (125, 345), 0.0, 900) is left
    # Ball not seen: the label decides.
    assert BallPossession(cfg)([left, mid], zones, None, 0.0, 900) is mid
    # Two players labelled about equally and no ball: too close to call.
    twin = Detection("player_with_ball", 0.93, (100, 200, 140, 350))
    zones2 = {id(twin): LEFT, id(mid): FAR}
    assert BallPossession(cfg)([twin, mid], zones2, None, 0.0, 900) is None
    # Ball rolling fast past FAR: nobody.
    roll = BallPossession(cfg)
    roll([left, mid], zones, (300, 260), 0.0, 900)
    assert roll([left, mid], zones, (445, 258), 0.1, 900) is None


def test_ball_in_front_of_player_is_not_at_feet():
    from drills.passing_drill import BallPos, Detection, ball_at_feet_depth

    cfg = DrillConfig(num_players=3)
    far = Detection("player", 0.9, (100, 100, 140, 220))  # 120 px tall, feet at y=220
    assert ball_at_feet_depth(
        far, BallPos(120, 215, 18), cfg
    )  # at the feet, normal size
    assert not ball_at_feet_depth(
        far, BallPos(120, 280, 18), cfg
    )  # rolling in front (lower)
    assert not ball_at_feet_depth(
        far, BallPos(120, 218, 30), cfg
    )  # too big = nearer camera
