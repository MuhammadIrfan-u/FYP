"""Ball tracker: no teleports, no mid-air reversals, recovers from a false lock."""

import numpy as np

from app.services.ball_tracker import BallTracker

W, H = 1000, 1000
FPS = 10.0


def ball(x_px, y_px, conf=0.8):
    return {
        "class": "football",
        "confidence": conf,
        "x": x_px / 10 - 0.5,
        "y": y_px / 10 - 0.5,
        "w": 1.0,
        "h": 1.0,
    }


def player(x_px, feet_y_px, h_px=180):
    return {
        "class": "player",
        "confidence": 0.9,
        "x": (x_px - 20) / 10,
        "y": (feet_y_px - h_px) / 10,
        "w": 4.0,
        "h": h_px / 10,
    }


class Scale10:
    """Calibration: 10 px = 1 m everywhere."""

    def image_to_pitch(self, pts):
        return np.asarray(pts, float).reshape(-1, 2) / 10.0


def kept_ball(out):
    b = [d for d in out if d["class"] == "football"]
    assert len(b) <= 1
    return None if not b else ((b[0]["x"] + 0.5) * 10, (b[0]["y"] + 0.5) * 10)


def test_teleport_is_rejected_and_real_ball_kept():
    bt = BallTracker(mapper=Scale10())
    for i in range(5):  # ball rolling right at 10 m/s (10 px/frame*10fps... 100 px/s)
        bt.filter([ball(100 + 10 * i, 500)], i / FPS, W, H)
    # A higher-confidence "ball" 80 m away appears next frame: impossible.
    out = bt.filter([ball(900, 500, conf=0.95), ball(150, 500, conf=0.4)], 0.5, W, H)
    assert kept_ball(out) == (150.0, 500.0)


def test_mid_air_reversal_rejected_without_player():
    bt = BallTracker(mapper=Scale10())
    # Moving right at 20 m/s (200 px/s).
    for i in range(5):
        bt.filter([ball(100 + 20 * i, 500)], i / FPS, W, H)
    # Next frame it "is" 2 m back the other way, far from any player.
    out = bt.filter([ball(160, 500)], 0.5, W, H)
    assert kept_ball(out) is None


def test_reversal_allowed_at_a_players_feet():
    bt = BallTracker(mapper=Scale10())
    for i in range(5):
        bt.filter([ball(100 + 20 * i, 500), player(185, 505)], i / FPS, W, H)
    # Player at x=185 kicks it back: once it has left the foot zone, the
    # reversal next to a player is a real touch.
    bt.filter([ball(160, 500), player(185, 505)], 0.5, W, H)  # still on the feet
    out = bt.filter([ball(140, 500), player(185, 505)], 0.6, W, H)
    assert kept_ball(out) == (140.0, 500.0)


def test_switches_to_consistent_newcomer_after_false_lock():
    bt = BallTracker(mapper=Scale10(), switch_after=4)
    bt.filter([ball(100, 100, conf=0.9)], 0.0, W, H)  # false ball locked first
    t = 0.1
    kept = None
    for i in range(6):  # the real ball, far away, keeps showing up consistently
        kept = kept_ball(bt.filter([ball(800 + 5 * i, 800)], t, W, H))
        t += 0.1
    assert kept is not None and kept[0] >= 800


def test_reacquires_after_being_lost():
    bt = BallTracker(mapper=Scale10(), lost_reset_sec=1.5)
    bt.filter([ball(100, 100)], 0.0, W, H)
    out = bt.filter([ball(900, 900)], 2.0, W, H)  # 2 s later, anywhere is fine
    assert kept_ball(out) == (900.0, 900.0)


def test_uncalibrated_uses_player_height_scale():
    bt = BallTracker()  # no mapper: 180 px tall players -> 100 px per metre
    for i in range(3):
        bt.filter([ball(100 + 30 * i, 500), player(600, 505)], i / FPS, W, H)
    # 700 px in 0.1 s = 7 m in 0.1 s = 70 m/s -> rejected.
    out = bt.filter([ball(860, 500), player(600, 505)], 0.3, W, H)
    assert kept_ball(out) is None


def test_keeps_non_ball_detections_and_only_one_ball():
    bt = BallTracker(mapper=Scale10())
    out = bt.filter(
        [ball(100, 100, 0.5), ball(400, 400, 0.9), player(300, 300)], 0.0, W, H
    )
    assert sum(d["class"] == "player" for d in out) == 1
    assert kept_ball(out) == (400.0, 400.0)


# --- shoe false positives -----------------------------------------------------


def shoe(x_px, y_px, w_px=30, h_px=12, conf=0.7):
    return {
        "class": "football",
        "confidence": conf,
        "x": (x_px - w_px / 2) / 10,
        "y": (y_px - h_px / 2) / 10,
        "w": w_px / 10,
        "h": h_px / 10,
    }


def test_elongated_box_on_feet_is_rejected_as_shoe():
    bt = BallTracker(mapper=Scale10())
    out = bt.filter([shoe(500, 495), player(500, 505)], 0.0, W, H)
    assert kept_ball(out) is None and bt.shoes_rejected == 1


def test_never_starts_tracking_on_a_round_feet_sighting():
    bt = BallTracker(mapper=Scale10())
    # Round, ball-sized box on a player's feet, nothing else: could be a shoe.
    out = bt.filter([ball(500, 495), player(500, 505)], 0.0, W, H)
    assert kept_ball(out) is None
    # A clear ball elsewhere starts the track instead, even with lower confidence.
    out = bt.filter(
        [ball(500, 495, 0.9), ball(200, 800, 0.5), player(500, 505)], 0.1, W, H
    )
    assert kept_ball(out) == (200.0, 800.0)


def test_shoe_of_another_player_does_not_steal_the_ball():
    bt = BallTracker(mapper=Scale10())
    for i in range(4):  # ball rolling slowly in open space
        bt.filter([ball(200 + 5 * i, 800), player(500, 505)], i / FPS, W, H)
    # Next frame: the real ball is missed, a shoe-ish detection on a far player.
    out = bt.filter([ball(500, 495, conf=0.95), player(500, 505)], 0.4, W, H)
    assert kept_ball(out) is None


def test_ball_received_at_feet_and_dribbled_is_kept():
    bt = BallTracker(mapper=Scale10())
    # Pass travelling right at 15 m/s towards a player whose feet are at x=500.
    xs = [380, 410, 440, 470]
    for i, x in enumerate(xs):
        bt.filter([ball(x, 500), player(500, 505)], i / FPS, W, H)
    # Reception: the ball arrives on its path, inside the receiver's foot zone.
    assert kept_ball(bt.filter([ball(495, 500), player(500, 505)], 0.4, W, H))
    # Dribble: ball and player move together at ~5 m/s.
    for k in range(1, 4):
        out = bt.filter(
            [ball(495 + 5 * k, 500), player(500 + 5 * k, 505)], 0.4 + k / FPS, W, H
        )
        assert kept_ball(out) == (495.0 + 5 * k, 500.0)


def test_ball_steadily_at_feet_from_the_start_is_eventually_tracked():
    bt = BallTracker(mapper=Scale10(), suspect_confirm=6)
    kept = [
        kept_ball(bt.filter([ball(500, 495), player(500, 505)], i / FPS, W, H))
        for i in range(8)
    ]
    assert kept[:5] == [None] * 5  # not trusted straight away (could be a shoe)
    assert kept[5] == (500.0, 495.0) and kept[7] == (500.0, 495.0)


def test_flickering_shoe_hopping_between_players_is_never_tracked():
    bt = BallTracker(mapper=Scale10(), suspect_confirm=6)
    people = [player(200, 505), player(800, 505)]
    for i in range(12):  # appears on alternating players' feet
        x = 200 if i % 2 else 800
        out = bt.filter([ball(x, 495), *people], i / FPS, W, H)
        assert kept_ball(out) is None
