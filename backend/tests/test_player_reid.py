"""Re-identification in the pass detector's player tracker (synthetic frames)."""

import numpy as np

from app.services.pass_detection import (
    _PlayerTracker,
    appearance_distance,
    appearance_embedding,
)

W, H = 640, 360
RED, BLUE, GREEN = (40, 40, 220), (220, 60, 40), (40, 200, 40)  # BGR jerseys


def _frame(players):
    """players: [(cx, cy, colour)] -> grey frame with a 30x80 box per player."""
    f = np.full((H, W, 3), 110, np.uint8)
    for cx, cy, col in players:
        f[int(cy - 40) : int(cy + 40), int(cx - 15) : int(cx + 15)] = col
    return f


def _boxes(players):
    return [(cx, cy, 30.0, 80.0) for cx, cy, _ in players]


def _step(tr, players):
    return tr.update(_boxes(players), frame=_frame(players))


def test_embedding_tells_jerseys_apart():
    f = _frame([(100, 150, RED), (300, 150, BLUE), (500, 150, RED)])
    red1 = appearance_embedding(f, (100, 150, 30, 80))
    blue = appearance_embedding(f, (300, 150, 30, 80))
    red2 = appearance_embedding(f, (500, 150, 30, 80))
    assert appearance_distance(red1, red2) < 0.1
    assert appearance_distance(red1, blue) > 0.6
    assert appearance_embedding(f, (-50, -50, 2, 2)) is None


def test_hidden_player_gets_old_id_back():
    tr = _PlayerTracker(max_age_frames=3)
    a = _step(tr, [(100, 150, RED), (400, 150, BLUE)])
    red_id, blue_id = a
    for _ in range(20):  # red hidden (behind someone / out of view) for 20 frames
        _step(tr, [(400, 150, BLUE)])
    assert red_id in tr.lost
    back = _step(tr, [(160, 150, RED), (400, 150, BLUE)])  # reappears nearby
    assert back == [red_id, blue_id] and tr.reidentified == 1


def test_new_player_with_other_jersey_gets_new_id():
    tr = _PlayerTracker(max_age_frames=3)
    (red_id,) = _step(tr, [(100, 150, RED)])
    for _ in range(10):
        _step(tr, [])
    (new_id,) = _step(tr, [(120, 150, GREEN)])
    assert new_id != red_id and tr.reidentified == 0


def test_lost_player_too_far_away_is_not_reused():
    tr = _PlayerTracker(max_age_frames=3, reid_speed_heights_per_frame=0.05)
    (red_id,) = _step(tr, [(50, 150, RED)])
    for _ in range(5):
        _step(tr, [])
    (other,) = _step(tr, [(600, 150, RED)])  # 550 px away after a few frames
    assert other != red_id


def test_two_lost_lookalikes_are_ambiguous_so_no_reuse():
    tr = _PlayerTracker(max_age_frames=3)
    r1, r2 = _step(tr, [(200, 150, RED), (260, 150, RED)])  # teammates
    for _ in range(10):
        _step(tr, [])
    (back,) = _step(tr, [(230, 150, RED)])  # which one? can't tell
    assert back not in (r1, r2)


def test_crossing_players_keep_their_ids():
    tr = _PlayerTracker(max_age_frames=3)
    ids0 = _step(tr, [(200, 150, RED), (260, 150, BLUE)])
    # They walk past each other, 12 px per frame.
    for k in range(1, 8):
        ids = _step(tr, [(200 + 12 * k, 150, RED), (260 - 12 * k, 150, BLUE)])
    assert ids == ids0


def test_without_frames_it_is_the_plain_tracker():
    tr = _PlayerTracker(max_age_frames=3)
    (a,) = tr.update([(100, 150, 30, 80)])
    for _ in range(10):
        tr.update([])
    (b,) = tr.update([(105, 150, 30, 80)])
    assert a != b and not tr.lost  # no signature -> forgotten, as before
