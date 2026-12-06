"""Referees split from players by kit colour (models without referee classes)."""

import numpy as np

from app.services.team_possession import TeamPossessionTracker

W, H = 800, 400
# Like the real match: white v blue, referee in black, goalkeeper in yellow.
KITS = {
    "white": (235, 235, 235),
    "blue": (200, 90, 30),
    "black": (15, 15, 15),
    "yellow": (0, 220, 240),
}


def _frame(people):
    f = np.full((H, W, 3), (60, 140, 60), np.uint8)  # grass
    dets = []
    for x, y, kit in people:
        x1, y1 = int(x / 100 * W), int(y / 100 * H)
        f[y1 : y1 + 60, x1 : x1 + 20] = (20, 20, 20)  # shorts / legs
        f[y1 : y1 + 30, x1 : x1 + 20] = KITS[kit]  # shirt
        dets.append(
            {"class": "player", "confidence": 0.9, "x": x, "y": y, "w": 2.5, "h": 15.0}
        )
    return f, dets


def _people():
    p = [(10 + 8 * i, 40, "white") for i in range(4)]
    p += [(12 + 8 * i, 60, "blue") for i in range(4)]
    p += [
        (50, 50, "black"),
        (55, 5, "black"),
    ]  # referee mid-pitch, assistant on the line
    return p


def test_referee_kit_is_learned_and_relabelled():
    t = TeamPossessionTracker()
    t.split_officials = True
    classes = []
    for _ in range(8):
        frame, dets = _frame(_people())
        t.process_frame(frame, dets, timestamp=0.0)
        classes.append([d["class"] for d in dets])
    last = classes[-1]
    assert last.count("player") == 8
    assert "referee" in last and "assistant_referee" in last
    assert classes[0].count("player") == 10  # not sure yet on the first frame
    # Officials never get a team or a track.
    frame, dets = _frame(_people())
    t.process_frame(frame, dets, timestamp=0.0)
    for d in dets:
        if d["class"] != "player":
            assert "team_id" not in d


def test_lone_goalkeeper_near_goal_stays_a_player():
    t = TeamPossessionTracker()
    t.split_officials = True
    for _ in range(12):
        people = [(10 + 8 * i, 40, "white") for i in range(4)]
        people += [(12 + 8 * i, 60, "blue") for i in range(4)]
        people += [(2, 45, "yellow")]  # goalkeeper by the left goal
        frame, dets = _frame(people)
        t.process_frame(frame, dets, timestamp=0.0)
    assert all(d["class"] == "player" for d in dets)


def test_split_is_off_for_models_with_referee_classes():
    t = TeamPossessionTracker()
    t.split_officials = False
    for _ in range(8):
        frame, dets = _frame(_people())
        t.process_frame(frame, dets, timestamp=0.0)
    assert all(d["class"] == "player" for d in dets)
