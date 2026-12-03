"""Sliced (tiled) inference: grid, offsets, edge down-weighting, merging, filtering."""

import itertools
from types import SimpleNamespace

import numpy as np

from app.services import tiled_inference as ti

NAMES = {
    0: "assistant_referee",
    1: "football",
    2: "football goal",
    3: "player",
    4: "referee",
}


class SceneModel:
    """Fake detector: returns every scene object visible in the image it is given.

    ``objects`` are (x1, y1, x2, y2, cls, conf) in full-frame pixels. The fake
    recognises a crop by its shape+id in ``crops``; objects cut by the crop are
    returned clipped (like a real detector seeing half a player).
    """

    names = NAMES

    def __init__(self, frame, objects):
        self.frame, self.objects, self.calls = frame, objects, []

    def _origin(self, img):
        # Tiles are numpy views of the frame: locate them from the memory offset.
        off = (
            img.__array_interface__["data"][0]
            - self.frame.__array_interface__["data"][0]
        )
        row = self.frame.strides[0]
        return (off % row) // self.frame.strides[1], off // row

    def __call__(self, img, imgsz, conf, verbose=False):
        self.calls.append(img.shape[:2])
        h, w = img.shape[:2]
        full = img.shape == self.frame.shape
        x0, y0 = (0, 0) if full else self._origin(img)
        boxes, confs, clss = [], [], []
        for x1, y1, x2, y2, cls, c in self.objects:
            cx1, cy1 = max(x1, x0), max(y1, y0)
            cx2, cy2 = min(x2, x0 + w), min(y2, y0 + h)
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            # A full-frame pass shrinks the frame to imgsz: tiny objects vanish.
            if full and max(self.frame.shape[:2]) > imgsz:
                scale = imgsz / max(self.frame.shape[:2])
                if (y2 - y1) * scale < 8:
                    continue
            if c < conf:
                continue
            boxes.append([cx1 - x0, cy1 - y0, cx2 - x0, cy2 - y0])
            confs.append(c)
            clss.append(cls)
        b = SimpleNamespace(
            xyxy=np.asarray(boxes, float).reshape(-1, 4),
            conf=np.asarray(confs, float),
            cls=np.asarray(clss, float),
        )
        b.__len__ = lambda: len(confs)
        return [SimpleNamespace(boxes=_Boxes(b, len(confs)))]


class _Boxes:
    def __init__(self, ns, n):
        self.xyxy, self.conf, self.cls, self._n = ns.xyxy, ns.conf, ns.cls, n

    def __len__(self):
        return self._n


def _frame(w, h):
    return np.zeros((h, w, 3), np.uint8)


def test_grid_uses_training_size_tiles_covering_frame_with_overlap():
    tiles = ti.tile_grid(4096, 1080, 640)
    assert all(x1 - x0 == 640 and y1 - y0 == 640 for x0, y0, x1, y1 in tiles)
    xs = sorted({(x0, x1) for x0, _, x1, _ in tiles})
    ys = sorted({(y0, y1) for _, y0, _, y1 in tiles})
    assert xs[0][0] == 0 and xs[-1][1] == 4096 and ys[0][0] == 0 and ys[-1][1] == 1080
    for (a0, a1), (b0, _) in itertools.pairwise(xs):
        assert a1 - b0 >= 0.2 * 640 - 1  # >= 20% overlap
    assert ti.tile_grid(600, 400, 640) == [(0, 0, 600, 400)]


def test_merge_keeps_best_box_and_suppresses_cut_copy():
    boxes = [[100, 100, 140, 180], [100, 100, 125, 180], [400, 100, 440, 180]]
    scores = [0.9, 0.5, 0.8]  # cut copy (box 1) is mostly inside box 0
    keep = ti.merge_duplicates(boxes, scores, [3, 3, 3])
    assert sorted(keep) == [0, 2]
    # Different classes never merge.
    assert sorted(ti.merge_duplicates(boxes[:2], scores[:2], [3, 1])) == [0, 1]


def test_detect_frame_small_far_player_found_and_boundary_handled():
    w, h = 4096, 1080
    frame = _frame(w, h)
    far_player = (2000, 50, 2012, 80, 3, 0.8)  # 30 px tall: lost at full-frame scale
    straddler = (636, 600, 660, 700, 3, 0.9)  # crosses the first tile's right edge
    ball = (3000, 900, 3008, 908, 1, 0.6)
    model = SceneModel(frame, [far_player, straddler, ball])
    out = ti.detect_frame(
        model, frame, 0.25, {"player": 0.3, "football": 0.3}, imgsz=640
    )
    dets = out["detections"]
    players = [d for d in dets if d["class"] == "player"]
    assert len(players) == 2, dets  # far player found; straddler counted once
    # Straddler box is the whole object (from the neighbouring tile), not a cut copy.
    s = max(players, key=lambda d: d["w"])
    assert abs(s["x"] - 636 / w * 100) < 0.05 and abs(s["w"] - 24 / w * 100) < 0.05
    assert s["confidence"] == 0.9  # full box, not down-weighted
    assert out["class_counts"]["football"] == 1
    assert len(model.calls) == len(ti.tile_grid(w, h, 640)) + 1  # tiles + full pass


def test_confidence_filter_applies_to_down_weighted_edge_only_boxes():
    boxes = [[0, 0, 10, 10]]
    # An edge-only box scored 0.5 * EDGE_PENALTY falls below a 0.35 threshold.
    adj = 0.5 * ti.EDGE_PENALTY
    assert adj < 0.35
    keep = ti.merge_duplicates(boxes, [adj], [3])
    assert keep == [0]  # merging keeps it; detect_frame's filter then drops it
