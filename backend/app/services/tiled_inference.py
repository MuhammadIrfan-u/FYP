"""Tiled YOLO inference (sliced detection) for full-field and panorama video.

The main model was trained on 640x640 images, so a whole 4096x1080 panorama
shrunk to 640 px makes far players ~6 px tall. Instead every frame is run as:

1. **Tiles** - a grid of square tiles at the model's training size
   (``imgsz``, 640), overlapping by ``TILE_OVERLAP`` so an object near a tile
   boundary is seen whole in at least one tile. A frame no larger than one tile
   is a single tile. One extra **full-frame pass** (letterboxed to ``imgsz``)
   catches objects bigger than the overlap, e.g. players close to the camera.
2. **Inference** on every tile.
3. **Back to frame coordinates** - each tile's (x0, y0) offset is added to its boxes.
4. **Boundary artifacts** - a box touching an *inner* tile edge is probably cut
   off, so its score is multiplied by ``EDGE_PENALTY``; the whole box from the
   neighbouring tile then wins the merge.
5. **Merge duplicates** - class-wise greedy NMS that also merges a box mostly
   contained in a better one (a cut-off copy), keeping the highest-scoring box.
6. **Confidence filter** - per-class thresholds on the final (adjusted) score.

Step 7 (tracking over time and per-frame logs) happens downstream in
``team_possession`` / ``match_analytics`` / ``video_annotator``.

Output detections use the same format as ``main.parse_detections`` (percent of frame).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from app import model_config

CLASS_KEYS = model_config.COUNTED_CLASSES
WIDE_ASPECT = 1.9  # kept for callers; tiling now applies to any frame > 1 tile
TILE_OVERLAP = 0.2  # fraction of the tile shared with each neighbour
EDGE_PENALTY = 0.6  # score multiplier for boxes cut by an inner tile edge
EDGE_MARGIN_PX = 3
NMS_IOU = 0.5
CONTAIN_RATIO = 0.7  # intersection / smaller-box area that counts as a duplicate


def _axis_starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    stride = tile * (1.0 - overlap)
    n = math.ceil((length - tile) / stride) + 1
    step = (length - tile) / (n - 1)
    return [round(i * step) for i in range(n)]


def tile_grid(
    width: int, height: int, tile: int = 640, overlap: float = TILE_OVERLAP
) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) tiles of ``tile`` px covering the frame with overlap."""
    tw, th = min(tile, width), min(tile, height)
    return [
        (x, y, x + tw, y + th)
        for y in _axis_starts(height, th, overlap)
        for x in _axis_starts(width, tw, overlap)
    ]


def tile_windows(width: int, height: int, tile: int = 640) -> list[tuple[int, int]]:
    """Distinct horizontal (x0, x1) spans of the tile grid."""
    return sorted({(x0, x1) for x0, _y0, x1, _y1 in tile_grid(width, height, tile)})


def _threshold_for(
    cls_name: str,
    cls_id: int,
    default: float,
    class_confidences: dict[str, float] | None,
) -> float:
    if class_confidences:
        for k, v in class_confidences.items():
            if k.lower().strip() == cls_name.lower().strip() or str(k) == str(cls_id):
                return float(v)
    return default


def _np(a: Any) -> np.ndarray:
    return a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)


def _run(model: Any, img: np.ndarray, imgsz: int, conf: float):
    results = model(img, imgsz=imgsz, conf=conf, verbose=False)
    if not results:
        return []
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    if hasattr(r.boxes, "xyxy"):
        return list(
            zip(_np(r.boxes.xyxy), _np(r.boxes.conf), _np(r.boxes.cls), strict=False)
        )
    # Per-box objects (e.g. iterating a Boxes object, or simple stand-ins).
    ih, iw = img.shape[:2]
    out = []
    for box in r.boxes:
        if hasattr(box, "xyxy"):
            xyxy = [float(v) for v in _np(box.xyxy).reshape(-1)[:4]]
        else:
            cx, cy, bw, bh = (float(v) for v in _np(box.xywhn).reshape(-1)[:4])
            xyxy = [
                (cx - bw / 2) * iw,
                (cy - bh / 2) * ih,
                (cx + bw / 2) * iw,
                (cy + bh / 2) * ih,
            ]
        out.append(
            (
                xyxy,
                float(_np(box.conf).reshape(-1)[0]),
                int(_np(box.cls).reshape(-1)[0]),
            )
        )
    return out


def collect_tile_boxes(
    model: Any,
    frame: np.ndarray,
    imgsz: int,
    min_conf: float,
    full_frame_pass: bool = True,
) -> tuple[list[list[float]], list[float], list[int]]:
    """Steps 1-4: raw boxes (frame px), adjusted scores and class ids."""
    h, w = frame.shape[:2]
    tiles = tile_grid(w, h, imgsz)
    boxes: list[list[float]] = []
    scores: list[float] = []
    classes: list[int] = []
    # Edge boxes are down-weighted, so ask the model for slightly weaker boxes.
    query_conf = min_conf * EDGE_PENALTY if len(tiles) > 1 else min_conf
    for x0, y0, x1, y1 in tiles:
        tw, th = x1 - x0, y1 - y0
        for (bx1, by1, bx2, by2), c, k in _run(
            model, frame[y0:y1, x0:x1], imgsz, query_conf
        ):
            cut = (
                (x0 > 0 and bx1 <= EDGE_MARGIN_PX)
                or (x1 < w and bx2 >= tw - EDGE_MARGIN_PX)
                or (y0 > 0 and by1 <= EDGE_MARGIN_PX)
                or (y1 < h and by2 >= th - EDGE_MARGIN_PX)
            )
            boxes.append(
                [float(bx1) + x0, float(by1) + y0, float(bx2) + x0, float(by2) + y0]
            )
            scores.append(float(c) * (EDGE_PENALTY if cut else 1.0))
            classes.append(int(k))
    if full_frame_pass and len(tiles) > 1:
        for (bx1, by1, bx2, by2), c, k in _run(model, frame, imgsz, min_conf):
            boxes.append([float(bx1), float(by1), float(bx2), float(by2)])
            scores.append(float(c))
            classes.append(int(k))
    return boxes, scores, classes


def merge_duplicates(
    boxes: list[list[float]],
    scores: list[float],
    classes: list[int],
    iou_thr: float = NMS_IOU,
    contain_thr: float = CONTAIN_RATIO,
) -> list[int]:
    """Step 5: class-wise greedy NMS; also suppresses boxes mostly inside a kept one."""
    if not boxes:
        return []
    b = np.asarray(boxes, dtype=float)
    s = np.asarray(scores, dtype=float)
    c = np.asarray(classes)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    keep: list[int] = []
    for cls in np.unique(c):
        idx = np.where(c == cls)[0]
        idx = idx[np.argsort(-s[idx])]
        while idx.size:
            i, rest = idx[0], idx[1:]
            keep.append(int(i))
            if not rest.size:
                break
            ix1 = np.maximum(b[i, 0], b[rest, 0])
            iy1 = np.maximum(b[i, 1], b[rest, 1])
            ix2 = np.minimum(b[i, 2], b[rest, 2])
            iy2 = np.minimum(b[i, 3], b[rest, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
            contain = inter / np.maximum(np.minimum(area[i], area[rest]), 1e-9)
            idx = rest[(iou < iou_thr) & (contain < contain_thr)]
    keep.sort(key=lambda i: -scores[i])
    return keep


def detect_frame(
    model: Any,
    frame: np.ndarray,
    conf_threshold: float = 0.25,
    class_confidences: dict[str, float] | None = None,
    imgsz: int = model_config.INFER_IMGSZ,
    names: dict[int, str] | None = None,
    id_prefix: str = "det",
    allowed_classes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Tiled inference on one frame -> ``{"detections", "class_counts"}``."""
    h, w = frame.shape[:2]
    min_conf = conf_threshold
    if class_confidences:
        try:
            min_conf = min(
                conf_threshold, *[float(v) for v in class_confidences.values()]
            )
        except (TypeError, ValueError):
            pass

    names = names if names is not None else (getattr(model, "names", {}) or {})
    allowed = {a.lower().strip() for a in allowed_classes} if allowed_classes else None
    boxes, scores, classes = collect_tile_boxes(model, frame, imgsz, min_conf)
    keep = merge_duplicates(boxes, scores, classes)

    detections = []
    class_counts = dict.fromkeys(CLASS_KEYS, 0)
    stamp = int(time.time() * 1000) % 100000
    for out_idx, i in enumerate(keep):
        cls_id = classes[i]
        cls_name = (
            names.get(cls_id, f"class_{cls_id}")
            if isinstance(names, dict)
            else str(cls_id)
        )
        if allowed is not None and cls_name.lower().strip() not in allowed:
            continue
        # Step 6: per-class confidence filter on the adjusted score.
        if scores[i] < _threshold_for(
            cls_name, cls_id, conf_threshold, class_confidences
        ):
            continue
        x1b, y1b, x2b, y2b = boxes[i]
        x1b, x2b = max(0.0, x1b), min(float(w), x2b)
        y1b, y2b = max(0.0, y1b), min(float(h), y2b)
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        detections.append(
            {
                "id": f"{id_prefix}-{out_idx}-{stamp}",
                "class": cls_name,
                "label": cls_name.capitalize(),
                "confidence": round(scores[i], 3),
                "x": round(x1b / w * 100.0, 3),
                "y": round(y1b / h * 100.0, 3),
                "w": round((x2b - x1b) / w * 100.0, 3),
                "h": round((y2b - y1b) / h * 100.0, 3),
            }
        )
    return {"detections": detections, "class_counts": class_counts}
