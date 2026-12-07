"""Background jobs for the standalone passing drills (2-player and 3-player)."""

from __future__ import annotations

import csv
import itertools
import json
import logging
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2

from drills.drill_metrics import (
    FrameSample,
    ball_travel_times,
    position_stats,
    rate_players,
    render_heatmaps,
)
from drills.passing_drill import (
    BallPossession,
    DrillConfig,
    PassStateMachine,
    TriangleZones,
    assign_zones,
    debounce_for,
    draw_overlay,
    run_inference_all,
)

try:
    import imageio_ffmpeg

    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # noqa: BLE001
    FFMPEG_EXE = "ffmpeg"

logger = logging.getLogger("drill_jobs")

DRILL_JOBS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def load_model(path: str):
    with _MODEL_LOCK:
        if path not in _MODELS:
            from ultralytics import YOLO

            _MODELS[path] = YOLO(path)
        return _MODELS[path]


class _Encoder:
    """Streams BGR frames to ffmpeg (H.264, browser-playable); falls back to mp4v."""

    def __init__(self, path: Path, fps: float, w: int, h: int):
        self.path, self.proc, self.writer = path, None, None
        try:
            self.proc = subprocess.Popen(
                [
                    FFMPEG_EXE,
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    f"{fps:.3f}",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(path),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self.writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.writer.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait(timeout=120)
        elif self.writer:
            self.writer.release()


def _pass_dict(e) -> dict[str, Any]:
    return {
        "number": e.number,
        "src": e.src,
        "dst": e.dst,
        "direction": e.direction,
        "timestamp": round(e.timestamp, 3),
        "travel_sec": None if e.travel_sec is None else round(e.travel_sec, 3),
        "hold_sec": None if e.hold_sec is None else round(e.hold_sec, 3),
    }


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(x, nd)


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def drill_report(
    passes: list[dict[str, Any]],
    duration_sec: float,
    num_players: int,
    breakdowns: list[float] | None = None,
    positions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Coaching report for a drill, built only from the pass log.

    * per player: passes made / received, share of passes, average time on
      the ball before passing;
    * tempo: passes per minute, gap between passes, consistency score;
    * rallies: unbroken pass sequences (split where the drill broke down);
    * timeline: passes per minute and first-half vs second-half rate (fatigue);
    * balance between directions; for the triangle, full rotations.
    """
    zones = ["LEFT", "RIGHT"] + (["FAR"] if num_players == 3 else [])
    breakdowns = sorted(breakdowns or [])
    n = len(passes)

    players: dict[str, dict[str, Any]] = {}
    for z in zones:
        made = [p for p in passes if p["src"] == z]
        holds = [p["hold_sec"] for p in made if p.get("hold_sec") is not None]
        flights = [
            p["ball_travel_sec"] for p in made if p.get("ball_travel_sec") is not None
        ]
        players[z] = {
            "avg_ball_travel_sec": _r(_mean(flights)),
            "passes_made": len(made),
            "passes_received": sum(1 for p in passes if p["dst"] == z),
            "share_pct": round(100 * len(made) / n, 1) if n else 0.0,
            "avg_hold_sec": _r(_mean(holds)),
            "time_on_ball_sec": round(sum(holds), 2),
        }

    times = [p["timestamp"] for p in passes]
    gaps = [b - a for a, b in itertools.pairwise(times)]
    # Rallies: a breakdown between two passes starts a new rally.
    rallies: list[int] = []
    bi = 0
    for i, t in enumerate(times):
        broke = False
        while bi < len(breakdowns) and breakdowns[bi] < t:
            broke = broke or (i > 0 and breakdowns[bi] >= times[i - 1])
            bi += 1
        if i == 0 or broke:
            rallies.append(1)
        else:
            rallies[-1] += 1
    # Only gaps inside a rally say something about tempo.
    in_rally_gaps: list[float] = []
    idx = 0
    for length in rallies:
        in_rally_gaps += gaps[idx : idx + length - 1]
        idx += length
    mean_gap = _mean(in_rally_gaps)
    consistency = None
    if mean_gap and len(in_rally_gaps) >= 2:
        sd = (
            sum((g - mean_gap) ** 2 for g in in_rally_gaps) / len(in_rally_gaps)
        ) ** 0.5
        consistency = round(100 * max(0.0, 1 - sd / mean_gap))

    minutes = max(1, int(duration_sec // 60) + (1 if duration_sec % 60 else 0))
    per_minute = [0] * minutes
    for t in times:
        per_minute[min(minutes - 1, int(t // 60))] += 1
    half = duration_sec / 2
    first = sum(1 for t in times if t < half)
    second = n - first
    trend = round(100 * (second - first) / first, 1) if first else None

    dirs = (
        ["LEFT -> RIGHT", "RIGHT -> LEFT"]
        if num_players == 2
        else [f"{a} -> {b}" for a in zones for b in zones if a != b]
    )
    dcounts = {d: sum(1 for p in passes if p["direction"] == d) for d in dirs}
    most = max(dcounts, key=dcounts.get) if n else None
    least = min(dcounts, key=dcounts.get) if n else None
    balance = (
        round(100 * dcounts[least] / dcounts[most]) if n and dcounts[most] else None
    )

    report: dict[str, Any] = {
        "players": players,
        "tempo": {
            "passes_per_min": round(60 * n / duration_sec, 1) if duration_sec else 0.0,
            "avg_gap_sec": _r(mean_gap),
            "fastest_gap_sec": _r(min(in_rally_gaps)) if in_rally_gaps else None,
            "slowest_gap_sec": _r(max(in_rally_gaps)) if in_rally_gaps else None,
            "consistency_score": consistency,
        },
        "rallies": {
            "count": len(rallies),
            "longest": max(rallies) if rallies else 0,
            "avg_length": _r(_mean([float(x) for x in rallies]), 1),
            "lengths": rallies,
            "breakdowns": len(breakdowns),
            "breakdown_times": breakdowns,
        },
        "timeline": {
            "passes_per_minute": per_minute,
            "first_half_passes": first,
            "second_half_passes": second,
            "trend_pct": trend,
        },
        "balance": {
            "by_direction": dcounts,
            "most_used": most,
            "least_used": least,
            "balance_pct": balance,
        },
    }
    flights = [
        p["ball_travel_sec"] for p in passes if p.get("ball_travel_sec") is not None
    ]
    report["ball_travel"] = {
        "avg_sec": _r(_mean(flights)),
        "fastest_sec": _r(min(flights)) if flights else None,
        "slowest_sec": _r(max(flights)) if flights else None,
        "measured_passes": len(flights),
        "by_direction": {
            d: _r(
                _mean(
                    [
                        p["ball_travel_sec"]
                        for p in passes
                        if p["direction"] == d and p.get("ball_travel_sec") is not None
                    ]
                )
            )
            for d in dirs
        },
    }
    report["positions"] = positions or {}
    report["ratings"] = rate_players(players, positions or {}, num_players)
    if num_players == 3:
        # Full rotation: 3 passes in a row through all three players, back to start.
        rotations = 0
        i = 0
        while i + 2 < n:
            a, b, c = passes[i], passes[i + 1], passes[i + 2]
            chained = a["dst"] == b["src"] and b["dst"] == c["src"]
            if (
                chained
                and c["dst"] == a["src"]
                and len({a["src"], b["src"], c["src"]}) == 3
            ):
                rotations += 1
                i += 3
            else:
                i += 1
        cw = dcounts["LEFT -> RIGHT"] + dcounts["RIGHT -> FAR"] + dcounts["FAR -> LEFT"]
        report["triangle"] = {
            "full_rotations": rotations,
            "clockwise_passes": cw,
            "anticlockwise_passes": n - cw,
            "far_involvement_pct": round(
                100 * sum(1 for p in passes if "FAR" in (p["src"], p["dst"])) / n,
                1,
            )
            if n
            else 0.0,
        }
    return report


def process_drill_video(
    video_path: Path,
    out_dir: Path,
    cfg: DrillConfig,
    model,
    frame_stride: int = 1,
    max_duration: float | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    write_video: bool = True,
) -> dict[str, Any]:
    """Runs the drill counter over a file and writes video/CSV/JSON into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_duration:
        total = (
            min(total, int(max_duration * fps)) if total else int(max_duration * fps)
        )
    stride = max(1, int(frame_stride))
    debounce_frames = debounce_for(cfg, fps, stride)
    sm = PassStateMachine(debounce_frames, cfg.timeout_sec)
    tri = TriangleZones()
    holder = BallPossession(cfg)
    zones: dict[int, str] = {}
    encoder, idx, dets, possessor = None, 0, [], None
    track: list[FrameSample] = []
    background = None
    frame_wh = (0, 0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (total and idx >= total):
                break
            t = idx / fps
            if idx % stride == 0:
                h, w = frame.shape[:2]
                frame_wh = (w, h)
                if background is None:
                    background = frame.copy()
                dets, ball = run_inference_all(model, frame, cfg)
                zones = assign_zones(dets, w, h, cfg, tri)
                track.append(
                    FrameSample(t, ball, [(zones[id(d)], d.box) for d in dets])
                )
                possessor = holder(dets, zones, ball, t, w)
                zone = zones[id(possessor)] if possessor else None
                event = sm.update(zone, t)
                if event and on_progress:
                    on_progress({"passes": [_pass_dict(p) for p in sm.passes]})
            if write_video:
                draw_overlay(frame, dets, possessor, sm, cfg, zones)
                if encoder is None:
                    h, w = frame.shape[:2]
                    encoder = _Encoder(out_dir / "drill_annotated.mp4", fps, w, h)
                encoder.write(frame)
            idx += 1
            if on_progress and idx % 15 == 0:
                on_progress(
                    {
                        "frames_processed": idx,
                        "progress": round(100 * idx / total, 1) if total else None,
                    }
                )
    finally:
        cap.release()
        if encoder:
            encoder.close()

    passes = [_pass_dict(p) for p in sm.passes]
    for p, flight in zip(passes, ball_travel_times(track, passes), strict=True):
        p["ball_travel_sec"] = flight
    positions = position_stats(track, *frame_wh) if track else {}
    heatmaps = (
        render_heatmaps(track, background, out_dir, positions)
        if background is not None
        else {}
    )
    travels = [p["travel_sec"] for p in passes if p["travel_sec"] is not None]
    summary = {
        "players": cfg.num_players,
        "total_passes": len(passes),
        "debounce": {
            "sec": cfg.debounce_sec,
            "frames": debounce_frames,
            "fps": round(fps, 2),
        },
        "counts": dict(sm.counts),
        "avg_travel_sec": round(sum(travels) / len(travels), 3) if travels else None,
        "duration_sec": round(idx / fps, 2),
        "frames_processed": idx,
        "fastest_travel_sec": min(travels) if travels else None,
        "passes": passes,
        "heatmaps": heatmaps,
        "report": drill_report(
            passes, idx / fps, cfg.num_players, sm.breakdowns, positions
        ),
    }
    with open(out_dir / "drill_passes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pass", "direction", "timestamp_s", "ball_travel_s", "hold_s"])
        w.writerows(
            [
                p["number"],
                p["direction"],
                p["timestamp"],
                p["ball_travel_sec"],
                p["hold_sec"],
            ]
            for p in passes
        )
    (out_dir / "drill_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def process_wall_video(
    video_path: Path,
    out_dir: Path,
    cfg,
    model,
    frame_stride: int = 1,
    max_duration: float | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    write_video: bool = True,
) -> dict[str, Any]:
    """Wall-pass drill over a file: annotated video, reps CSV, summary + report."""
    from drills.wall_drill import (
        WallPassCounter,
        draw_wall_overlay,
        pick_player,
        wall_report,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_duration:
        total = (
            min(total, int(max_duration * fps)) if total else int(max_duration * fps)
        )
    stride = max(1, int(frame_stride))
    counter = WallPassCounter(cfg, fps)
    encoder, idx, player, ball = None, 0, None, None
    track: list[FrameSample] = []
    background, frame_wh = None, (0, 0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (total and idx >= total):
                break
            t = idx / fps
            if idx % stride == 0:
                h, w = frame.shape[:2]
                frame_wh = (w, h)
                if background is None:
                    background = frame.copy()
                dets, ball = run_inference_all(model, frame, cfg)
                player = pick_player(dets)
                track.append(
                    FrameSample(t, ball, [("PLAYER", player.box)] if player else [])
                )
                if counter.update(player, ball, t) and on_progress:
                    on_progress({"passes": [r.to_dict() for r in counter.reps]})
            if write_video:
                draw_wall_overlay(frame, player, ball, counter)
                if encoder is None:
                    h, w = frame.shape[:2]
                    encoder = _Encoder(out_dir / "drill_annotated.mp4", fps, w, h)
                encoder.write(frame)
            idx += 1
            if on_progress and idx % 15 == 0:
                on_progress(
                    {
                        "frames_processed": idx,
                        "progress": round(100 * idx / total, 1) if total else None,
                    }
                )
    finally:
        cap.release()
        if encoder:
            encoder.close()

    duration = idx / fps
    counter.finish(duration)
    reps = [r.to_dict() for r in counter.reps]
    positions = position_stats(track, *frame_wh) if track else {}
    heatmaps = (
        render_heatmaps(track, background, out_dir, positions)
        if background is not None
        else {}
    )
    summary = {
        "drill": "wall",
        "players": 1,
        "total_passes": len(reps),
        "total_reps": len(reps),
        "counts": {"reps": len(reps), "misses": len(counter.misses)},
        "avg_travel_sec": round(sum(r["return_sec"] for r in reps) / len(reps), 3)
        if reps
        else None,
        "duration_sec": round(duration, 2),
        "frames_processed": idx,
        "passes": reps,
        "heatmaps": heatmaps,
        "positions": positions,
        "wall_report": wall_report(reps, counter.misses, duration, counter.best_streak),
    }
    with open(out_dir / "drill_passes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rep",
                "kick_s",
                "return_s",
                "round_trip_s",
                "touch_s",
                "reach",
                "wall_side",
            ]
        )
        w.writerows(
            [
                r["number"],
                r["kick_time"],
                r["return_time"],
                r["return_sec"],
                r["hold_sec"],
                r["max_reach"],
                r["wall_side"],
            ]
            for r in reps
        )
    (out_dir / "drill_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


CONE_SCAN_SEC = 2.0  # look for the (static) cone in the first seconds
CONE_SCAN_FRAMES = 8
CONE_RELOCATE_EVERY = 3  # look for the cone(s) again every n analysed frames


def _scan_for_cone(video_path: Path, model, cfg, n: int = 1):
    """Cone(s) from a few frames at the start, ignoring blobs inside people."""
    from drills.cone_drill import detect_cone, detect_cones

    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        span = int(min(total or fps * CONE_SCAN_SEC, fps * CONE_SCAN_SEC)) or 1
        step = max(1, span // CONE_SCAN_FRAMES)
        frames, people = [], []
        for i in range(0, span, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                break
            dets, _ = run_inference_all(model, frame, cfg)
            frames.append(frame)
            people.append(
                [d.box for d in dets if d.cls in ("player", "player_with_ball")]
            )
    finally:
        cap.release()
    if n > 1:
        cones = detect_cones(frames, people, n)
        return cones if len(cones) == n else None
    return detect_cone(frames, people)


def process_cone_video(
    video_path: Path,
    out_dir: Path,
    cfg,
    model,
    frame_stride: int = 1,
    max_duration: float | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    write_video: bool = True,
) -> dict[str, Any]:
    """Cone drills (circuit / shuttle / pass at the cone) over a file."""
    from drills.cone_drill import (
        ConeCircuitCounter,
        ConeTargetCounter,
        RoundaboutCounter,
        circuit_report,
        draw_circuit_overlay,
        draw_roundabout_overlay,
        draw_target_overlay,
        pick_player,
        relocate_cones,
        target_report,
    )

    kind = cfg.drill  # cone_roundabout | cone_shuttle | cone_target
    out_dir.mkdir(parents=True, exist_ok=True)
    roundabout = kind == "cone_roundabout"
    cone = _scan_for_cone(video_path, model, cfg, n=2 if roundabout else 1)
    if cone is None:
        raise ValueError(
            ("Two cones not found. " if roundabout else "No cone found. ")
            + "Use brightly coloured cones (orange, yellow, red, lime or blue) "
            "that are fully visible at the start of the video."
        )
    target = kind == "cone_target"
    if roundabout:
        counter, draw = RoundaboutCounter(cfg, cone), draw_roundabout_overlay
    elif target:
        counter, draw = ConeTargetCounter(cfg, cone), draw_target_overlay
    else:
        counter, draw = ConeCircuitCounter(cfg, cone), draw_circuit_overlay

    cones = cone if roundabout else [cone]  # re-located during the run
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_duration:
        total = (
            min(total, int(max_duration * fps)) if total else int(max_duration * fps)
        )
    stride = max(1, int(frame_stride))
    encoder, idx, player, ball = None, 0, None, None
    track: list[FrameSample] = []
    background, frame_wh = None, (0, 0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (total and idx >= total):
                break
            t = idx / fps
            if idx % stride == 0:
                h, w = frame.shape[:2]
                frame_wh = (w, h)
                if background is None:
                    background = frame.copy()
                dets, ball = run_inference_all(model, frame, cfg)
                if (idx // stride) % CONE_RELOCATE_EVERY == 0:
                    people = [
                        d.box for d in dets if d.cls in ("player", "player_with_ball")
                    ]
                    relocate_cones(frame, cones, people)
                player = pick_player(dets)
                track.append(
                    FrameSample(t, ball, [("PLAYER", player.box)] if player else [])
                )
                if counter.update(player, ball, t) and on_progress:
                    items = counter.passes if target else counter.laps
                    on_progress({"passes": [r.to_dict() for r in items]})
            if write_video:
                draw(frame, player, ball, counter)
                if encoder is None:
                    h, w = frame.shape[:2]
                    encoder = _Encoder(out_dir / "drill_annotated.mp4", fps, w, h)
                encoder.write(frame)
            idx += 1
            if on_progress and idx % 15 == 0:
                on_progress(
                    {
                        "frames_processed": idx,
                        "progress": round(100 * idx / total, 1) if total else None,
                    }
                )
    finally:
        cap.release()
        if encoder:
            encoder.close()

    duration = idx / fps
    positions = position_stats(track, *frame_wh) if track else {}
    heatmaps = (
        render_heatmaps(track, background, out_dir, positions)
        if background is not None
        else {}
    )
    if target:
        items = [p.to_dict() for p in counter.passes]
        report = target_report(items, duration)
        counts = {
            "passes": len(items),
            "hits": report["hits"],
            "misses": report["misses"],
        }
        header = ["pass", "kick_s", "hit", "miss_m", "side", "speed_mps", "distance_m"]
        rows = [
            [
                p["number"],
                p["kick_time"],
                p["hit"],
                p["miss_m"],
                p["side"],
                p["speed_mps"],
                p["distance_m"],
            ]
            for p in items
        ]
    else:
        items = [lap.to_dict() for lap in counter.laps]
        report = circuit_report(items, counter.incomplete, cfg.target_laps, duration)
        counts = {"laps": len(items), "incomplete": len(counter.incomplete)}
        header = [
            "lap",
            "start_s",
            "lap_s",
            "out_s",
            "cone_s",
            "back_s",
            "circle_deg",
            "direction",
            "tightness",
            "ball_control",
        ]
        rows = [
            [
                r["number"],
                r["start_time"],
                r["lap_sec"],
                r["out_sec"],
                r["circle_sec"],
                r["back_sec"],
                r["circle_deg"],
                r["direction"],
                r["tightness"],
                r["ball_control"],
            ]
            for r in items
        ]
    summary = {
        "drill": kind,
        "players": 1,
        "total_passes": len(items),
        "total_reps": len(items),
        "counts": counts,
        "cone": cone[0].to_dict() if roundabout else cone.to_dict(),
        "cones": [c.to_dict() for c in cone] if roundabout else [cone.to_dict()],
        "duration_sec": round(duration, 2),
        "frames_processed": idx,
        "passes": items,
        "heatmaps": heatmaps,
        "positions": positions,
        "cone_report": report,
    }
    with open(out_dir / "drill_passes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    (out_dir / "drill_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def get_drill_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = DRILL_JOBS.get(job_id)
        return dict(job) if job else None


DRILL_PIPELINE_VERSION = 10  # bump when drill outputs change, to drop old cache entries


def drill_cache_key(
    video_path: Path, cfg: DrillConfig, frame_stride: int, max_duration: float | None
) -> str:
    """Video contents (renamed / re-uploaded copies match) + every drill setting."""
    from dataclasses import asdict

    from app.services.analysis_cache import cache_key

    settings = {
        "drill_pipeline": DRILL_PIPELINE_VERSION,
        "cfg": {**asdict(cfg), "model_path": Path(cfg.model_path).name},
        "frame_stride": int(frame_stride),
        "max_duration": max_duration,
    }
    return cache_key(video_path, settings)


def _cache_index(out_root: Path) -> Path:
    return out_root / "cache_index.json"


def _cached_drill(key: str, out_root: Path) -> dict[str, Any] | None:
    """The finished job stored for ``key``, if its files still exist."""
    try:
        job_id = json.loads(_cache_index(out_root).read_text(encoding="utf-8")).get(key)
        if not job_id:
            return None
        job = json.loads((out_root / job_id / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        job.get("status") != "completed"
        or not (out_root / job_id / "drill_summary.json").exists()
    ):
        return None
    if (
        job.get("video_url")
        and not (out_root / job_id / "drill_annotated.mp4").exists()
    ):
        return None
    return {**job, "from_cache": True}


def _store_drill(key: str, job: dict[str, Any], out_root: Path) -> None:
    try:
        (out_root / job["job_id"] / "job.json").write_text(
            json.dumps({**job, "cache_key": key}, default=str), encoding="utf-8"
        )
        with _LOCK:
            path = _cache_index(out_root)
            try:
                index = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                index = {}
            index[key] = job["job_id"]
            path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    except OSError as e:
        logger.warning("Could not cache drill job %s: %s", job.get("job_id"), e)


def _attach_feedback(
    summary: dict[str, Any],
    out_dir: Path,
    feedback_fn: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any] | None:
    """Adds ``coach_feedback`` to the summary and drill_summary.json.

    Feedback is optional: any failure is logged and the drill result stands.
    """
    try:
        feedback = feedback_fn(summary)
    except Exception:
        logger.exception("Drill coaching feedback failed")
        return None
    if feedback is None:
        return None
    summary["coach_feedback"] = feedback
    try:
        (out_dir / "drill_summary.json").write_text(json.dumps(summary, indent=2))
    except OSError as e:
        logger.warning("Could not write coaching feedback to %s: %s", out_dir, e)
    return feedback


def start_drill_job(
    video_path: Path,
    out_root: Path,
    url_root: str,
    cfg: DrillConfig,
    frame_stride: int = 1,
    max_duration: float | None = None,
    model_loader: Callable[[str], Any] = load_model,
    run_async: bool = True,
    use_cache: bool = True,
    process_fn: Callable[..., dict[str, Any]] | None = None,
    feedback_fn: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Runs a drill in the background. ``feedback_fn`` (e.g. the 2-player RAG
    coach) is called with the finished summary; its result is stored as
    ``summary["coach_feedback"]``."""
    process_fn = process_fn or process_drill_video
    key = None
    if use_cache:
        try:
            key = drill_cache_key(video_path, cfg, frame_stride, max_duration)
        except OSError as e:
            logger.warning("Drill cache key failed: %s", e)
    if key:
        cached = _cached_drill(key, out_root)
        if cached is not None:
            logger.info("Drill cache hit: %s", cached["job_id"])
            summary = cached.get("summary")
            # Runs cached before feedback existed (or whose feedback failed) get
            # it now, once; the cache entry is then updated.
            if (
                feedback_fn is not None
                and isinstance(summary, dict)
                and "coach_feedback" not in summary
                and _attach_feedback(summary, out_root / cached["job_id"], feedback_fn)
                is not None
            ):
                _store_drill(
                    key,
                    {k: v for k, v in cached.items() if k != "from_cache"},
                    out_root,
                )
            with _LOCK:
                DRILL_JOBS[cached["job_id"]] = cached
            return dict(cached)

    job_id = uuid.uuid4().hex[:12]
    out_dir = out_root / job_id
    base = f"{url_root}/{job_id}"
    job: dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "stage": None,  # "feedback" while the coaching feedback is generated
        "players": getattr(cfg, "num_players", 1),
        "drill": getattr(cfg, "drill", "passing"),
        "video_filename": video_path.name,
        "progress": 0.0,
        "frames_processed": 0,
        "passes": [],
        "summary": None,
        "error": None,
        "started_at": time.time(),
        "video_url": None,
        "csv_url": None,
        "json_url": None,
        "from_cache": False,
    }
    with _LOCK:
        DRILL_JOBS[job_id] = job

    def update(fields: dict[str, Any]):
        with _LOCK:
            DRILL_JOBS[job_id].update(fields)

    def worker():
        try:
            update({"status": "running"})
            model = model_loader(cfg.model_path)
            summary = process_fn(
                video_path, out_dir, cfg, model, frame_stride, max_duration, update
            )
            if feedback_fn is not None:
                update({"stage": "feedback"})
                _attach_feedback(summary, out_dir, feedback_fn)
            update(
                {
                    "status": "completed",
                    "stage": None,
                    "progress": 100.0,
                    "summary": summary,
                    "passes": summary["passes"],
                    "video_url": f"{base}/drill_annotated.mp4",
                    "csv_url": f"{base}/drill_passes.csv",
                    "json_url": f"{base}/drill_summary.json",
                    "heatmap_urls": {
                        k: f"{base}/{v}" for k, v in summary.get("heatmaps", {}).items()
                    },
                }
            )
            if key:
                _store_drill(key, get_drill_job(job_id) or {}, out_root)
        except Exception as e:
            logger.exception("Drill job %s failed", job_id)
            update({"status": "failed", "error": str(e)})

    if run_async:
        threading.Thread(target=worker, daemon=True).start()
    else:
        worker()
    return get_drill_job(job_id)
