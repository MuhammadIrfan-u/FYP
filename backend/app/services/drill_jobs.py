"""Background jobs for the standalone passing drills (2-player and 3-player)."""

from __future__ import annotations

import csv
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

from drills.passing_drill import (
    DrillConfig,
    PassStateMachine,
    classify_zone,
    draw_overlay,
    pick_possessor,
    run_inference,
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
        players[z] = {
            "passes_made": len(made),
            "passes_received": sum(1 for p in passes if p["dst"] == z),
            "share_pct": round(100 * len(made) / n, 1) if n else 0.0,
            "avg_hold_sec": _r(_mean(holds)),
            "time_on_ball_sec": round(sum(holds), 2),
        }

    times = [p["timestamp"] for p in passes]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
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
        sd = (sum((g - mean_gap) ** 2 for g in in_rally_gaps) / len(in_rally_gaps)) ** 0.5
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
    if num_players == 3:
        # Full rotation: 3 passes in a row through all three players, back to start.
        rotations = 0
        i = 0
        while i + 2 < n:
            a, b, c = passes[i], passes[i + 1], passes[i + 2]
            chained = a["dst"] == b["src"] and b["dst"] == c["src"]
            if chained and c["dst"] == a["src"] and len({a["src"], b["src"], c["src"]}) == 3:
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
                100
                * sum(1 for p in passes if "FAR" in (p["src"], p["dst"]))
                / n,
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
    sm = PassStateMachine(cfg.debounce_frames, cfg.timeout_sec)
    encoder, idx, dets, possessor = None, 0, [], None
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (total and idx >= total):
                break
            t = idx / fps
            if idx % stride == 0:
                h, w = frame.shape[:2]
                dets = run_inference(model, frame, cfg)
                possessor = pick_possessor(dets)
                zone = classify_zone(possessor.box, w, h, cfg) if possessor else None
                event = sm.update(zone, t)
                if event and on_progress:
                    on_progress({"passes": [_pass_dict(p) for p in sm.passes]})
            if write_video:
                draw_overlay(frame, dets, possessor, sm, cfg)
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
    travels = [p["travel_sec"] for p in passes if p["travel_sec"] is not None]
    summary = {
        "players": cfg.num_players,
        "total_passes": len(passes),
        "counts": dict(sm.counts),
        "avg_travel_sec": round(sum(travels) / len(travels), 3) if travels else None,
        "duration_sec": round(idx / fps, 2),
        "frames_processed": idx,
        "fastest_travel_sec": min(travels) if travels else None,
        "passes": passes,
        "report": drill_report(passes, idx / fps, cfg.num_players, sm.breakdowns),
    }
    with open(out_dir / "drill_passes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pass", "direction", "timestamp_s", "travel_s", "hold_s"])
        w.writerows(
            [p["number"], p["direction"], p["timestamp"], p["travel_sec"], p["hold_sec"]]
            for p in passes
        )
    (out_dir / "drill_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def get_drill_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = DRILL_JOBS.get(job_id)
        return dict(job) if job else None


def start_drill_job(
    video_path: Path,
    out_root: Path,
    url_root: str,
    cfg: DrillConfig,
    frame_stride: int = 1,
    max_duration: float | None = None,
    model_loader: Callable[[str], Any] = load_model,
    run_async: bool = True,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    out_dir = out_root / job_id
    base = f"{url_root}/{job_id}"
    job: dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "players": cfg.num_players,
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
            summary = process_drill_video(
                video_path, out_dir, cfg, model, frame_stride, max_duration, update
            )
            update(
                {
                    "status": "completed",
                    "progress": 100.0,
                    "summary": summary,
                    "passes": summary["passes"],
                    "video_url": f"{base}/drill_annotated.mp4",
                    "csv_url": f"{base}/drill_passes.csv",
                    "json_url": f"{base}/drill_summary.json",
                }
            )
        except Exception as e:
            logger.exception("Drill job %s failed", job_id)
            update({"status": "failed", "error": str(e)})

    if run_async:
        threading.Thread(target=worker, daemon=True).start()
    else:
        worker()
    return get_drill_job(job_id)
