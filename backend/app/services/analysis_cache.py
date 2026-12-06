"""Cache of finished analysis runs.

Every completed analysis is remembered under a key made from the video's
*content* only (SHA-256, so a renamed or re-uploaded copy still matches).
Running the same video again returns the stored job - annotated chunks, logs
(players/ball CSV, events, match stats, heatmaps) - instead of re-analysing,
even if settings such as the pitch landmarks changed since. Only a
``PIPELINE_VERSION`` bump (or deleting the outputs) makes it run again.

Layout::

    uploads/jobs/<job_id>/...            outputs of the run (unchanged)
    uploads/jobs/<job_id>/job.json       final job state, written on completion
    uploads/analysis_cache/index.json    {cache_key: job_id}
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

from app.services.reference_events import file_sha256

logger = logging.getLogger("analysis_cache")

# Bump when the analysis pipeline changes in a way that makes old results stale.
PIPELINE_VERSION = 2  # 2: summary has pass_map
_LOCK = threading.Lock()


def _index_path(uploads_dir: Path) -> Path:
    return uploads_dir / "analysis_cache" / "index.json"


def _read_index(uploads_dir: Path) -> dict[str, str]:
    try:
        return json.loads(_index_path(uploads_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _plain(value: Any) -> Any:
    """Settings -> JSON-able (objects with to_dict, sets, tuples...)."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {
            str(k): _plain(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def cache_key(video_path: Path, settings: dict[str, Any]) -> str:
    """Video content hash + a hash of ``settings`` (drills: 2/3-player, wall...)."""
    blob = json.dumps(
        {"pipeline": PIPELINE_VERSION, "settings": _plain(settings)}, sort_keys=True
    )
    settings_hash = hashlib.sha256(blob.encode()).hexdigest()[:16]
    return f"{file_sha256(video_path)[:32]}-{settings_hash}"


def video_key(video_path: Path) -> str:
    """Match-analysis key: the video's content only. Settings such as re-placed
    pitch landmarks are deliberately ignored, so a video is analysed once."""
    return cache_key(video_path, {})


def lookup(key: str, uploads_dir: Path) -> dict[str, Any] | None:
    """The stored job for ``key``, if its outputs are still on disk."""
    with _LOCK:
        job_id = _read_index(uploads_dir).get(key)
    if not job_id:
        return None
    job_dir = uploads_dir / "jobs" / job_id
    try:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    chunks = job.get("chunks") or []
    if job.get("status") != "completed" or not all(
        (job_dir / f"chunk_{c['chunk_index']}.mp4").exists() for c in chunks
    ):
        return None  # outputs were deleted: analyse again
    job["from_cache"] = True
    return job


def store(key: str, job: dict[str, Any], uploads_dir: Path) -> None:
    """Remembers a completed job under ``key`` (no-op for failed runs)."""
    if job.get("status") != "completed":
        return
    job_dir = uploads_dir / "jobs" / job["job_id"]
    try:
        (job_dir / "job.json").write_text(
            json.dumps({**job, "cache_key": key}, default=str), encoding="utf-8"
        )
        with _LOCK:
            index = _read_index(uploads_dir)
            index[key] = job["job_id"]
            path = _index_path(uploads_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    except OSError as e:
        logger.warning(f"Could not cache job {job.get('job_id')}: {e}")


# ---------------------------------------------------------------------------
# Per-frame detection log
# ---------------------------------------------------------------------------
#
# Model inference (17 tiles per panorama frame) is by far the slowest part of
# an analysis. Every frame's detections are appended to a log on disk as soon as
# they are computed, so the logs of each finished 5 s chunk are kept even if the
# run stops, fails or the server restarts. A later run of the same video with
# the same detection settings reads them back instead of running the model,
# and only analyses the frames that are missing.
#
# Frames are identified by a hash of a subsampled copy of the pixels, so the
# log stays valid whatever order or stride the frames are analysed in.

import pickle

import numpy as np

_ACTIVE_LOGS: set[Path] = set()  # one writer per log file


def detection_log_path(
    uploads_dir: Path, video_path: Path, settings: dict[str, Any], kind: str
) -> Path:
    """uploads/analysis_cache/detections/<video+settings key>-<kind>.pkl"""
    key = cache_key(video_path, settings)
    return uploads_dir / "analysis_cache" / "detections" / f"{key}-{kind}.pkl"


def frame_hash(frame: np.ndarray) -> str:
    small = np.ascontiguousarray(frame[::8, ::8])
    return (
        hashlib.blake2b(small.tobytes(), digest_size=16).hexdigest() + f"{frame.shape}"
    )


class DetectionLog:
    """Disk-backed {frame hash: detections}; ``wrap(fn)`` reuses or records."""

    def __init__(self, path: Path):
        self.path = path
        self.cache: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0
        self._fh = None
        self._good_end = 0  # file offset after the last complete record
        try:
            with open(path, "rb") as f:
                while True:
                    try:
                        h, result = pickle.load(f)
                    except EOFError:
                        break
                    except (
                        pickle.UnpicklingError,
                        ValueError,
                        AttributeError,
                        IndexError,
                        ImportError,
                    ):  # truncated last record (run was killed)
                        break
                    self.cache[h] = result
                    self._good_end = f.tell()
        except OSError:
            pass
        with _LOCK:
            self.writable = path not in _ACTIVE_LOGS
            if self.writable:
                _ACTIVE_LOGS.add(path)

    def wrap(self, fn):
        def detect(frame: np.ndarray):
            h = frame_hash(frame)
            if h in self.cache:
                self.hits += 1
                return self.cache[h]
            self.misses += 1
            result = fn(frame)
            self.cache[h] = result
            self._append(h, result)
            return result

        return detect

    def _append(self, h: str, result: Any) -> None:
        if not self.writable:
            return
        try:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(self.path, "ab")  # noqa: SIM115
                # Drop a half-written record left by a killed run before appending.
                self._fh.truncate(self._good_end)
                self._fh.seek(self._good_end)
            pickle.dump((h, result), self._fh, protocol=pickle.HIGHEST_PROTOCOL)
            self._fh.flush()
        except (OSError, pickle.PicklingError, TypeError, AttributeError) as e:
            # never break an analysis over the cache
            logger.warning(f"Detection log write failed ({self.path.name}): {e}")
            self.writable = False

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        with _LOCK:
            _ACTIVE_LOGS.discard(self.path)
