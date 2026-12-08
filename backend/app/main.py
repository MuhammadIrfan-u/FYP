import base64
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from ultralytics import YOLO

from app import model_config
from app.services import analysis_cache, reference_events, team_possession
from app.services.ball_tracker import BallTracker
from app.services.drill_jobs import get_drill_job, start_drill_job
from app.services.goal_landmarks import (
    POINT_IDS as GOAL_POINT_IDS,
)
from app.services.goal_landmarks import (
    POINT_LABELS as GOAL_POINT_LABELS,
)
from app.services.goal_landmarks import (
    delete_goal_landmarks,
    goals_from_pixels,
    load_goal_landmarks_data,
    load_goal_mouths,
    save_goal_landmarks,
)
from app.services.pitch_homography import (
    DEFAULT_PITCH_LENGTH,
    DEFAULT_PITCH_WIDTH,
    PitchMapper,
    build_mapper_from_landmarks,
    landmark_definitions,
    load_calibration,
    save_calibration,
)
from app.services.player_plans import router as player_plans_router
from app.services.team_possession import (
    TeamPossessionTracker,
    get_or_create_session_tracker,
    reset_session_tracker,
)
from app.services.tiled_inference import detect_frame
from app.services.video_annotator import (
    create_annotation_job,
    get_job_status,
    list_all_jobs,
)
from app.services.video_sync import (
    build_merge_plan,
    create_merge_job,
    get_merge_job,
    render_side_by_side_video,
    synchronize_two_videos,
)
from drills.passing_drill import DrillConfig

logger = logging.getLogger("api_main")

# Optimize PyTorch CPU threads for realtime execution
torch.set_num_threads(4)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = ASSETS_DIR / model_config.ACTIVE_MODEL_FILENAME
INFER_IMGSZ = model_config.INFER_IMGSZ
FOUL_MODEL_PATH = ASSETS_DIR / model_config.FOUL_MODEL_FILENAME
FOUL_INFER_IMGSZ = model_config.FOUL_INFER_IMGSZ
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
SYNC_DIR = UPLOADS_DIR / "sync_sessions"
SYNC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="FootballCoach PRO - YOLO Analytics Engine",
    version="1.0.0",
    description="Real-time tactical football video analysis using a trained YOLO detection model",
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Player training-plan RAG (backend/Rag_Plans)
app.include_router(player_plans_router)

# Serve uploaded videos
app.mount("/api/videos", StaticFiles(directory=str(UPLOADS_DIR)), name="videos")

# Load the detection model: the first candidate present on disk wins
# (improve_model_best.pt, then best_5.pt, then best_5.onnx; YOLO_MODEL_FILENAME
# goes first). The passing drills load best_5.pt separately (drills/).
# model_config resolved the same file, so INFER_IMGSZ matches it (480 for the
# static best_5.onnx export, 640 otherwise).
target_model_path = MODEL_PATH
print(f"Loading YOLO model from: {target_model_path} (imgsz {INFER_IMGSZ})")
try:
    if not target_model_path.exists():
        raise FileNotFoundError(f"Model file not found at {target_model_path}")
    if target_model_path.suffix == ".onnx":
        model = YOLO(str(target_model_path), task="detect")
    else:
        model = YOLO(str(target_model_path))
    MODEL_LOADED = True
    MODEL_CLASSES = model.names
    print(f"Model successfully loaded! Detected classes: {MODEL_CLASSES}")
    # No referee classes (e.g. playermodel.pt): officials are split off by kit colour.
    team_possession.SPLIT_OFFICIALS_BY_COLOUR = not model_config.model_has_officials(
        MODEL_CLASSES
    )
except Exception as e:  # noqa: BLE001
    print(f"Failed to load YOLO model: {e}")
    model = None
    MODEL_LOADED = False
    MODEL_CLASSES = dict(model_config.FALLBACK_CLASS_NAMES)

# Foul model (fouldetection.pt): a second detector run alongside the main one.
# Optional - without the file the app works as before, just with no fouls.
print(f"Loading foul model from: {FOUL_MODEL_PATH} (imgsz {FOUL_INFER_IMGSZ})")
try:
    if not FOUL_MODEL_PATH.exists():
        raise FileNotFoundError(f"Foul model file not found at {FOUL_MODEL_PATH}")
    foul_model = YOLO(str(FOUL_MODEL_PATH), task="detect")
    FOUL_MODEL_LOADED = True
    FOUL_MODEL_CLASSES = foul_model.names
    print(f"Foul model loaded! Classes: {FOUL_MODEL_CLASSES}")
except Exception as e:  # noqa: BLE001
    print(f"Foul detection disabled: {e}")
    foul_model = None
    FOUL_MODEL_LOADED = False
    FOUL_MODEL_CLASSES = dict(model_config.FOUL_FALLBACK_CLASS_NAMES)


class FrameAnalysisRequest(BaseModel):
    image: str  # Base64 data URL or raw base64
    confidence_threshold: float | None = 0.25
    class_confidences: dict[str, float] | None = None
    session_id: str | None = None
    timestamp: float | None = None
    reset_session: bool | None = False
    detect_fouls: bool | None = True


class PossessionResetRequest(BaseModel):
    session_id: str


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _parse_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_detections(
    results,
    conf_threshold: float = 0.25,
    class_confidences: dict[str, float] | None = None,
    names: dict[int, str] | None = None,
    id_prefix: str = "det",
) -> dict[str, Any]:
    """YOLO results -> percent-coordinate detections and per-class counts.

    ``names`` are the class names of the model that produced ``results`` (the
    main model's by default; the foul model passes its own).
    """
    if names is None:
        names = model.names if model else {}
    detections = []
    class_counts = model_config.empty_class_counts()

    if not results or len(results) == 0:
        return {"detections": detections, "class_counts": class_counts}

    result = results[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return {"detections": detections, "class_counts": class_counts}

    for idx, box in enumerate(boxes):
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = names.get(cls_id, f"class_{cls_id}")

        # Apply per-class confidence threshold (e.g. football goal 35%), discarding below threshold
        effective_threshold = conf_threshold
        if class_confidences:
            for k, v in class_confidences.items():
                if k.lower().strip() == cls_name.lower().strip() or str(k) == str(
                    cls_id
                ):
                    effective_threshold = float(v)
                    break

        if conf < effective_threshold:
            continue

        # Count classes
        if cls_name in class_counts:
            class_counts[cls_name] += 1
        else:
            class_counts[cls_name] = 1

        # Normalized coordinates: [cx, cy, w, h] (0 to 1)
        xywhn = box.xywhn[0].tolist()
        cx, cy, w, h = xywhn[0], xywhn[1], xywhn[2], xywhn[3]

        # Convert to percentage [left_pct, top_pct, width_pct, height_pct]
        x_pct = max(0.0, min(100.0, (cx - (w / 2.0)) * 100.0))
        y_pct = max(0.0, min(100.0, (cy - (h / 2.0)) * 100.0))
        w_pct = max(0.0, min(100.0, w * 100.0))
        h_pct = max(0.0, min(100.0, h * 100.0))

        detections.append(
            {
                "id": f"{id_prefix}-{idx}-{int(time.time() * 1000) % 100000}",
                "class": cls_name,
                "label": cls_name.capitalize(),
                "confidence": round(conf, 3),
                "x": round(x_pct, 2),
                "y": round(y_pct, 2),
                "w": round(w_pct, 2),
                "h": round(h_pct, 2),
            }
        )

    return {"detections": detections, "class_counts": class_counts}


def run_foul_model(
    frame: np.ndarray, foul_confidences: dict[str, float] | None = None
) -> list[dict[str, Any]] | None:
    """Foul-model boxes for one frame, or ``None`` when there is no foul model.

    Kept apart from the main detections (and tagged ``source: "foul_model"``), so
    they never reach off-pitch filtering, team clustering, passes or goals. Any
    failure (inference or parsing) gives ``[]`` so the rest of the frame goes on.
    """
    if foul_model is None:
        return None
    try:
        confs = dict(model_config.DEFAULT_FOUL_CLASS_CONFIDENCES)
        confs.update(foul_confidences or {})
        min_conf = min(confs.values())
        parsed = detect_frame(
            foul_model,
            frame,
            min_conf,
            confs,
            imgsz=FOUL_INFER_IMGSZ,
            names=foul_model.names,
            id_prefix="foul",
        )
        fouls = [
            d for d in parsed["detections"] if model_config.is_foul_class(d["class"])
        ]
        for d in fouls:
            d["source"] = "foul_model"
        return fouls
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Foul model failed (ignored): {e}")
        return []


def _min_conf(threshold: float, class_confidences: dict[str, float] | None) -> float:
    try:
        return min([threshold, *[float(v) for v in (class_confidences or {}).values()]])
    except (ValueError, TypeError):
        return threshold


@app.get("/")
def root():
    return {
        "message": "FootballCoach PRO YOLO Analytics API is active",
        "model_loaded": MODEL_LOADED,
        "classes": MODEL_CLASSES,
    }


@app.get("/api/model-info")
def get_model_info():
    return {
        "status": "ready" if MODEL_LOADED else "error",
        "model_file": target_model_path.name if target_model_path else "unknown",
        "format": "onnx"
        if target_model_path and target_model_path.suffix == ".onnx"
        else "pytorch",
        "classes": MODEL_CLASSES,
        "default_confidence": 0.25,
        "foul_model_loaded": FOUL_MODEL_LOADED,
        "foul_model_filename": FOUL_MODEL_PATH.name,
        "foul_classes": FOUL_MODEL_CLASSES,
        "foul_default_confidences": model_config.DEFAULT_FOUL_CLASS_CONFIDENCES,
    }


@app.post("/api/analyze-frame")
async def analyze_frame(raw_request: Request):
    """
    Analyzes a video frame image using the trained YOLO detection model.
    Seamlessly parses JSON payload { image: base64, confidence_threshold: 0.25 }
    or multipart/form-data.
    """
    if not MODEL_LOADED or model is None:
        raise HTTPException(status_code=500, detail="YOLO model is not initialized.")

    start_time = time.time()
    img_bgr = None
    confidence_threshold = 0.25
    class_confidences = None
    session_id: str | None = None
    frame_timestamp: float | None = None
    reset_session = False
    frame_video: str | None = None  # whose goal landmarks to use
    detect_fouls = True

    content_type = raw_request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            body = await raw_request.json()
            b64_data = body.get("image", "")
            if body.get("confidence_threshold") is not None:
                confidence_threshold = float(body.get("confidence_threshold"))
            if body.get("class_confidences"):
                class_confidences = body.get("class_confidences")
            session_id = body.get("session_id") or None
            frame_timestamp = _parse_optional_float(body.get("timestamp"))
            reset_session = _parse_bool(body.get("reset_session"))
            frame_video = body.get("video_filename") or None
            if body.get("detect_fouls") is not None:
                detect_fouls = _parse_bool(body.get("detect_fouls"))

            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail=f"Failed to decode base64 JSON frame: {e!s}"
            )

    elif "multipart/form-data" in content_type:
        try:
            form = await raw_request.form()
            file_field = form.get("file")
            conf_field = form.get("confidence_threshold")
            if conf_field:
                confidence_threshold = float(conf_field)
            session_id = form.get("session_id") or None
            frame_timestamp = _parse_optional_float(form.get("timestamp"))
            reset_session = _parse_bool(form.get("reset_session"))
            frame_video = form.get("video_filename") or None
            if form.get("detect_fouls") is not None:
                detect_fouls = _parse_bool(form.get("detect_fouls"))
            cls_conf_field = form.get("class_confidences")
            if cls_conf_field:
                try:
                    class_confidences = (
                        json.loads(cls_conf_field)
                        if isinstance(cls_conf_field, str)
                        else cls_conf_field
                    )
                except (json.JSONDecodeError, ValueError, TypeError):
                    class_confidences = None

            if file_field and hasattr(file_field, "read"):
                contents = await file_field.read()
                nparr = np.frombuffer(contents, np.uint8)
                img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail=f"Failed to decode multipart file: {e!s}"
            )

    else:
        # Fallback: attempt JSON decoding
        try:
            body = await raw_request.json()
            b64_data = body.get("image", "")
            if body.get("confidence_threshold") is not None:
                confidence_threshold = float(body.get("confidence_threshold"))
            if body.get("class_confidences"):
                class_confidences = body.get("class_confidences")
            session_id = body.get("session_id") or None
            frame_timestamp = _parse_optional_float(body.get("timestamp"))
            reset_session = _parse_bool(body.get("reset_session"))
            frame_video = body.get("video_filename") or None
            if body.get("detect_fouls") is not None:
                detect_fouls = _parse_bool(body.get("detect_fouls"))

            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail=f"Invalid payload format: {e!s}"
            )

    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(
            status_code=400, detail="Invalid or empty image decoded from frame."
        )

    # One confidence map may hold both models' classes; split it per model.
    class_confidences, foul_confidences = model_config.split_class_confidences(
        class_confidences if isinstance(class_confidences, dict) else None
    )
    # Tiled inference at the model's training size over the full-resolution frame.
    parsed = detect_main(img_bgr, confidence_threshold, class_confidences)
    foul_detections = (
        run_foul_model(img_bgr, foul_confidences) if detect_fouls else None
    )

    # Team clustering + possession. Without a session_id, a throwaway tracker still
    # labels teams for this single frame.
    if session_id:
        tracker = get_or_create_session_tracker(str(session_id), reset=reset_session)
    else:
        tracker = TeamPossessionTracker()
    # Goal landmarks of this video (loaded once per session, again after a reset).
    if frame_video and tracker.goal_source_video != Path(str(frame_video)).name:
        tracker.set_goal_mouths(
            load_goal_mouths(calibrations_dir(), str(frame_video)),
            source_video=Path(str(frame_video)).name,
        )
    # One physically plausible ball per frame, tracked across this session.
    if not isinstance(getattr(tracker, "ball_tracker", None), BallTracker):
        tracker.ball_tracker = BallTracker()
    if reset_session:
        tracker.ball_tracker.reset()
    apply_ball_tracker(
        tracker.ball_tracker,
        parsed,
        frame_timestamp if frame_timestamp is not None else time.time(),
        img_bgr,
    )
    possession = tracker.process_frame(
        img_bgr,
        parsed["detections"],
        timestamp=frame_timestamp,
        foul_detections=foul_detections,
    )
    elapsed_ms = round((time.time() - start_time) * 1000, 1)

    return {
        "success": True,
        "detections": parsed["detections"],
        "class_counts": parsed["class_counts"],
        "total_detections": len(parsed["detections"]),
        "inference_time_ms": elapsed_ms,
        "session_id": session_id,
        "possession": possession,
        # Foul-model boxes that passed the foul filters (noise left out), kept
        # separate from the main detections; foul_raw_count is before filtering.
        "foul_detections": (
            list(tracker.foul_detector.last_overlay) if foul_detections else []
        ),
        "foul_raw_count": len(foul_detections or []),
        "fouls_enabled": foul_detections is not None,
    }


@app.post("/api/possession/reset")
def reset_possession_session(req: PossessionResetRequest):
    """Clear team clusters, tracks and possession counters for a live session."""
    existed = reset_session_tracker(req.session_id)
    if not existed:
        # Create a fresh tracker so the next frame starts clean either way.
        get_or_create_session_tracker(req.session_id, reset=True)
    return {"success": True, "session_id": req.session_id, "existed": existed}


@app.post("/api/upload")
def upload_video(file: UploadFile = File(...)):  # noqa: B008
    """Upload a football video and return access URL and metadata"""
    try:
        file_ext = Path(file.filename).suffix.lower() or ".mp4"
        clean_stem = Path(file.filename).stem.replace(" ", "_")
        unique_name = f"{clean_stem}_{uuid.uuid4().hex[:8]}{file_ext}"
        destination = UPLOADS_DIR / unique_name

        with open(destination, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Get video metadata with OpenCV; reject files that cannot be decoded
        # (e.g. truncated MP4s without a moov atom) instead of failing later.
        cap = cv2.VideoCapture(str(destination))
        readable = cap.isOpened() and cap.read()[0]
        if not readable:
            cap.release()
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail=(
                    "The uploaded file is not a playable video (it may be incomplete or "
                    "truncated, e.g. 'moov atom not found'). Re-export or re-cut it and "
                    "upload again."
                ),
            )
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration_sec = round(frame_count / fps, 2) if fps > 0 else 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        cap.release()

        # Merged video re-uploaded as a session: keep its reference-pair link.
        reference_pair = None
        try:
            pair = reference_events.inherit_on_upload(
                file.filename, destination, UPLOADS_DIR, calibrations_dir()
            )
            reference_pair = pair["id"] if pair else None
        except (OSError, ValueError, KeyError) as e:
            logger.warning(f"Reference link check failed for upload: {e}")

        return {
            "reference_pair": reference_pair,
            "success": True,
            "filename": file.filename,
            "saved_name": unique_name,
            "video_url": f"http://127.0.0.1:8000/api/videos/{unique_name}",
            "relative_url": f"/api/videos/{unique_name}",
            "duration": duration_sec,
            "fps": round(fps, 1),
            "resolution": f"{width}x{height}",
            "size_bytes": destination.stat().st_size,
        }
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Video upload failed: {e!s}")


@app.post("/api/analyze-video")
def analyze_video(
    file: UploadFile | None = File(None),  # noqa: B008
    video_filename: str | None = Form(None),
    sample_fps: float = Form(10.0),
    confidence_threshold: float = Form(0.25),
    class_confidences: str | None = Form(None),
    detect_fouls: bool = Form(True),
):
    """Analyze a football video by sampling frames (default 10 fps) with per-class thresholds.

    Each timeline entry carries the per-frame team/possession state, and the response
    includes an overall ``possession_summary``.
    """
    if not MODEL_LOADED or model is None:
        raise HTTPException(status_code=500, detail="YOLO model is not initialized.")

    parsed_class_confidences = None
    if class_confidences:
        try:
            parsed_class_confidences = (
                json.loads(class_confidences)
                if isinstance(class_confidences, str)
                else class_confidences
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed_class_confidences = None
    parsed_class_confidences, foul_confidences = model_config.split_class_confidences(
        parsed_class_confidences if isinstance(parsed_class_confidences, dict) else None
    )
    detect_fouls = bool(detect_fouls) and foul_model is not None

    # Determine video file path
    video_path = None
    if file:
        file_ext = Path(file.filename).suffix.lower() or ".mp4"
        unique_name = f"analyze_{uuid.uuid4().hex[:8]}{file_ext}"
        video_path = UPLOADS_DIR / unique_name
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif video_filename:
        video_path = UPLOADS_DIR / video_filename
        if not video_path.exists():
            raise HTTPException(
                status_code=404, detail="Specified video file not found."
            )
    else:
        raise HTTPException(
            status_code=400, detail="Provide either a video file or video_filename."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Failed to open video file.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / video_fps if video_fps > 0 else 0.0

    # Calculate step in frames (dense sampling so passes/turnovers are not skipped)
    sample_fps = max(0.1, float(sample_fps or 10.0))
    step_frames = max(1, round(video_fps / sample_fps))
    ball_tracker = BallTracker()
    possession_tracker = TeamPossessionTracker(
        goal_mouths=load_goal_mouths(calibrations_dir(), video_path.name)
        or load_goal_mouths(calibrations_dir(), video_filename)
    )

    timeline = {}
    aggregated_counts = model_config.empty_class_counts()
    max_counts = model_config.empty_class_counts()
    frames_analyzed = 0
    curr_frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if curr_frame_idx % step_frames == 0:
            timestamp = round(curr_frame_idx / video_fps, 2)
            parsed = detect_main(frame, confidence_threshold, parsed_class_confidences)
            apply_ball_tracker(ball_tracker, parsed, timestamp, frame)

            foul_detections = (
                run_foul_model(frame, foul_confidences) if detect_fouls else None
            )

            frame_possession = possession_tracker.process_frame(
                frame,
                parsed["detections"],
                timestamp=timestamp,
                foul_detections=foul_detections,
            )

            timeline[f"{timestamp:.2f}"] = {
                "timestamp": timestamp,
                "detections": parsed["detections"],
                "foul_detections": (
                    list(possession_tracker.foul_detector.last_overlay)
                    if foul_detections
                    else []
                ),
                "counts": parsed["class_counts"],
                "possession": frame_possession,
            }

            for k, v in parsed["class_counts"].items():
                if k in aggregated_counts:
                    aggregated_counts[k] += v
                    max_counts[k] = max(max_counts[k], v)

            frames_analyzed += 1

        curr_frame_idx += 1

    cap.release()

    # Average counts per analyzed frame
    avg_counts = {}
    for k, v in aggregated_counts.items():
        avg_counts[k] = round(v / max(1, frames_analyzed), 1)

    return {
        "success": True,
        "filename": video_path.name,
        "video_url": f"http://127.0.0.1:8000/api/videos/{video_path.name}",
        "duration": round(duration_sec, 2),
        "total_frames": total_frames,
        "frames_analyzed": frames_analyzed,
        "timeline": timeline,
        "peak_class_counts": max_counts,
        "avg_class_counts": avg_counts,
        "sample_fps": sample_fps,
        "frame_step": step_frames,
        "possession_summary": possession_tracker.get_summary(),
        "fouls_enabled": detect_fouls,
    }


# ---------------------------------------------------------------------------
# Pitch calibration (drag-and-drop landmarks -> homography view)
# ---------------------------------------------------------------------------


def calibrations_dir() -> Path:
    return UPLOADS_DIR / "calibrations"


def _resolve_local_video(video_filename: str) -> Path | None:
    name = Path(video_filename).name  # no path traversal
    for c in (
        UPLOADS_DIR / name,
        ASSETS_DIR / name,
        BASE_DIR.parent / name,
        BASE_DIR.parent / "frontend" / "public" / name,
    ):
        if c.exists() and c.is_file():
            return c
    return None


class LandmarkPoint(BaseModel):
    id: str
    x: float  # image pixels in the calibration frame
    y: float
    pitch_x: float | None = None  # optional custom landmark (metres)
    pitch_y: float | None = None


class HomographyRequest(BaseModel):
    video_filename: str
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    pitch_length: float = Field(DEFAULT_PITCH_LENGTH, gt=20, le=130)
    pitch_width: float = Field(DEFAULT_PITCH_WIDTH, gt=15, le=100)
    points: list[LandmarkPoint]
    save: bool = True


def _calibration_response(mapper: PitchMapper, saved: bool) -> dict[str, Any]:
    quality = mapper.quality()
    warnings = []
    if quality["points"] < 6:
        warnings.append(
            "Only 4-5 landmarks: a plain homography is used. Add 6+ spread-out "
            "landmarks so lens/panorama curvature can be corrected."
        )
    if quality["loo_rmse_m"] is not None and quality["loo_rmse_m"] > 3.0:
        warnings.append(
            f"Landmark consistency is low (leave-one-out error {quality['loo_rmse_m']} m). "
            "Check that each landmark sits on the right pitch marking."
        )
    lines_pct, lines_m = mapper.overlay_lines()
    return {
        "success": True,
        "saved": saved,
        "calibration": mapper.to_dict(),
        "quality": quality,
        "overlay_lines": lines_pct,
        # Same polylines in pitch metres: dragging a line adds a bend point there.
        "overlay_lines_pitch": lines_m,
        "warnings": warnings,
    }


@app.get("/api/pitch/landmarks")
def get_pitch_landmarks(
    length: float = DEFAULT_PITCH_LENGTH, width: float = DEFAULT_PITCH_WIDTH
):
    """Named pitch landmarks (metres) the user can drag onto the frame."""
    return {
        "pitch_length": length,
        "pitch_width": width,
        "landmarks": landmark_definitions(length, width),
        "min_points": 4,
        "recommended_points": 8,
    }


@app.get("/api/video-frame")
def get_video_frame(video_filename: str, t: float = 1.0, max_width: int = 4096):
    """JPEG frame of an uploaded video (calibration canvas, merge overlap editor)."""
    # Synced camera feeds live in sub-folders of uploads (sync sessions).
    path = _resolve_local_video(video_filename) or _resolve_sync_source(video_filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Failed to open video file.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_no = max(0, round(max(0.0, t) * fps))
        if total > 0:
            frame_no = min(frame_no, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(status_code=400, detail="Could not read frame.")
    finally:
        cap.release()
    h, w = frame.shape[:2]
    if w > max_width > 0:
        frame = cv2.resize(frame, (max_width, round(h * max_width / w)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode frame.")
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={
            "X-Video-Width": str(w),
            "X-Video-Height": str(h),
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/calibration-presets")
def list_calibration_presets(kind: str = "homography"):
    """Saved landmark sets of every video (newest first), to reuse on another video.

    ``kind`` is ``homography`` (pitch landmarks + bend points) or ``goals``. Load
    one through ``GET /api/homography`` / ``GET /api/goal-landmarks`` with its
    ``video_filename``; the UI rescales it to the current frame.
    """
    if kind not in ("homography", "goals"):
        raise HTTPException(status_code=422, detail="kind must be homography or goals")
    out = []
    cdir = calibrations_dir()
    for f in cdir.glob(f"*.{kind}.json") if cdir.exists() else []:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = data.get("video_filename") or f.name[: -len(f".{kind}.json")]
        items = data.get("points") if kind == "homography" else data.get("goals")
        out.append(
            {
                "video_filename": name,
                "image_width": data.get("image_width"),
                "image_height": data.get("image_height"),
                "count": len(items or []),
                "modified": f.stat().st_mtime,
            }
        )
    out.sort(key=lambda p: -p["modified"])
    return {"kind": kind, "presets": out}


@app.post("/api/homography")
def compute_homography(req: HomographyRequest):
    """Fit (and save) the image -> pitch mapping from the placed landmarks."""
    try:
        mapper = build_mapper_from_landmarks(
            [p.model_dump(exclude_none=True) for p in req.points],
            req.image_width,
            req.image_height,
            req.pitch_length,
            req.pitch_width,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if req.save:
        save_calibration(calibrations_dir(), req.video_filename, mapper)
        # A registered camera pair keeps this homography for its next merge.
        reference_events.remember_setup(
            req.video_filename, "homography", calibrations_dir(), [UPLOADS_DIR]
        )
    return _calibration_response(mapper, saved=req.save)


@app.get("/api/homography")
def get_homography(video_filename: str):
    mapper = load_calibration(calibrations_dir(), video_filename)
    if mapper is None:
        raise HTTPException(status_code=404, detail="No calibration for this video.")
    return _calibration_response(mapper, saved=True)


# ---------------------------------------------------------------------------
# Goal landmarks (the only source of goal positions for goal detection)
# ---------------------------------------------------------------------------


class GoalLandmarkPoint(BaseModel):
    id: str  # post_left_bottom / post_right_bottom / post_right_top / post_left_top
    x: float  # image pixels in the frame the user clicked on
    y: float


class GoalLandmarkGoal(BaseModel):
    id: str
    side: str | None = None  # pitch end: "left" / "right" (optional)
    label: str = ""
    points: list[GoalLandmarkPoint]


class GoalLandmarksRequest(BaseModel):
    video_filename: str
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    goals: list[GoalLandmarkGoal]


def _goal_landmarks_response(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "success": True,
        "video_filename": data.get("video_filename"),
        "image_width": data.get("image_width"),
        "image_height": data.get("image_height"),
        "goals": data.get("goals", []),
    }


@app.get("/api/goal-landmarks/points")
def get_goal_landmark_points():
    """The four corners to click for each goal, in clicking order."""
    return {
        "points": [{"id": p, "label": GOAL_POINT_LABELS[p]} for p in GOAL_POINT_IDS],
        "max_goals": 2,
    }


@app.post("/api/goal-landmarks")
def save_goal_landmarks_endpoint(req: GoalLandmarksRequest):
    """Save the marked goal mouths for a video (replaces any saved ones)."""
    try:
        mouths = goals_from_pixels(
            [g.model_dump() for g in req.goals], req.image_width, req.image_height
        )
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    data = save_goal_landmarks(
        calibrations_dir(),
        req.video_filename,
        mouths,
        req.image_width,
        req.image_height,
    )
    # A registered camera pair keeps its goals for the next merge of the same files.
    reference_events.remember_setup(
        req.video_filename, "goals", calibrations_dir(), [UPLOADS_DIR]
    )
    return _goal_landmarks_response(data)


@app.get("/api/goal-landmarks")
def get_goal_landmarks_endpoint(video_filename: str):
    data = load_goal_landmarks_data(calibrations_dir(), video_filename)
    if data is None:
        raise HTTPException(status_code=404, detail="No goals marked for this video.")
    return _goal_landmarks_response(data)


@app.delete("/api/goal-landmarks")
def delete_goal_landmarks_endpoint(video_filename: str):
    reference_events.forget_setup(video_filename, "goals", [UPLOADS_DIR])
    return {
        "success": True,
        "deleted": delete_goal_landmarks(calibrations_dir(), video_filename),
    }


def apply_ball_tracker(
    ball_tracker: BallTracker, parsed: dict[str, Any], t: float, frame: np.ndarray
) -> None:
    """Keep only the motion-consistent ball in ``parsed`` (and fix its count)."""
    h, w = frame.shape[:2]
    parsed["detections"] = ball_tracker.filter(parsed.get("detections", []), t, w, h)
    counts = parsed.setdefault("class_counts", {})
    counts[model_config.BALL_CLASS] = sum(
        1
        for d in parsed["detections"]
        if str(d.get("class", "")).lower().strip() == model_config.BALL_CLASS
    )


def detect_main(
    frame: np.ndarray,
    confidence_threshold: float,
    class_confidences: dict[str, float] | None,
) -> dict[str, Any]:
    """Main-model detections for a full-resolution frame, via 640 px tiles."""
    return detect_frame(
        model, frame, confidence_threshold, class_confidences, imgsz=INFER_IMGSZ
    )


def _make_detect_fn(confidence_threshold: float, class_confidences: dict[str, float]):
    """Tiled inference (training-size tiles + full-frame pass) for every frame."""

    def detect(frame: np.ndarray) -> dict[str, Any]:
        return detect_main(frame, confidence_threshold, class_confidences)

    return detect


@app.post("/api/background-annotate")
def start_background_annotation(
    file: UploadFile | None = File(None),  # noqa: B008
    video_filename: str | None = Form(None),
    video_url: str | None = Form(None),
    chunk_duration: float = Form(5.0),
    confidence_threshold: float = Form(0.25),
    class_confidences: str | None = Form(None),
    burn_boxes: bool = Form(True),
    infer_fps: float = Form(15.0),
    homography: str | None = Form(None),
    require_calibration: bool = Form(False),
    max_duration: float | None = Form(None),
    passes_only: bool = Form(False),
    detect_fouls: bool = Form(True),
):
    """
    Launches a background video inference and annotation job that segments big videos
    into 5-second subvideos with per-class confidence thresholds.
    Subvideos are encoded progressively so viewers can start watching chunk 1 immediately.
    """
    if not MODEL_LOADED or model is None:
        raise HTTPException(status_code=500, detail="YOLO model is not initialized.")

    # 1. Parse class confidences (e.g. {"football goal": 0.35, "football": 0.30})
    parsed_class_confidences = dict(model_config.DEFAULT_CLASS_CONFIDENCES)
    if class_confidences:
        try:
            custom_confs = (
                json.loads(class_confidences)
                if isinstance(class_confidences, str)
                else class_confidences
            )
            if isinstance(custom_confs, dict):
                parsed_class_confidences.update(custom_confs)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"Could not parse class_confidences: {e}")
    parsed_class_confidences, foul_confidences = model_config.split_class_confidences(
        parsed_class_confidences
    )
    # Fouls need the foul model and team tracking (which passes_only skips).
    run_fouls = bool(detect_fouls) and not passes_only and foul_model is not None

    # 2. Resolve source video file path prioritizing uploaded videos
    target_video_path: Path | None = None

    if file and hasattr(file, "read") and getattr(file, "filename", None):
        file_ext = Path(file.filename).suffix.lower() or ".mp4"
        clean_stem = Path(file.filename).stem.replace(" ", "_")
        unique_name = f"bg_{clean_stem}_{uuid.uuid4().hex[:8]}{file_ext}"
        target_video_path = UPLOADS_DIR / unique_name
        with open(target_video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

    # Check video_url (e.g. http://127.0.0.1:8000/api/videos/video_...)
    if not target_video_path and video_url and "/api/videos/" in video_url:
        fname = video_url.split("/api/videos/")[-1].split("?")[0]
        candidate = UPLOADS_DIR / fname
        if candidate.exists():
            target_video_path = candidate

    # Check video_filename
    if not target_video_path and video_filename:
        candidates = [
            UPLOADS_DIR / video_filename,
            BASE_DIR / "assets" / video_filename,
            BASE_DIR.parent / "frontend" / "public" / video_filename,
        ]
        for c in candidates:
            if c.exists():
                target_video_path = c
                break

        # Fuzzy match filename in UPLOADS_DIR if exact match wasn't found
        if not target_video_path:
            clean_stem = Path(video_filename).stem.lower().replace(" ", "_")
            for f in sorted(
                UPLOADS_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True
            ):
                if not f.name.startswith(("chunk_", "full_", "test_")) and (
                    clean_stem in f.name.lower() or f.name.lower() in clean_stem
                ):
                    target_video_path = f
                    break

    # Remote video (e.g. Supabase storage signed URL) - fetched by the worker.
    remote_url: str | None = None
    if (
        not target_video_path
        and video_url
        and video_url.startswith(("http://", "https://"))
    ):
        if "football_match_demo" in video_url:
            local_demo = (
                BASE_DIR.parent / "frontend" / "public" / "football_match_demo.mp4"
            )
            if local_demo.exists():
                target_video_path = local_demo
        elif not video_url.startswith("http://127.0.0.1") and not video_url.startswith(
            "http://localhost"
        ):
            # Deliberately NOT downloaded here. Pulling tens of megabytes from
            # Supabase inside the request holds the HTTP response open for the
            # whole transfer, and the browser gives up first - which reaches the
            # user as "Failed to fetch", and only for sessions that have no
            # local copy. The worker fetches it, so this endpoint answers at once.
            remote_url = video_url

    # Fallback to most recently uploaded session video in UPLOADS_DIR.
    # Not used when a remote URL was given: analysing an unrelated video is far
    # worse than reporting that the session's own video could not be fetched,
    # because the results look perfectly valid but belong to another match.
    substituted_video = False
    if not target_video_path and not remote_url:
        uploaded_videos = sorted(
            [
                f
                for f in UPLOADS_DIR.glob("*.mp4")
                if not f.name.startswith("chunk_")
                and not f.name.startswith("full_")
                and not f.name.startswith("test_")
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if uploaded_videos:
            target_video_path = uploaded_videos[0]
            substituted_video = True
            logger.warning(
                f"No match for '{video_filename}'; falling back to the most "
                f"recent upload: {target_video_path.name}"
            )

    if not remote_url and (not target_video_path or not target_video_path.exists()):
        demo_candidate = (
            BASE_DIR.parent / "frontend" / "public" / "football_match_demo.mp4"
        )
        if demo_candidate.exists():
            target_video_path = demo_candidate
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide a valid video file, video_filename, or video_url.",
            )

    # 3. Pitch calibration: explicit payload, else the one saved for this video.
    pitch_mapper: PitchMapper | None = None
    if homography:
        try:
            pitch_mapper = PitchMapper.from_dict(json.loads(homography))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            raise HTTPException(status_code=422, detail=f"Invalid homography: {e!s}")
    else:
        known_names = (
            target_video_path.name if target_video_path else None,
            video_filename,
        )
        for name in known_names:
            if name:
                pitch_mapper = load_calibration(calibrations_dir(), name)
                if pitch_mapper is not None:
                    break
    if require_calibration and pitch_mapper is None:
        raise HTTPException(
            status_code=409,
            detail="Pitch calibration required: place the field landmarks first.",
        )

    # Goal landmarks (goals are detected only from the marked goal mouths).
    goal_mouths = []
    for name in (target_video_path.name if target_video_path else None, video_filename):
        if name:
            goal_mouths = load_goal_mouths(calibrations_dir(), name)
            if goal_mouths:
                break

    # Registered camera pair: match events + possession come from its event log, so
    # pass/goal/foul detection is skipped. Every other video runs unchanged.
    reference = None
    if target_video_path is not None:
        pair = reference_events.pair_for_video(
            target_video_path.name, [target_video_path.parent]
        )
        if pair is not None:
            try:
                reference = reference_events.load_reference_log(pair)
                run_fouls = False
            except (OSError, ValueError, KeyError) as e:
                logger.warning(f"Reference log for {pair['id']} unreadable: {e}")

    # 4. Cache: same video bytes -> reuse the finished run's logs.
    run_cache_key = None
    if target_video_path is not None and target_video_path.exists():
        try:
            # Video content only: landmarks/settings changes reuse the stored run.
            run_cache_key = analysis_cache.video_key(target_video_path)
        except OSError as e:
            logger.warning(f"Analysis cache key failed: {e}")

    # 4b. Per-frame detection logs: every analysed frame's detections are saved
    # as the run goes (so each finished 5 s chunk's logs survive a stop/crash),
    # and a re-run of the same video reuses them instead of running the model.
    detect_fn = _make_detect_fn(confidence_threshold, parsed_class_confidences)
    foul_fn = (
        (lambda frame: run_foul_model(frame, foul_confidences)) if run_fouls else None
    )
    detection_logs = []
    if target_video_path is not None and target_video_path.exists():
        try:
            det_settings = {
                "model": model_config.ACTIVE_MODEL_FILENAME,
                "imgsz": model_config.INFER_IMGSZ,
                "confidence_threshold": confidence_threshold,
                "class_confidences": parsed_class_confidences,
            }
            main_log = analysis_cache.DetectionLog(
                analysis_cache.detection_log_path(
                    UPLOADS_DIR, target_video_path, det_settings, "main"
                )
            )
            detect_fn = main_log.wrap(detect_fn)
            detection_logs.append(main_log)
            if foul_fn is not None:
                foul_log = analysis_cache.DetectionLog(
                    analysis_cache.detection_log_path(
                        UPLOADS_DIR,
                        target_video_path,
                        {"foul_confidences": foul_confidences},
                        "fouls",
                    )
                )
                foul_fn = foul_log.wrap(foul_fn)
                detection_logs.append(foul_log)
            logger.info(
                f"Detection log: {len(main_log.cache)} frames already analysed for "
                f"{target_video_path.name}"
            )
        except OSError as e:
            logger.warning(f"Detection log unavailable: {e}")

    # 5. Create job and start background progressive processing
    job = create_annotation_job(
        detection_logs=detection_logs,
        cache_key=run_cache_key,
        reference=reference,
        video_source_path=target_video_path,
        remote_video_url=remote_url,
        substituted_video=substituted_video,
        uploads_dir=UPLOADS_DIR,
        chunk_duration_sec=chunk_duration,
        confidence_threshold=confidence_threshold,
        class_confidences=parsed_class_confidences,
        burn_boxes=burn_boxes,
        parse_detections_fn=parse_detections,
        model_obj=model,
        infer_fps=infer_fps,
        detect_fn=detect_fn,
        pitch_mapper=pitch_mapper,
        max_duration_sec=max_duration,
        passes_only=passes_only,
        goal_mouths=goal_mouths,
        foul_detect_fn=foul_fn,
        foul_class_confidences=foul_confidences if run_fouls else None,
    )

    return {
        "success": True,
        "job_id": job["job_id"],
        "status": job["status"],
        "chunk_duration": chunk_duration,
        "class_confidences": job["class_confidences"],
        "infer_fps": job["infer_fps"],
        "calibrated": pitch_mapper is not None,
        "goals_marked": len(goal_mouths),
        # Goals are detected either way: marked landmarks, else YOLO goal boxes.
        "goal_detection_mode": "landmarks" if goal_mouths else "auto",
        "passes_only": passes_only,
        "detect_fouls": run_fouls,
        "foul_model_loaded": FOUL_MODEL_LOADED,
        "events_source": "reference_log" if reference else "detected",
        "from_cache": bool(job.get("from_cache")),
        "message": "Loaded from cache: this video was already analysed with these settings."
        if job.get("from_cache")
        else "Background annotation started. 5-second subvideos will stream progressively as they finish.",
    }


@app.get("/api/background-jobs/{job_id}")
def get_background_job_endpoint(job_id: str):
    """Retrieve progressive annotation status and completed 5-second subvideo URLs."""
    job = get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/api/background-jobs")
def list_background_jobs_endpoint():
    """List all background annotation jobs."""
    return {"jobs": list_all_jobs()}


class RenderSyncRequest(BaseModel):
    video_a_filename: str
    video_b_filename: str
    offset_seconds: float = 0.0
    start_delay_a: float = 0.0
    start_delay_b: float = 0.0


class MergeSideBySideRequest(BaseModel):
    """Camera 1 (left) + Camera 2 (right) merged into one clap-aligned MP4.

    `trim_start_a` / `trim_start_b` are each feed's sync point (its clap time), so the
    merge starts from the synchronized moment in both feeds and merged 0:00 is the
    same real-world instant on both halves. With `trim_to_overlap` the merge also ends
    when the first feed runs out, so both halves show footage for the whole file.
    """

    video_a_filename: str
    video_b_filename: str
    trim_start_a: float = Field(0.0, ge=0.0)
    trim_start_b: float = Field(0.0, ge=0.0)
    trim_to_overlap: bool = True
    start_delay_a: float = 0.0
    start_delay_b: float = 0.0
    output_height: int | None = Field(1080, ge=120, le=2160)
    title: str | None = None
    # Camera 2 dragged over Camera 1: shared strip (fraction of Camera 2's width),
    # kept once with the seam in its middle; plus a vertical nudge (fraction of height).
    overlap_ratio: float = Field(0.0, ge=0.0, le=0.9)
    offset_y_ratio: float = Field(0.0, ge=-0.5, le=0.5)


@app.post("/api/sync-training-videos")
def sync_training_videos_endpoint(
    file_a: UploadFile | None = File(None),  # noqa: B008
    file_b: UploadFile | None = File(None),  # noqa: B008
    video_a_filename: str | None = Form(None),
    video_b_filename: str | None = Form(None),
):
    """Synchronizes two training video feeds (e.g. multi-camera drill setup) by detecting the audio clap sound.

    Computes millisecond-precision offset, audio waveforms, and returns preview URLs for both
    original side-by-side and clap-synchronized playback.
    """
    sync_id = f"sync_{uuid.uuid4().hex[:10]}"
    session_dir = SYNC_DIR / sync_id
    session_dir.mkdir(parents=True, exist_ok=True)

    path_a: Path | None = None
    path_b: Path | None = None

    # Handle Video A
    if file_a and hasattr(file_a, "read") and getattr(file_a, "filename", None):
        ext_a = Path(file_a.filename).suffix.lower() or ".mp4"
        clean_a = Path(file_a.filename).stem.replace(" ", "_")
        path_a = session_dir / f"angle_a_{clean_a}{ext_a}"
        with open(path_a, "wb") as f:
            shutil.copyfileobj(file_a.file, f)
    elif video_a_filename:
        candidates = [
            UPLOADS_DIR / video_a_filename,
            BASE_DIR.parent / "frontend" / "public" / video_a_filename,
            ASSETS_DIR / video_a_filename,
        ]
        for c in candidates:
            if c.exists():
                path_a = c
                break

    # Handle Video B
    if file_b and hasattr(file_b, "read") and getattr(file_b, "filename", None):
        ext_b = Path(file_b.filename).suffix.lower() or ".mp4"
        clean_b = Path(file_b.filename).stem.replace(" ", "_")
        path_b = session_dir / f"angle_b_{clean_b}{ext_b}"
        with open(path_b, "wb") as f:
            shutil.copyfileobj(file_b.file, f)
    elif video_b_filename:
        candidates = [
            UPLOADS_DIR / video_b_filename,
            BASE_DIR.parent / "frontend" / "public" / video_b_filename,
            ASSETS_DIR / video_b_filename,
        ]
        for c in candidates:
            if c.exists():
                path_b = c
                break

    # Default fallbacks if demo requested or missing
    demo_fallback = BASE_DIR.parent / "frontend" / "public" / "football_match_demo.mp4"
    uploaded_mps = [
        f
        for f in sorted(
            UPLOADS_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not f.name.startswith("chunk_")
        and not f.name.startswith("full_")
        and not f.name.startswith("synced_")
        and not f.name.startswith("merged_")
    ]

    if not path_a:
        path_a = uploaded_mps[0] if uploaded_mps else demo_fallback

    if not path_b:
        path_b = (
            uploaded_mps[1]
            if len(uploaded_mps) > 1
            else (uploaded_mps[0] if uploaded_mps else demo_fallback)
        )

    if not path_a or not path_a.exists() or not path_b or not path_b.exists():
        raise HTTPException(
            status_code=400,
            detail="Could not resolve Video A and Video B for synchronization.",
        )

    # Perform synchronization via audio clap detection and cross-correlation
    sync_result = synchronize_two_videos(path_a, path_b)

    def get_url(p: Path) -> str:
        try:
            rel = p.relative_to(UPLOADS_DIR)
            return f"http://127.0.0.1:8000/api/videos/{rel.as_posix()}"
        except ValueError:
            return f"/api/videos/{p.name}"

    sync_result["sync_id"] = sync_id
    # Registered camera pair (by file hash): the UI shows it was recognised and
    # pre-fills the merge layout its saved homography / goals belong to.
    sync_result["reference_pair"] = None
    try:
        pair = reference_events.find_pair(path_a, path_b)
        if pair is not None:
            sync_result["reference_pair"] = reference_events.pair_summary(pair)
    except (OSError, ValueError, KeyError) as e:
        logger.warning(f"Reference pair check failed during sync: {e}")
    sync_result["video_a"]["video_url"] = get_url(path_a)
    sync_result["video_b"]["video_url"] = get_url(path_b)
    sync_result["video_a"]["filename"] = path_a.name
    sync_result["video_b"]["filename"] = path_b.name

    return sync_result


def _resolve_sync_source(video_filename: str) -> Path | None:
    """Locates a synchronization source video inside the uploads tree."""
    name = Path(video_filename).name  # no path traversal
    direct = UPLOADS_DIR / name
    if direct.exists() and direct.is_file():
        return direct
    for p in UPLOADS_DIR.rglob(name):
        if p.is_file():
            return p
    return _resolve_local_video(name)


@app.post("/api/render-synced-video")
def render_synced_video_endpoint(req: RenderSyncRequest):
    """Renders composite side-by-side synchronized comparison video via FFmpeg."""
    path_a = _resolve_sync_source(req.video_a_filename)
    path_b = _resolve_sync_source(req.video_b_filename)

    if not path_a or not path_b:
        raise HTTPException(
            status_code=404, detail="One or both video sources could not be located."
        )

    render_name = f"synced_{uuid.uuid4().hex[:8]}.mp4"
    output_path = SYNC_DIR / render_name

    ok = render_side_by_side_video(
        path_a,
        path_b,
        offset_seconds=req.offset_seconds,
        output_path=output_path,
        start_delay_a=req.start_delay_a,
        start_delay_b=req.start_delay_b,
    )
    if not ok or not output_path.exists():
        raise HTTPException(
            status_code=500, detail="Failed to render side-by-side synced video."
        )

    rel_url = f"/api/videos/sync_sessions/{render_name}"
    return {
        "success": True,
        "synced_video_url": f"http://127.0.0.1:8000{rel_url}",
        "relative_url": rel_url,
    }


@app.post("/api/merge-side-by-side")
def merge_side_by_side_endpoint(req: MergeSideBySideRequest):
    """Merges two clap-synchronized camera feeds into ONE horizontal side-by-side MP4.

    Camera 1 lands on the left half and Camera 2 on the right half. The merge starts
    at the synchronized moment in both feeds, each pane keeps its own aspect ratio,
    and the merged file is written into the regular uploads folder so it can be used
    as a single input for the detection pipeline (calibration, analysis, annotation).
    """
    path_a = _resolve_sync_source(req.video_a_filename)
    path_b = _resolve_sync_source(req.video_b_filename)

    if not path_a or not path_b:
        raise HTTPException(
            status_code=404,
            detail="One or both camera videos could not be located for merging.",
        )

    plan = build_merge_plan(
        path_a,
        path_b,
        start_delay_a=req.start_delay_a,
        start_delay_b=req.start_delay_b,
        trim_start_a=req.trim_start_a,
        trim_start_b=req.trim_start_b,
        trim_to_overlap=req.trim_to_overlap,
        target_height=req.output_height,
        overlap_ratio=req.overlap_ratio,
        offset_y_ratio=req.offset_y_ratio,
    )
    if plan["master_duration"] <= 0.2:
        raise HTTPException(
            status_code=422,
            detail=(
                "The two feeds do not overlap after the sync point, so there is "
                "nothing to merge. Check the detected clap positions."
            ),
        )

    raw_stem = (req.title or "merged_cameras").strip() or "merged_cameras"
    safe_stem = "".join(
        ch if (ch.isalnum() or ch in "-_") else "_" for ch in raw_stem.replace(" ", "_")
    )[:48]
    merged_name = f"merged_{safe_stem}_{uuid.uuid4().hex[:8]}.mp4"
    output_path = UPLOADS_DIR / merged_name
    rel_url = f"/api/videos/{merged_name}"

    job = create_merge_job(
        path_a,
        path_b,
        output_path=output_path,
        relative_url=rel_url,
        start_delay_a=req.start_delay_a,
        start_delay_b=req.start_delay_b,
        trim_start_a=req.trim_start_a,
        trim_start_b=req.trim_start_b,
        trim_to_overlap=req.trim_to_overlap,
        target_height=req.output_height,
        overlap_ratio=req.overlap_ratio,
        offset_y_ratio=req.offset_y_ratio,
    )
    # Known camera pair (matched by file hash): link its event log and restore its
    # saved homography / goal landmarks onto the new merged file.
    reference_pair = None
    try:
        reference_pair = reference_events.find_pair(path_a, path_b)
        if reference_pair is not None:
            reference_events.attach_to_merged(
                output_path, reference_pair, calibrations_dir()
            )
            reference_events.save_layout(
                reference_pair,
                {
                    "overlap_ratio": req.overlap_ratio,
                    "offset_y_ratio": req.offset_y_ratio,
                    "output_height": req.output_height,
                },
            )
            logger.info(f"Merge {merged_name}: reference pair {reference_pair['id']}")
    except (OSError, ValueError, KeyError) as e:
        logger.warning(f"Reference pair check failed: {e}")
    return {
        "success": True,
        **job,
        "reference_pair": reference_pair["id"] if reference_pair else None,
    }


@app.get("/api/merge-jobs/{job_id}")
def get_merge_job_endpoint(job_id: str):
    """Progress of a side-by-side merge job."""
    job = get_merge_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Merge job '{job_id}' not found.")
    return job


# --- Standalone passing drills (separate from match pass detection) ---------

DRILLS_DIR = UPLOADS_DIR / "drills"


class PassingDrillRequest(BaseModel):
    video_filename: str
    players: int = Field(2, ge=2, le=3)
    conf: float = Field(0.3, gt=0, lt=1)
    # Seconds a player must hold the ball to count; frames only if sec is null.
    debounce_sec: float | None = Field(0.2, gt=0, le=3)
    debounce_frames: int = Field(4, ge=1, le=120)
    timeout_sec: float = Field(3.0, gt=0, le=30)
    far_y_ratio: float = Field(0.65, gt=0, lt=1)
    far_max_height_ratio: float | None = Field(None, gt=0, le=1)
    frame_stride: int = Field(1, ge=1, le=10)
    max_duration: float | None = Field(None, gt=0)


@app.post("/api/drills/passing")
def start_passing_drill(req: PassingDrillRequest):
    """Counts passes in a 2-player (LEFT/RIGHT) or 3-player (+FAR) passing drill."""
    path = _resolve_local_video(req.video_filename)
    if path is None:
        raise HTTPException(
            status_code=404, detail=f"Video '{req.video_filename}' not found."
        )
    cfg = DrillConfig(
        num_players=req.players,
        conf=req.conf,
        debounce_frames=req.debounce_frames,
        debounce_sec=req.debounce_sec,
        timeout_sec=req.timeout_sec,
        far_y_ratio=req.far_y_ratio,
        far_max_height_ratio=req.far_max_height_ratio,
    )
    if not Path(cfg.model_path).exists():
        raise HTTPException(status_code=503, detail="Drill model best_5.pt is missing.")
    # RAG coaching feedback (2-player and 3-player triangle).
    from app.services.drill_feedback import (
        generate_drill_coach_feedback,
        warm_up_drill_coach,
    )

    warm_up_drill_coach()  # loads while the video is analysed
    return start_drill_job(
        path,
        DRILLS_DIR,
        "/api/videos/drills",
        cfg,
        frame_stride=req.frame_stride,
        max_duration=req.max_duration,
        feedback_fn=generate_drill_coach_feedback,
    )


class WallDrillRequest(BaseModel):
    video_filename: str
    conf: float = Field(0.3, gt=0, lt=1)
    debounce_sec: float = Field(0.15, gt=0, le=2)
    near_ratio: float = Field(0.45, gt=0, le=3)
    away_ratio: float = Field(0.7, gt=0, le=10)
    timeout_sec: float = Field(4.0, gt=0, le=30)
    frame_stride: int = Field(1, ge=1, le=10)
    max_duration: float | None = Field(None, gt=0)


@app.post("/api/drills/wall")
def start_wall_drill(req: WallDrillRequest):
    """Counts wall passes: ball leaves the player, hits the wall, comes back."""
    from app.services.drill_jobs import process_wall_video
    from drills.wall_drill import WallDrillConfig

    path = _resolve_local_video(req.video_filename)
    if path is None:
        raise HTTPException(
            status_code=404, detail=f"Video '{req.video_filename}' not found."
        )
    if req.away_ratio <= req.near_ratio:
        raise HTTPException(
            status_code=422, detail="away_ratio must be above near_ratio."
        )
    cfg = WallDrillConfig(
        conf=req.conf,
        debounce_sec=req.debounce_sec,
        near_ratio=req.near_ratio,
        away_ratio=req.away_ratio,
        timeout_sec=req.timeout_sec,
    )
    if not Path(cfg.model_path).exists():
        raise HTTPException(status_code=503, detail="Drill model best_5.pt is missing.")
    # RAG coaching feedback (single-player wall drill).
    from app.services.drill_feedback import (
        generate_drill_coach_feedback,
        warm_up_drill_coach,
    )

    warm_up_drill_coach()  # loads while the video is analysed
    return start_drill_job(
        path,
        DRILLS_DIR,
        "/api/videos/drills",
        cfg,
        frame_stride=req.frame_stride,
        max_duration=req.max_duration,
        process_fn=process_wall_video,
        feedback_fn=generate_drill_coach_feedback,
    )


class ConeDrillRequest(BaseModel):
    video_filename: str
    drill: str = Field(
        "cone_circuit", pattern="^(cone_circuit|cone_shuttle|cone_target)$"
    )
    target_laps: int = Field(8, ge=1, le=50)
    frame_stride: int = Field(1, ge=1, le=10)
    max_duration: float | None = Field(None, gt=0)


@app.post("/api/drills/cone")
def start_cone_drill(req: ConeDrillRequest):
    """Cone drills: 2-cone roundabout (cone_circuit), shuttle, pass at the cone."""
    from app.services.drill_jobs import process_cone_video
    from drills.cone_drill import ConeShuttleConfig, ConeTargetConfig, RoundaboutConfig

    path = _resolve_local_video(req.video_filename)
    if path is None:
        raise HTTPException(
            status_code=404, detail=f"Video '{req.video_filename}' not found."
        )
    if req.drill == "cone_target":
        cfg = ConeTargetConfig()
    elif req.drill == "cone_shuttle":
        cfg = ConeShuttleConfig(target_laps=req.target_laps)
    else:
        cfg = RoundaboutConfig(target_laps=req.target_laps)  # round both cones
    if not Path(cfg.model_path).exists():
        raise HTTPException(status_code=503, detail="Drill model best_5.pt is missing.")
    return start_drill_job(
        path,
        DRILLS_DIR,
        "/api/videos/drills",
        cfg,
        frame_stride=req.frame_stride,
        max_duration=req.max_duration,
        process_fn=process_cone_video,
    )


@app.get("/api/drills/passing/{job_id}")
def get_passing_drill(job_id: str):
    job = get_drill_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Drill job '{job_id}' not found.")
    return job


if __name__ == "__main__":
    import os

    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting server on 0.0.0.0:{port}...")
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
