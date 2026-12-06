/**
 * YOLO Video Analytics API Client
 * Connects to the local FastAPI YOLO service running at http://127.0.0.1:8000
 */

import type {
  CalibrationResult,
  DetectionBox,
  DetectionClass,
  DrillJob,
  FoulEvent,
  FoulSummary,
  GoalLandmarksData,
  GoalPointId,
  MatchStats,
  MergeJob,
  PitchLandmark,
  PlacedLandmark,
  CalibrationPreset,
  PossessionState,
  PossessionSummary,
  TacticalHeatmaps,
  TeamScore,
} from '@/types/football';

export const YOLO_API_BASE = process.env.NEXT_PUBLIC_YOLO_API_URL || 'http://127.0.0.1:8000';

export function normalizeVideoUrl(url: string | null | undefined): string {
  if (!url) return '';
  if (url.startsWith('/')) {
    return `${YOLO_API_BASE}${url}`;
  }
  return url.replace(/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?/, YOLO_API_BASE);
}

export interface YOLODetectionItem {
  id: string;
  class: string;
  label: string;
  confidence: number;
  x: number; // percentage
  y: number; // percentage
  w: number; // percentage
  h: number; // percentage
  // Team clustering & tracking (players only)
  team_id?: number | null;
  team_label?: string;
  team_color_hex?: string | null;
  team_color_name?: string | null;
  jersey_color_hex?: string | null;
  jersey_color_name?: string | null;
  track_id?: number | null;
  has_ball?: boolean;
  /** "foul_model" for boxes from the separate foul model. */
  source?: string;
}

/** Map an API detection (snake_case) to the UI DetectionBox (camelCase). */
export function toDetectionBox(d: YOLODetectionItem): DetectionBox {
  return {
    id: d.id,
    class: d.class as DetectionClass,
    label: d.label,
    confidence: d.confidence,
    x: d.x,
    y: d.y,
    w: d.w,
    h: d.h,
    teamId: d.team_id ?? null,
    teamLabel: d.team_label,
    teamColorHex: d.team_color_hex ?? null,
    teamColorName: d.team_color_name ?? null,
    jerseyColorHex: d.jersey_color_hex ?? null,
    trackId: d.track_id ?? null,
    hasBall: d.has_ball ?? false,
  };
}

export interface YOLOFrameAnalysisResult {
  success: boolean;
  detections: YOLODetectionItem[];
  class_counts: {
    player: number;
    football: number;
    'football goal': number;
    // Also referee / assistant_referee (improve_model_best.pt) via the index.
    [key: string]: number;
  };
  total_detections: number;
  inference_time_ms: number;
  session_id?: string | null;
  possession?: PossessionState;
  /**
   * Foul-model boxes (foul / fouling_player / victim) that passed the foul filters
   * (size, two players), separate from `detections`. Noise boxes are left out.
   */
  foul_detections?: YOLODetectionItem[];
  /** Foul-model boxes before filtering. */
  foul_raw_count?: number;
  /** False when the foul model is missing or detect_fouls was off. */
  fouls_enabled?: boolean;
}

export interface YOLOVideoUploadResult {
  success: boolean;
  filename: string;
  saved_name: string;
  video_url: string;
  relative_url: string;
  duration: number;
  fps: number;
  resolution: string;
  size_bytes: number;
}

export type YOLOTimeline = Record<string, {
  timestamp: number;
  detections: YOLODetectionItem[];
  foul_detections?: YOLODetectionItem[];
  counts: Record<string, number>;
  possession?: PossessionState;
}>;

export interface YOLOVideoAnalysisResult {
  success: boolean;
  filename: string;
  video_url: string;
  duration: number;
  total_frames: number;
  frames_analyzed: number;
  timeline: YOLOTimeline;
  peak_class_counts: Record<string, number>;
  avg_class_counts: Record<string, number>;
  sample_fps?: number;
  frame_step?: number;
  possession_summary?: PossessionSummary;
  fouls_enabled?: boolean;
}

export async function checkYOLOStatus(): Promise<{
  ready: boolean;
  model_file?: string;
  format?: string;
  classes?: Record<string, string>;
  foulModelLoaded?: boolean;
  foulModelFile?: string;
  foulClasses?: Record<string, string>;
  error?: string;
}> {
  try {
    const res = await fetch(`${YOLO_API_BASE}/api/model-info`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
      signal: AbortSignal.timeout(3000),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    return {
      ready: data.status === 'ready',
      model_file: data.model_file || 'improve_model_best.pt',
      format: data.format || 'onnx',
      classes: data.classes,
      foulModelLoaded: data.foul_model_loaded ?? false,
      foulModelFile: data.foul_model_filename,
      foulClasses: data.foul_classes,
    };
  } catch (err) {
    return {
      ready: false,
      error: err instanceof Error ? err.message : 'YOLO backend not reachable',
    };
  }
}

export interface FrameSessionOptions {
  /** Stable ID so the backend keeps team clusters, tracks and possession across frames. */
  sessionId?: string;
  /** Video time of the frame in seconds. */
  timestamp?: number;
  /** Clear the session's tracker before processing this frame. */
  resetSession?: boolean;
  /** Backend filename of the video, so its marked goal landmarks are used. */
  videoFilename?: string;
  /** Run the foul model on this frame too (default true on the backend). */
  detectFouls?: boolean;
}

export async function analyzeFrameWithYOLO(
  imageBase64: string,
  confidenceThreshold: number = 0.25,
  classConfidences?: Record<string, number>,
  session?: FrameSessionOptions
): Promise<YOLOFrameAnalysisResult> {
  const bodyPayload: Record<string, unknown> = {
    image: imageBase64,
    confidence_threshold: confidenceThreshold,
  };
  if (classConfidences) {
    bodyPayload.class_confidences = classConfidences;
  }
  if (session?.sessionId) {
    bodyPayload.session_id = session.sessionId;
    bodyPayload.reset_session = session.resetSession ?? false;
  }
  if (session?.timestamp !== undefined && Number.isFinite(session.timestamp)) {
    bodyPayload.timestamp = session.timestamp;
  }
  if (session?.videoFilename) {
    bodyPayload.video_filename = session.videoFilename;
  }
  if (session?.detectFouls !== undefined) {
    bodyPayload.detect_fouls = session.detectFouls;
  }

  const res = await fetch(`${YOLO_API_BASE}/api/analyze-frame`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify(bodyPayload),
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Frame analysis failed (${res.status}): ${errorText}`);
  }

  return await res.json();
}

export async function resetPossessionSession(sessionId: string): Promise<void> {
  try {
    await fetch(`${YOLO_API_BASE}/api/possession/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch {
    // Non-critical: the next frame can also request reset_session.
  }
}

export async function uploadVideoToYOLO(file: File): Promise<YOLOVideoUploadResult> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${YOLO_API_BASE}/api/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Video upload failed (${res.status}): ${errorText}`);
  }

  const data: YOLOVideoUploadResult = await res.json();
  if (data.video_url) {
    data.video_url = normalizeVideoUrl(data.relative_url || data.video_url);
  }
  return data;
}

export async function analyzeVideoWithYOLO(
  fileOrFilename: File | string,
  sampleFps: number = 10.0,
  confidenceThreshold: number = 0.25,
  classConfidences?: Record<string, number>,
  detectFouls?: boolean
): Promise<YOLOVideoAnalysisResult> {
  const formData = new FormData();
  if (typeof fileOrFilename === 'string') {
    formData.append('video_filename', fileOrFilename);
  } else {
    formData.append('file', fileOrFilename);
  }
  formData.append('sample_fps', sampleFps.toString());
  formData.append('confidence_threshold', confidenceThreshold.toString());
  if (classConfidences) {
    formData.append('class_confidences', JSON.stringify(classConfidences));
  }
  if (detectFouls !== undefined) {
    formData.append('detect_fouls', detectFouls.toString());
  }

  const res = await fetch(`${YOLO_API_BASE}/api/analyze-video`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Full video analysis failed (${res.status}): ${errorText}`);
  }

  const data: YOLOVideoAnalysisResult = await res.json();
  if (data.video_url) {
    data.video_url = normalizeVideoUrl(data.video_url);
  }
  return data;
}

export interface AnnotatedChunk {
  chunk_index: number;
  start_time: number;
  end_time: number;
  duration: number;
  video_url: string;
  relative_url: string;
  counts: Record<string, number>;
  detections_count: number;
  frames: number;
  possession?: {
    possession_percent: { team_1: number; team_2: number };
    total_losses: number;
    total_passes: number;
    events: PossessionSummary['events'];
    fouls?: TeamScore;
  };
  match_events?: MatchStats['events'];
  /** Passes between players completed in this 5s chunk (team-agnostic). */
  passes?: number;
  pass_events?: PassEvent[];
  /** Fouls confirmed in this chunk, and raw foul-model box counts. */
  fouls?: number;
  foul_events?: FoulEvent[];
  foul_counts?: Record<string, number>;
}

export interface PassEvent {
  from_player: number;
  to_player: number;
  /** Seconds in the full video: ball leaves passer / reaches receiver. */
  start_time: number;
  end_time: number;
  /** Feet positions normalised to the frame (0..1). */
  from_xy: [number, number];
  to_xy: [number, number];
  /** Pitch metres, only when the video has a landmark calibration. */
  from_pitch?: [number, number];
  to_pitch?: [number, number];
}

/** One coaching cue pinned to a window of the drill video. */
export interface DrillFeedbackEntry {
  start_sec: number;
  end_sec: number;
  /** Weakness class: "tempo" | "weight" | "first_touch" | "distribution" | "progress" | "idle". */
  weakness: string;
  /** Human-readable label for the weakness, e.g. "Passing tempo". */
  label: string;
  feedback: string;
  /** False when the cue is a fixed fallback line rather than retrieved from the knowledge base. */
  grounded: boolean;
  /** Passes detected inside this window. */
  passes: number;
  sources: string[];
}

/** Short coaching feedback for a passes drill (backend/Rag_Passes_Drill/drill_feedback.py). */
export interface DrillFeedback {
  feedback: string;
  stats: Record<string, string | number | null>;
  /** Knowledge-base pages the feedback was grounded on, e.g. "file.pdf, p. 2". */
  sources: string[];
  /** Gemini model that produced it; null when no LLM call was needed (0 passes). */
  model: string | null;
  /** False when nothing cleared the retrieval similarity threshold. */
  grounded?: boolean;
  /** One cue per `window_sec` of video, in order. Empty when the drill had no passes. */
  timeline?: DrillFeedbackEntry[];
  window_sec?: number;
  span_sec?: number;
  /** LLM calls actually made: one per distinct weakness, not one per window. */
  llm_calls?: number;
  /** True while the video is still being analysed: more windows are coming, and
   *  cues still showing `grounded: false` may be upgraded as generation lands. */
  partial?: boolean;
}

export interface MatchLogUrls {
  players_csv: string;
  ball_csv: string;
  events_json: string;
  match_stats_json: string;
  heatmaps_json?: string;
}

/** Tactical heatmaps (team x phase, ball, per player) for a background job. */
export async function fetchTacticalHeatmaps(url: string): Promise<TacticalHeatmaps | null> {
  try {
    const res = await fetch(`${url}${url.includes('?') ? '&' : '?'}_=${Date.now()}`, {
      headers: { Accept: 'application/json' },
      cache: 'no-store',
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export interface BackgroundAnnotationJob {
  job_id: string;
  status: 'processing' | 'completed' | 'failed';
  progress_percent: number;
  total_chunks: number;
  completed_chunks: number;
  current_chunk_processing: number;
  duration_sec: number;
  chunk_duration_sec: number;
  confidence_threshold: number;
  class_confidences: Record<string, number>;
  infer_fps?: number;
  infer_interval_frames?: number | null;
  possession_summary?: PossessionSummary | null;
  /** True when a landmark (homography) calibration was applied. */
  calibrated?: boolean;
  /** Goals the user marked for this video (0 = goals detected automatically). */
  goals_marked?: number;
  goal_detection_mode?: 'landmarks' | 'auto';
  match_stats?: MatchStats | null;
  /** Running total of passes across completed 5s chunks (no double counting). */
  total_passes?: number;
  /** Started from the Passes tab: no team classification or match analytics. */
  passes_only?: boolean;
  /** Passes tab: whole-drill sentence plus a per-window cue timeline (RAG over passing-drill documents + Gemini). */
  drill_feedback?: DrillFeedback | null;
  /** Foul model runs on this job (needs the model file and team tracking). */
  detect_fouls?: boolean;
  foul_class_confidences?: Record<string, number> | null;
  /** Running foul summary (also in possession_summary.fouls). */
  fouls?: FoulSummary | null;
  logs?: MatchLogUrls | null;
  resolution?: string;
  output_resolution?: string;
  chunks: AnnotatedChunk[];
  full_video_url: string | null;
  full_relative_url: string | null;
  error: string | null;
}

/** fetch that fails instead of hanging forever when the analytics server stops answering. */
async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (controller.signal.aborted) {
      throw new Error(
        `The analytics server at ${YOLO_API_BASE} did not respond within ${Math.round(timeoutMs / 1000)}s. ` +
          'Check that exactly one backend is running on that port, then try again.'
      );
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function startBackgroundAnnotation(options: {
  file?: File;
  videoFilename?: string;
  videoUrl?: string;
  chunkDuration?: number;
  confidenceThreshold?: number;
  classConfidences?: Record<string, number>;
  burnBoxes?: boolean;
  /** Inference rate for chunk rendering (15 fps = 2-frame stride on 30 fps video). */
  inferFps?: number;
  /** Refuse to start when no landmark calibration is saved for the video. */
  requireCalibration?: boolean;
  /** Only analyse the first N seconds (useful for long full-match videos). */
  maxDuration?: number;
  /** Pass counting only: skips team classification and possession analytics. */
  passesOnly?: boolean;
  /** Run the foul model too (ignored with passesOnly or without the model). */
  detectFouls?: boolean;
}): Promise<{
  success: boolean;
  job_id: string;
  status: string;
  chunk_duration: number;
  class_confidences: Record<string, number>;
  infer_fps?: number;
  detect_fouls?: boolean;
  foul_model_loaded?: boolean;
  message: string;
}> {
  const formData = new FormData();
  if (options.file) formData.append('file', options.file);
  if (options.videoFilename) formData.append('video_filename', options.videoFilename);
  if (options.videoUrl) formData.append('video_url', options.videoUrl);
  formData.append('chunk_duration', (options.chunkDuration ?? 5.0).toString());
  formData.append('confidence_threshold', (options.confidenceThreshold ?? 0.25).toString());
  formData.append('burn_boxes', (options.burnBoxes ?? true).toString());
  formData.append('infer_fps', (options.inferFps ?? 15.0).toString());
  if (options.requireCalibration) formData.append('require_calibration', 'true');
  if (options.passesOnly) formData.append('passes_only', 'true');
  if (options.detectFouls !== undefined) {
    formData.append('detect_fouls', options.detectFouls.toString());
  }
  if (options.maxDuration && options.maxDuration > 0) {
    formData.append('max_duration', options.maxDuration.toString());
  }

  if (options.classConfidences) {
    formData.append('class_confidences', JSON.stringify(options.classConfidences));
  }

  const res = await fetchWithTimeout(
    `${YOLO_API_BASE}/api/background-annotate`,
    { method: 'POST', body: formData },
    60_000
  );

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Start background annotation failed (${res.status}): ${errorText}`);
  }

  return await res.json();
}

export async function getBackgroundJobStatus(jobId: string): Promise<BackgroundAnnotationJob> {
  const res = await fetchWithTimeout(
    `${YOLO_API_BASE}/api/background-jobs/${jobId}`,
    { method: 'GET', headers: { Accept: 'application/json' } },
    15_000
  );

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Failed to get job status (${res.status}): ${errorText}`);
  }

  const job: BackgroundAnnotationJob = await res.json();
  if (job.logs) {
    job.logs = {
      players_csv: normalizeVideoUrl(job.logs.players_csv),
      ball_csv: normalizeVideoUrl(job.logs.ball_csv),
      events_json: normalizeVideoUrl(job.logs.events_json),
      match_stats_json: normalizeVideoUrl(job.logs.match_stats_json),
      heatmaps_json: job.logs.heatmaps_json ? normalizeVideoUrl(job.logs.heatmaps_json) : undefined,
    };
  }
  if (job.full_video_url) {
    job.full_video_url = normalizeVideoUrl(job.full_relative_url || job.full_video_url);
  }
  if (job.chunks && Array.isArray(job.chunks)) {
    job.chunks = job.chunks.map((chunk) => ({
      ...chunk,
      video_url: normalizeVideoUrl(chunk.relative_url || chunk.video_url),
    }));
  }
  return job;
}

export async function listBackgroundJobs(): Promise<BackgroundAnnotationJob[]> {
  const res = await fetch(`${YOLO_API_BASE}/api/background-jobs`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });

  if (!res.ok) {
    return [];
  }

  const data = await res.json();
  const jobs: BackgroundAnnotationJob[] = data.jobs || [];
  return jobs.map((job) => ({
    ...job,
    full_video_url: normalizeVideoUrl(job.full_relative_url || job.full_video_url),
    chunks: (job.chunks || []).map((chunk) => ({
      ...chunk,
      video_url: normalizeVideoUrl(chunk.relative_url || chunk.video_url),
    })),
  }));
}

/* ---------- Pitch calibration (drag-and-drop landmarks) ---------- */

export async function getPitchLandmarks(
  length = 105,
  width = 68
): Promise<{ landmarks: PitchLandmark[]; min_points: number; recommended_points: number }> {
  const res = await fetch(
    `${YOLO_API_BASE}/api/pitch/landmarks?length=${length}&width=${width}`,
    { headers: { Accept: 'application/json' } }
  );
  if (!res.ok) throw new Error(`Failed to load pitch landmarks (${res.status})`);
  return res.json();
}

/** JPEG frame of an uploaded video used as the calibration canvas. */
/** Saved landmark sets of every calibrated video (newest first), for reuse. */
export async function listCalibrationPresets(
  kind: 'homography' | 'goals'
): Promise<CalibrationPreset[]> {
  try {
    const res = await fetch(`${YOLO_API_BASE}/api/calibration-presets?kind=${kind}`, {
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) return [];
    return (await res.json()).presets ?? [];
  } catch {
    return [];
  }
}

export function videoFrameUrl(videoFilename: string, t = 1.0): string {
  const params = new URLSearchParams({ video_filename: videoFilename, t: t.toString() });
  return `${YOLO_API_BASE}/api/video-frame?${params.toString()}`;
}

export async function computeHomography(payload: {
  videoFilename: string;
  imageWidth: number;
  imageHeight: number;
  pitchLength: number;
  pitchWidth: number;
  points: PlacedLandmark[];
  save?: boolean;
}): Promise<CalibrationResult> {
  const res = await fetch(`${YOLO_API_BASE}/api/homography`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify({
      video_filename: payload.videoFilename,
      image_width: payload.imageWidth,
      image_height: payload.imageHeight,
      pitch_length: payload.pitchLength,
      pitch_width: payload.pitchWidth,
      points: payload.points,
      save: payload.save ?? true,
    }),
  });
  if (!res.ok) {
    let detail = `${res.status}`;
    try {
      const body = await res.json();
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      // keep status code
    }
    throw new Error(`Calibration failed: ${detail}`);
  }
  return res.json();
}

/** Saved calibration for a video, or null if none exists. */
export async function getSavedHomography(videoFilename: string): Promise<CalibrationResult | null> {
  try {
    const res = await fetch(
      `${YOLO_API_BASE}/api/homography?video_filename=${encodeURIComponent(videoFilename)}`,
      { headers: { Accept: 'application/json' } }
    );
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

/* ---------- Goal landmarks (goal detection uses only these) ---------- */

export async function getGoalLandmarkPoints(): Promise<{
  points: { id: GoalPointId; label: string }[];
  max_goals: number;
}> {
  const res = await fetch(`${YOLO_API_BASE}/api/goal-landmarks/points`, {
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) throw new Error(`Goal landmark points failed (${res.status})`);
  return await res.json();
}

export async function getGoalLandmarks(videoFilename: string): Promise<GoalLandmarksData | null> {
  try {
    const res = await fetch(
      `${YOLO_API_BASE}/api/goal-landmarks?video_filename=${encodeURIComponent(videoFilename)}`,
      { headers: { Accept: 'application/json' } }
    );
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function saveGoalLandmarks(payload: {
  videoFilename: string;
  imageWidth: number;
  imageHeight: number;
  goals: {
    id: string;
    side: 'left' | 'right' | null;
    label: string;
    /** Clicked points in pixels of the frame image. */
    points: { id: GoalPointId; x: number; y: number }[];
  }[];
}): Promise<GoalLandmarksData> {
  const res = await fetch(`${YOLO_API_BASE}/api/goal-landmarks`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      video_filename: payload.videoFilename,
      image_width: payload.imageWidth,
      image_height: payload.imageHeight,
      goals: payload.goals,
    }),
  });
  if (!res.ok) {
    let detail = '';
    try {
      detail = (await res.json()).detail;
    } catch {
      detail = await res.text();
    }
    throw new Error(detail || `Saving goal landmarks failed (${res.status})`);
  }
  return await res.json();
}

export async function deleteGoalLandmarks(videoFilename: string): Promise<void> {
  await fetch(
    `${YOLO_API_BASE}/api/goal-landmarks?video_filename=${encodeURIComponent(videoFilename)}`,
    { method: 'DELETE' }
  );
}

export interface SyncVideosPayload {
  fileA?: File;
  fileB?: File;
  videoAFilename?: string;
  videoBFilename?: string;
}

export async function syncTrainingVideos(payload: SyncVideosPayload) {
  const formData = new FormData();
  if (payload.fileA) formData.append('file_a', payload.fileA);
  if (payload.fileB) formData.append('file_b', payload.fileB);
  if (payload.videoAFilename) formData.append('video_a_filename', payload.videoAFilename);
  if (payload.videoBFilename) formData.append('video_b_filename', payload.videoBFilename);

  const res = await fetch(`${YOLO_API_BASE}/api/sync-training-videos`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Video synchronization failed (${res.status}): ${errorText}`);
  }

  const data = await res.json();
  if (data.video_a?.video_url) {
    data.video_a.video_url = normalizeVideoUrl(data.video_a.video_url);
  }
  if (data.video_b?.video_url) {
    data.video_b.video_url = normalizeVideoUrl(data.video_b.video_url);
  }
  return data;
}

export async function renderSyncedVideo(params: {
  videoAFilename: string;
  videoBFilename: string;
  offsetSeconds: number;
  startDelayA?: number;
  startDelayB?: number;
}): Promise<{
  success: boolean;
  synced_video_url: string;
  relative_url: string;
}> {
  const res = await fetch(`${YOLO_API_BASE}/api/render-synced-video`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      video_a_filename: params.videoAFilename,
      video_b_filename: params.videoBFilename,
      offset_seconds: params.offsetSeconds,
      start_delay_a: params.startDelayA ?? 0.0,
      start_delay_b: params.startDelayB ?? 0.0,
    }),
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Failed to render synchronized video (${res.status}): ${errorText}`);
  }

  const data = await res.json();
  return {
    ...data,
    synced_video_url: normalizeVideoUrl(data.relative_url || data.synced_video_url),
  };
}


function normalizeMergeJob(job: MergeJob): MergeJob {
  return {
    ...job,
    merged_video_url: job.relative_url
      ? normalizeVideoUrl(job.relative_url)
      : job.merged_video_url
        ? normalizeVideoUrl(job.merged_video_url)
        : null,
  };
}

/**
 * Starts the background merge of two clap-synchronized camera feeds into a single
 * horizontal side-by-side MP4 (Camera 1 left, Camera 2 right).
 */
export async function startSideBySideMerge(params: {
  videoAFilename: string;
  videoBFilename: string;
  /** Sync point (clap time) inside each feed: the merge starts from there. */
  trimStartA?: number;
  trimStartB?: number;
  /** End the merge when the first feed runs out, so both halves always show footage. */
  trimToOverlap?: boolean;
  outputHeight?: number;
  title?: string;
  /** Fraction of Camera 2's width dragged over Camera 1 (0 = side by side). */
  overlapRatio?: number;
  /** Camera 2's vertical shift as a fraction of the height. */
  offsetYRatio?: number;
}): Promise<MergeJob> {
  const res = await fetch(`${YOLO_API_BASE}/api/merge-side-by-side`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      video_a_filename: params.videoAFilename,
      video_b_filename: params.videoBFilename,
      trim_start_a: params.trimStartA ?? 0.0,
      trim_start_b: params.trimStartB ?? 0.0,
      trim_to_overlap: params.trimToOverlap ?? true,
      output_height: params.outputHeight ?? 1080,
      title: params.title,
      overlap_ratio: params.overlapRatio ?? 0,
      offset_y_ratio: params.offsetYRatio ?? 0,
    }),
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Failed to start side-by-side merge (${res.status}): ${errorText}`);
  }

  return normalizeMergeJob(await res.json());
}

export async function getMergeJobStatus(jobId: string): Promise<MergeJob> {
  const res = await fetch(`${YOLO_API_BASE}/api/merge-jobs/${jobId}`);
  if (!res.ok) {
    throw new Error(`Failed to read merge job status (${res.status}).`);
  }
  return normalizeMergeJob(await res.json());
}

/** Downloads a merged video from the backend and wraps it in a File for re-upload. */
export async function fetchVideoAsFile(url: string, filename: string): Promise<File> {
  const res = await fetch(normalizeVideoUrl(url));
  if (!res.ok) {
    throw new Error(`Could not download the merged video (${res.status}).`);
  }
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type || 'video/mp4' });
}

// --- Standalone passing drills ---------------------------------------------

export interface PassingDrillOptions {
  players: 2 | 3;
  conf?: number;
  debounce_frames?: number;
  debounce_sec?: number | null;
  timeout_sec?: number;
  far_y_ratio?: number;
  far_max_height_ratio?: number | null;
  frame_stride?: number;
  max_duration?: number | null;
}

function withDrillUrls(job: DrillJob): DrillJob {
  return {
    ...job,
    video_url: job.video_url ? normalizeVideoUrl(job.video_url) : null,
    csv_url: job.csv_url ? normalizeVideoUrl(job.csv_url) : null,
    json_url: job.json_url ? normalizeVideoUrl(job.json_url) : null,
    heatmap_urls: job.heatmap_urls
      ? Object.fromEntries(
          Object.entries(job.heatmap_urls).map(([k, v]) => [k, v ? normalizeVideoUrl(v) : v])
        )
      : job.heatmap_urls,
  };
}

export interface WallDrillOptions {
  conf?: number;
  debounce_sec?: number;
  near_ratio?: number;
  away_ratio?: number;
  timeout_sec?: number;
  frame_stride?: number;
  max_duration?: number | null;
}

/** Wall passing drill; poll it with getPassingDrillJob (same job store). */
export async function startWallDrill(
  videoFilename: string,
  options: WallDrillOptions,
): Promise<DrillJob> {
  const res = await fetch(`${YOLO_API_BASE}/api/drills/wall`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_filename: videoFilename, ...options }),
  });
  if (!res.ok) {
    throw new Error(`Failed to start wall drill (${res.status}): ${await res.text()}`);
  }
  return withDrillUrls(await res.json());
}

export async function startConeDrill(
  videoFilename: string,
  drill: import('@/types/football').ConeDrillKind,
  targetLaps = 8,
): Promise<DrillJob> {
  const res = await fetch(`${YOLO_API_BASE}/api/drills/cone`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_filename: videoFilename, drill, target_laps: targetLaps }),
  });
  if (!res.ok) {
    throw new Error(`Failed to start cone drill (${res.status}): ${await res.text()}`);
  }
  return withDrillUrls(await res.json());
}

export async function startPassingDrill(
  videoFilename: string,
  options: PassingDrillOptions,
): Promise<DrillJob> {
  const res = await fetch(`${YOLO_API_BASE}/api/drills/passing`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_filename: videoFilename, ...options }),
  });
  if (!res.ok) {
    throw new Error(`Failed to start drill (${res.status}): ${await res.text()}`);
  }
  return withDrillUrls(await res.json());
}

export async function getPassingDrillJob(jobId: string): Promise<DrillJob> {
  const res = await fetch(`${YOLO_API_BASE}/api/drills/passing/${jobId}`);
  if (!res.ok) {
    throw new Error(`Drill job lookup failed (${res.status})`);
  }
  return withDrillUrls(await res.json());
}
