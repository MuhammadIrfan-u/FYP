export type PageId =
  | 'dashboard'
  | 'upload'
  | 'analysis'
  | 'passes'
  | 'training_plans'
  | 'sync_training'
  | 'events'
  | 'reports'
  | 'settings'
  | 'drill_two_player'
  | 'drill_triangle'
  | 'drill_wall'
  | 'drills_passing'
  | 'drills_cone'
  | 'drill_cone_circuit'
  | 'drill_cone_shuttle'
  | 'drill_cone_target';

export type ConeDrillKind = 'cone_circuit' | 'cone_shuttle' | 'cone_target';

export interface ConeLap {
  number: number;
  start_time: number;
  lap_sec: number;
  out_sec: number;
  circle_sec: number;
  back_sec: number;
  circle_deg: number;
  direction: 'clockwise' | 'anticlockwise' | 'none';
  tightness: number | null;
  ball_control: number | null;
}

export interface ConePass {
  number: number;
  kick_time: number;
  hit: boolean;
  miss_m: number | null;
  side: 'left' | 'right' | 'short' | 'long' | null;
  speed_mps: number | null;
  distance_m: number | null;
}

export interface DrillRatingBlock {
  rating: number;
  parts: Record<string, number>;
  verdict: string;
}

export interface ConeCircuitReport {
  laps: number;
  target_laps: number;
  completed_target: boolean;
  incomplete: number;
  incomplete_times: number[];
  lap_time: { avg_sec: number | null; fastest_sec: number | null; slowest_sec: number | null };
  phases: { out_sec: number | null; circle_sec: number | null; back_sec: number | null };
  fatigue_pct: number | null;
  consistency_score: number | null;
  directions: Record<string, number>;
  avg_tightness: number | null;
  ball_control_pct: number | null;
  laps_per_min: number;
  rating: DrillRatingBlock;
}

export interface ConeTargetReport {
  passes: number;
  hits: number;
  misses: number;
  accuracy_pct: number | null;
  best_streak: number;
  avg_miss_m: number | null;
  miss_sides: Record<string, number>;
  avg_speed_mps: number | null;
  avg_distance_m: number | null;
  passes_per_min: number;
  rating: DrillRatingBlock;
}

export interface ConeDrillSummary {
  drill: ConeDrillKind;
  cone: { box: number[]; colour: string };
  duration_sec: number;
  passes: Array<ConeLap | ConePass>;
  cone_report: ConeCircuitReport | ConeTargetReport;
}

export interface DrillPass {
  number: number;
  src: string;
  dst: string;
  direction: string;
  timestamp: number;
  travel_sec: number | null;
  hold_sec?: number | null;
  ball_travel_sec?: number | null;
}

export interface WallRep {
  number: number;
  kick_time: number;
  return_time: number;
  return_sec: number;
  hold_sec: number | null;
  max_reach: number;
  wall_side: string;
}

export interface WallReport {
  reps: number;
  misses: number;
  miss_times: number[];
  success_pct: number | null;
  reps_per_min: number;
  best_streak: number;
  return: { avg_sec: number | null; fastest_sec: number | null; slowest_sec: number | null };
  touch: { avg_hold_sec: number | null };
  tempo: { avg_gap_sec: number | null; consistency_score: number | null };
  timeline: { reps_per_minute: number[] };
  wall_sides: Record<string, number>;
  avg_reach: number | null;
  rating: {
    rating: number;
    parts: Partial<Record<'accuracy' | 'return_speed' | 'first_touch' | 'rhythm', number>>;
    verdict: string;
  };
}

export interface WallDrillSummary {
  drill: 'wall';
  total_reps: number;
  duration_sec: number;
  passes: WallRep[];
  wall_report: WallReport;
  positions?: Record<string, DrillPosition>;
  /** RAG coaching feedback: backend/Rag_Passes_Drill/drill_coach.py */
  coach_feedback?: DrillCoachFeedback;
}

export interface DrillPlayerRating {
  rating: number;
  parts: Partial<Record<'release' | 'pass_speed' | 'stability' | 'involvement', number>>;
  verdict: string;
}

export interface DrillPosition {
  avg_x_pct: number;
  avg_y_pct: number;
  spread_pct: number;
  drift_body_heights: number;
  stability: number;
  samples: number;
}

export interface DrillPlayerReport {
  passes_made: number;
  passes_received: number;
  share_pct: number;
  avg_hold_sec: number | null;
  time_on_ball_sec: number;
  avg_ball_travel_sec?: number | null;
}

export interface DrillReport {
  players: Record<string, DrillPlayerReport>;
  tempo: {
    passes_per_min: number;
    avg_gap_sec: number | null;
    fastest_gap_sec: number | null;
    slowest_gap_sec: number | null;
    consistency_score: number | null;
  };
  rallies: {
    count: number;
    longest: number;
    avg_length: number | null;
    lengths: number[];
    breakdowns: number;
    breakdown_times: number[];
  };
  timeline: {
    passes_per_minute: number[];
    first_half_passes: number;
    second_half_passes: number;
    trend_pct: number | null;
  };
  balance: {
    by_direction: Record<string, number>;
    most_used: string | null;
    least_used: string | null;
    balance_pct: number | null;
  };
  ball_travel?: {
    avg_sec: number | null;
    fastest_sec: number | null;
    slowest_sec: number | null;
    measured_passes: number;
    by_direction: Record<string, number | null>;
  };
  positions?: Record<string, DrillPosition>;
  ratings?: Record<string, DrillPlayerRating>;
  triangle?: {
    full_rotations: number;
    clockwise_passes: number;
    anticlockwise_passes: number;
    far_involvement_pct: number;
  };
}

export interface DrillSummary {
  players: number;
  total_passes: number;
  counts: Record<string, number>;
  avg_travel_sec: number | null;
  fastest_travel_sec?: number | null;
  duration_sec: number;
  frames_processed: number;
  passes: DrillPass[];
  report?: DrillReport;
  /** RAG coaching feedback (2-player and triangle): backend/Rag_Passes_Drill/drill_coach.py */
  coach_feedback?: DrillCoachFeedback;
}

/** One coaching sentence for a player, grounded on the passing knowledge base. */
export interface DrillCoachCue {
  /** "control" | "accuracy" | "weight" | "release" | "distribution" | "tempo" | "rhythm" | "stability" | "fatigue" | "involvement" | "progress" | "idle" */
  weakness: string;
  label: string;
  feedback: string;
  /** False when the line is a fixed fallback, not generated from the knowledge base. */
  grounded: boolean;
  /** Knowledge-base pages it was grounded on, e.g. "file.pdf, p. 2". */
  sources: string[];
}

/** One timeline cue, pinned to a `window_sec` slot of the drill video. */
export interface DrillCoachTimelineEntry extends DrillCoachCue {
  start_sec: number;
  end_sec: number;
  /** Passes inside this window ("idle" when the trailing span had none). */
  passes: number;
}

export interface DrillCoachFeedback {
  /** Which drill it was written for. */
  drill?: 'two_player' | 'triangle' | 'wall';
  /** One sentence for the whole drill, aimed at its main weakness. */
  feedback: string;
  /** Weakness code / label of that sentence; null when there were too few passes. */
  focus: string | null;
  label: string | null;
  /** Every team weakness found, in priority order. */
  weaknesses: string[];
  grounded: boolean;
  /** LEFT / RIGHT (/ FAR) -> their own cue. Empty for the wall drill and when there were too few passes. */
  players: Record<string, DrillCoachCue>;
  /** One cue per `window_sec` of video, each judged on the trailing `span_sec`. */
  timeline?: DrillCoachTimelineEntry[];
  window_sec?: number;
  span_sec?: number;
  stats: Record<string, unknown>;
  sources: string[];
  model: string | null;
  llm_calls: number;
}

export interface DrillJob {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  /** "feedback" while the coaching feedback is being written (video already analysed). */
  stage?: string | null;
  players: number;
  video_filename: string;
  progress: number | null;
  frames_processed: number;
  passes: DrillPass[];
  summary: DrillSummary | null;
  error: string | null;
  video_url: string | null;
  csv_url: string | null;
  json_url: string | null;
  heatmap_urls?: { ball?: string; players?: string };
  /** Same video + same settings as an earlier run: results reused, not re-run. */
  from_cache?: boolean;
}

export type DetectionClass =
  | 'player'
  | 'football'
  | 'football goal'
  | 'player with ball'
  | 'ball'
  | 'goal'
  | 'referee'
  | 'ai'
  // Foul model (fouldetection.pt), drawn alongside the main detections.
  | 'foul'
  | 'fouling_player'
  | 'victim'
  | string;

/** Classes produced by the separate foul model. */
export const FOUL_CLASSES = ['foul', 'fouling_player', 'victim'] as const;
export type FoulClass = (typeof FOUL_CLASSES)[number];

export interface DetectionBox {
  id: string;
  class: DetectionClass;
  label: string;
  confidence: number;
  x: number; // percentage 0-100
  y: number; // percentage 0-100
  w: number; // percentage width
  h: number; // percentage height
  jerseyNumber?: number;
  team?: 'Blue' | 'Red' | 'Ref';
  speed?: string;
  trail?: Array<[number, number]>;
  /** 1 or 2 for the clustered teams, 0 for an outlier (GK/referee), null if unknown. */
  teamId?: number | null;
  teamLabel?: string;
  teamColorHex?: string | null;
  teamColorName?: string | null;
  jerseyColorHex?: string | null;
  /** Persistent tracker ID (#1, #2, ...) across frames. */
  trackId?: number | null;
  hasBall?: boolean;
}

// ---------------------------------------------------------------------------
// Team clustering & ball possession (backend: app/services/team_possession.py)
// ---------------------------------------------------------------------------

export type PossessionStatus = 'idle' | 'holding' | 'not_lost' | 'lost' | 'in_transit';

export interface TeamClusterInfo {
  team_id: 1 | 2;
  label: string;
  color_hex: string | null;
  color_name: string | null;
  lab: number[] | null;
  player_count: number;
  frames_held: number;
  possession_percent: number;
  losses: number;
  passes: number;
}

export interface PossessionCarrier {
  track_id: number | null;
  team_id: number | null;
  team_label: string;
  team_color_hex: string | null;
  detection_id?: string | null;
  confidence?: number | null;
}

export interface PossessionEventItem {
  id: string;
  frame_index: number;
  timestamp: number | null;
  status: 'lost' | 'not_lost';
  possession_lost: boolean;
  from_player_id: number | null;
  from_team: number | null;
  to_player_id: number | null;
  to_team: number | null;
  description: string;
}

export interface PossessionPercent {
  team_1: number;
  team_2: number;
}

/** Per-frame possession state returned with each analyzed frame. */
export interface PossessionState {
  frame_index: number;
  timestamp: number | null;
  status: PossessionStatus;
  possession_status: PossessionStatus;
  possession_lost: boolean;
  carrier: PossessionCarrier | null;
  prev_player_id: number | null;
  prev_team: number | null;
  curr_player_id: number | null;
  curr_team: number | null;
  event: PossessionEventItem | null;
  teams: TeamClusterInfo[];
  possession_percent: PossessionPercent;
  total_losses: number;
  total_passes: number;
  teams_ready: boolean;
  /** Goal confirmed on this frame (from marked landmarks, or detected goal boxes). */
  goal_event?: GoalEvent | null;
  score?: TeamScore;
  /** True whenever goal detection runs (with or without marked landmarks). */
  goals_enabled?: boolean;
  goal_detection_mode?: GoalDetectionMode;
  /** How many goals the user marked (0 = automatic mode). */
  goals_marked?: number;
  /** Foul confirmed on this frame by the foul model. */
  foul_event?: FoulEvent | null;
  /** Fouls committed per team so far. */
  fouls?: TeamScore;
  /** True once the foul model has run for this session. */
  fouls_enabled?: boolean;
}

/** Foul from backend/app/services/foul_detection.py. */
export interface FoulEvent {
  id: string;
  type: 'foul';
  /** Video time the foul was first seen. */
  timestamp: number | null;
  confirmed_at: number | null;
  frame_index: number | null;
  /** Team that committed the foul. */
  team: number | null;
  fouling_player: number | null;
  victim_player: number | null;
  victim_team: number | null;
  confidence: number;
  /** Foul box [x, y, w, h] in percent of the frame. */
  box: number[];
  samples?: number;
  description: string;
}

export interface FoulSummary {
  enabled: boolean;
  /** Fouls committed per team. */
  fouls: TeamScore;
  total_fouls: number;
  unattributed_fouls: number;
  /** One-sample foul detections discarded as flicker. */
  flicker_rejections?: number;
  events: FoulEvent[];
}

/** "landmarks" = user-marked goals; "auto" = the model's "football goal" boxes. */
export type GoalDetectionMode = 'landmarks' | 'auto' | 'off';

/* ---------- Goal landmarks & goal detection ---------- */

export type GoalPointId =
  | 'post_left_bottom'
  | 'post_right_bottom'
  | 'post_right_top'
  | 'post_left_top';

export interface TeamScore {
  team_1: number;
  team_2: number;
}

/** One marked goal mouth; points are [x, y] in percent of the frame. */
export interface GoalLandmarkGoal {
  id: string;
  side: 'left' | 'right' | null;
  label: string;
  points: Record<GoalPointId, [number, number]>;
}

/** A saved landmark set (pitch homography or goals) of some video, reusable on others. */
export interface CalibrationPreset {
  video_filename: string;
  image_width: number | null;
  image_height: number | null;
  /** Landmarks (homography) or goals placed. */
  count: number;
  /** Unix seconds. */
  modified: number;
}

/** A camera pair recognised by file hash, with a hand-made event log. */
export interface ReferencePairInfo {
  id: string;
  /** How the pair was merged last time (its saved landmarks belong to that layout). */
  layout: { overlap_ratio: number; offset_y_ratio: number; output_height?: number | null } | null;
  has_homography: boolean;
  has_goals: boolean;
}

export interface GoalLandmarksData {
  success: boolean;
  video_filename: string;
  image_width: number;
  image_height: number;
  goals: GoalLandmarkGoal[];
}

/** Goal from backend/app/services/goal_detection.py. */
export interface GoalEvent {
  id: string;
  type: 'goal';
  /** Video time the ball first entered the goal. */
  timestamp: number | null;
  confirmed_at: number | null;
  frame_index: number | null;
  team: number | null;
  scorer: number | null;
  attribution: 'last_carrier' | 'unknown';
  goal_id: string;
  goal_label: string;
  goal_side: 'left' | 'right' | null;
  detection_mode?: 'landmarks' | 'auto';
  /** Detected goal box [x, y, w, h] in percent (auto mode only). */
  goal_box?: number[] | null;
  /** Half of the screen the goal is on. */
  screen_side?: 'left' | 'right';
  confirmation: 'dwell' | 'hidden_in_net';
  inside_samples: number;
  inside_sec: number;
  confidence: number;
  score: TeamScore;
  description: string;
}

export interface GoalSummary {
  enabled: boolean;
  goal_detection_mode?: GoalDetectionMode;
  goals_marked?: number;
  goal_mouths: GoalLandmarkGoal[];
  score: TeamScore;
  total_goals: number;
  unattributed_goals: number;
  saves: number;
  over_bar: number;
  /** Ball inside the goal on screen but in front of it (rejected). */
  in_front_rejections: number;
  goals: GoalEvent[];
}

/** Cumulative possession for a whole clip / session / background job. */
export interface PossessionSummary {
  teams: TeamClusterInfo[];
  possession_percent: PossessionPercent;
  total_losses: number;
  total_passes: number;
  losses: Record<string, number>;
  passes: Record<string, number>;
  events: PossessionEventItem[];
  frames_processed: number;
  frames_with_carrier: number;
  current_status: PossessionStatus;
  current_carrier: PossessionCarrier | null;
  teams_ready: boolean;
  active_tracks: number;
  goals?: GoalSummary;
  fouls?: FoulSummary;
}

/* ---------- Pitch calibration (homography view) ---------- */

export interface PitchLandmark {
  id: string;
  label: string;
  group: 'corners' | 'centre' | 'left' | 'right' | string;
  /** Pitch coordinates in metres (x along length, y from far touchline). */
  x: number;
  y: number;
}

/** A landmark placed on the frame, in source-video pixels. */
export interface PlacedLandmark {
  id: string;
  x: number;
  y: number;
  /** Custom pitch position (metres) — set for "bend points" dragged off a projected line. */
  pitch_x?: number;
  pitch_y?: number;
}

export interface CalibrationQuality {
  points: number;
  model: 'homography' | 'homography+tps';
  homography_rmse_m: number;
  loo_rmse_m: number | null;
  per_point: { id: string; homography_error_m: number; loo_error_m: number | null }[];
}

export interface PitchCalibration {
  version: number;
  image_width: number;
  image_height: number;
  pitch_length: number;
  pitch_width: number;
  use_tps: boolean;
  homography: number[][];
  points: { id: string; image: [number, number]; pitch: [number, number] }[];
}

export interface CalibrationResult {
  success: boolean;
  saved: boolean;
  calibration: PitchCalibration;
  quality: CalibrationQuality;
  /** Projected pitch markings, polylines of [x%, y%] in frame coordinates. */
  overlay_lines: [number, number][][];
  /** The same polylines in pitch metres, point for point (used to bend lines by drag). */
  overlay_lines_pitch?: [number, number][][];
  warnings: string[];
}

/* ---------- Pitch-space match analytics ---------- */

export type MatchEventType = 'pass' | 'interception' | 'tackle' | 'goal' | 'out' | 'foul';

export interface MatchAnalyticsEvent {
  id: string;
  type: MatchEventType;
  timestamp: number;
  team?: number | null;
  from_player?: number;
  to_player?: number;
  from_team?: number;
  distance_m?: number;
  scorer?: number | null;
  own_goal?: boolean;
  goal_side?: 'left' | 'right';
  restart?: 'throw_in' | 'corner' | 'goal_kick';
  score?: { team_1: number; team_2: number };
  /** Foul events: who fouled whom (track ids) and the fouled player's team. */
  fouling_player?: number | null;
  victim_player?: number | null;
  victim_team?: number | null;
  confidence?: number;
  fouls?: { team_1: number; team_2: number };
  start?: [number, number];
  end?: [number, number];
  description: string;
}

export interface MatchTeamStats {
  team_id: number;
  possession_percent: number;
  possession_sec: number;
  control_sec: number;
  passes_completed: number;
  passes_attempted: number;
  pass_accuracy: number | null;
  interceptions: number;
  tackles: number;
  turnovers: number;
  goals: number;
  /** Fouls committed by the team. */
  fouls?: number;
  distance_km: number;
  mean_x_m: number | null;
  shape: TeamShape | null;
}

/** Average team shape (outfield block, extreme player at each end excluded). */
export interface TeamShape {
  samples: number;
  avg_width_m: number;
  avg_depth_m: number;
  avg_centroid: [number, number];
  defending_side: 'left' | 'right' | null;
  attacking_direction: 'left' | 'right' | null;
  /** Distance of the last outfield line from the team's own goal line. */
  defensive_line_height_m: number | null;
}

export type HeatmapPhase = 'all' | 'in_possession' | 'out_of_possession';

/** Tactical heatmaps written to heatmaps.json ([row = y cell][col = x cell]). */
export interface TacticalHeatmaps {
  cell_m: number;
  nx: number;
  ny: number;
  pitch: { length: number; width: number };
  teams: { team_1: Record<HeatmapPhase, number[][]>; team_2: Record<HeatmapPhase, number[][]> };
  ball: number[][];
  players: Record<
    string,
    {
      track_id: number;
      team: number | null;
      samples: number;
      avg_position: [number, number];
      /** Sparse cells: [x cell, y cell, count]. */
      cells: [number, number, number][];
    }
  >;
  shape: { team_1: TeamShape | null; team_2: TeamShape | null };
}

export interface MatchPlayerStats {
  track_id: number;
  team: number | null;
  samples: number;
  distance_m: number;
  max_speed_kmh: number;
  avg_x_m: number;
  avg_y_m: number;
  touches: number;
  passes_completed: number;
  passes_received: number;
  turnovers: number;
  possession_sec: number;
  goals: number;
  fouls_committed?: number;
  fouls_suffered?: number;
}

export interface MatchStats {
  calibrated: boolean;
  pitch: { length: number; width: number };
  duration_analyzed_sec: number;
  samples: number;
  score: { team_1: number; team_2: number };
  possession_percent: PossessionPercent;
  teams: { team_1: MatchTeamStats; team_2: MatchTeamStats };
  attacking: { team_defending_left_goal: number | null; team_defending_right_goal: number | null };
  ball: {
    samples: number;
    detected_percent: number;
    distance_m: number;
    in_play: boolean;
    last_position: [number, number] | null;
  };
  event_counts: Partial<Record<MatchEventType, number>>;
  goals: MatchAnalyticsEvent[];
  fouls?: {
    team_1: number;
    team_2: number;
    total: number;
    unattributed: number;
    events: MatchAnalyticsEvent[];
  };
  events: MatchAnalyticsEvent[];
  players: MatchPlayerStats[];
  pass_network: { from: number; to: number; count: number }[];
  pass_network_nodes?: PassNetworkPlayer[];
  pass_map?: PassMapEntry[];
}

export interface PassMapEntry {
  id?: string;
  type: 'pass' | 'interception';
  timestamp: number;
  team: number | null;
  start: [number, number];
  end: [number, number];
  completed: boolean;
  distance_m?: number | null;
}

export interface PassNetworkPlayer {
  id: number;
  team: number | null;
  x: number;
  y: number;
  passes: number;
  received: number;
}

export type VideoStatus = 'Uploading' | 'Processing' | 'Analysing' | 'Completed' | 'Failed' | 'Uploaded';

export interface MatchVideo {
  id: string;
  filename: string;
  matchName: string;
  date: string;
  duration: string;
  size: string;
  status: VideoStatus;
  progress: number;
  thumbnail: string;
  detections: {
    players: number;
    ball: number;
    goals: number;
    referee: number;
    player_with_ball?: number;
  };
  classCounts?: {
    player?: number;
    football?: number;
    'football goal'?: number;
    referee?: number;
    assistant_referee?: number;
    [key: string]: number | undefined;
  };
  modelConfidence: number;
  timeline?: Record<string, unknown>;
  metrics: {
    passes: number;
    shots: number;
    dribbles: number;
    sprints: number;
  };
  videoPath?: string;
  videoUrl?: string;
  savedFilename?: string;
  userId?: string;
  rawDurationSeconds?: number;
}

export interface PlayerStats {
  id: string;
  number: number;
  name: string;
  position: string;
  team: string;
  role: string;
  avatar: string;
  distanceCovered: string;
  topSpeed: string;
  passAccuracy: string;
  passesCompleted: string;
  successfulDribbles: string;
  shotsOnTarget: string;
  sprints: number;
  stamina: string;
  minutesPlayed: number;
  rating: number;
  heatPoints: Array<{ x: number; y: number; intensity: number }>;
  movementPath: Array<{ x: number; y: number; label?: string; speed?: number; type: 'jog' | 'sprint' | 'walk' | 'touch' }>;
  activityIntervals: Array<{ interval: string; distanceKm: number; topSpeedKmH: number; passAcc: number }>;
}

export interface MatchEvent {
  id: string;
  time: string;
  type: 'Pass' | 'Dribble' | 'Shot' | 'Sprint' | 'Goal' | 'Interception' | 'Foul';
  playerNumber: number;
  playerName: string;
  team: string;
  outcome: string;
  details: string;
  timestampSeconds: number;
  targetPlayer?: {
    number: number;
    name: string;
  };
  passTrajectory?: {
    from: { x: number; y: number; label: string };
    to: { x: number; y: number; label: string };
    distanceMeters: number;
    curveType: 'straight' | 'through' | 'cross';
    success: boolean;
  };
}

export interface PassNetworkNode {
  id: string;
  num: number;
  name: string;
  pos: string;
  x: number; // pitch %
  y: number; // pitch %
  touches: number;
}

export interface PassNetworkLink {
  from: string;
  to: string;
  count: number;
  weight: number; // 1-5
}

export interface TeamStats {
  possession: number;
  passAccuracy: number;
  shots: number;
  shotsOnTarget: number;
  distanceCovered: string;
  formation: string;
  passesCompleted: string;
  passNetworkNodes: PassNetworkNode[];
  passNetworkLinks: PassNetworkLink[];
  attackingZones: {
    left: number;
    center: number;
    right: number;
  };
  defensiveZones: {
    highPress: number;
    midBlock: number;
    deepDefending: number;
  };
  possessionTimeline: Array<{ minute: string; dynamo: number; rapid: number }>;
}

export interface TrainingDrill {
  id: string;
  name: string;
  category: 'Recommended' | 'Dribbling' | 'Passing' | 'Shooting' | 'Defending' | 'Fitness';
  difficulty: 'Beginner' | 'Intermediate' | 'Advanced';
  duration: string;
  description: string;
  focusAreas: string[];
  image: string;
  aiRecommendedReason?: string;
}

export interface ReportItem {
  id: string;
  title: string;
  match: string;
  date: string;
  type: 'Match Report' | 'Player Report' | 'Team Performance';
  status: 'Ready' | 'Processing';
  fileSize: string;
  summary: string;
  keyMetrics: { label: string; value: string }[];
}

export interface TeamProfileSettings {
  teamName: string;
  coachName: string;
  coachLicense: string;
  season: string;
  formation: string;
  primaryColor: string;
  secondaryColor: string;
  stadium: string;
  autoDetectHeatmaps: boolean;
  yoloThreshold: number;
  frameSamplingRate: number;
  alertOnHighFatigue: boolean;
}

export interface SyncVideoChannel {
  name: string;
  filename: string;
  video_url: string;
  duration: number;
  clap_time: number;
  has_clap: boolean;
  start_delay?: number;
  waveform: number[];
}

/** Background job that merges Camera 1 + Camera 2 into one side-by-side MP4. */
export interface MergeJob {
  job_id: string;
  status: 'processing' | 'completed' | 'failed';
  progress_percent: number;
  processed_seconds: number;
  duration: number;
  width: number;
  height: number;
  fps: number;
  size_bytes: number;
  has_audio: boolean;
  source_a: string;
  source_b: string;
  start_delay_a: number;
  start_delay_b: number;
  /** Where each feed was cut so merged 0:00 is the shared sync moment. */
  trim_start_a: number;
  trim_start_b: number;
  trim_to_overlap: boolean;
  /** Registered pair id when the merged sources matched by hash. */
  reference_pair?: string | null;
  merged_filename: string;
  relative_url: string | null;
  merged_video_url: string | null;
  error: string | null;
}

export interface SyncTrainingResult {
  success: boolean;
  sync_id: string;
  video_a: SyncVideoChannel;
  video_b: SyncVideoChannel;
  started_first?: 'video_a' | 'video_b' | 'same_time';
  start_difference?: number;
  master_clap_time?: number;
  total_master_duration?: number;
  offset_seconds: number;
  sync_method: 'first_loudest_clap' | 'clap_transient' | 'cross_correlation' | 'default';
  confidence: number;
  message: string;
  /** Set when both files match a registered pair (events come from its log). */
  reference_pair?: ReferencePairInfo | null;
  /** True when the two detected claps disagreed with the audio and were re-anchored. */
  clap_corrected?: boolean;
  alignment?: {
    method: 'clap_confirmed' | 'clap_unverified' | 'audio_correlation' | 'clap_only' | 'default';
    clap_trusted: boolean;
    clap_corrected: boolean;
    clap_offset: number | null;
    clap_score: number;
    audio_offset: number | null;
    audio_score: number;
  };
}

