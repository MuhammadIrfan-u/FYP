import React, { useState, useEffect, useCallback, useRef, useMemo } from 'react';
import {
  Download,
  Upload,
  RefreshCw,
  Play,
  Film,
  Layers,
  CheckCircle2,
  Clock,
  Video,
  Users,
  ShieldAlert,
  ArrowRightLeft,
  ArrowRight,
  CircleDot,
  Trophy,
  Goal,
  Flag,
} from 'lucide-react';
import { useFootball } from '@/context/FootballContext';
import { StatusBadge } from '@/components/common/StatusBadge';
import { TacticalVideoPlayer } from '@/components/common/TacticalVideoPlayer';
import { PitchCalibrationModal } from '@/components/common/PitchCalibrationModal';
import { GoalLandmarkModal } from '@/components/common/GoalLandmarkModal';
import { MatchStatsPanel } from '@/components/common/MatchStatsPanel';
import { LiveStatsPanel } from '@/components/analysis/LiveStatsPanel';
import { DetectionSettingsPanel } from '@/components/analysis/DetectionSettingsPanel';
import {
  DetectionBox,
  FoulEvent,
  GoalEvent,
  GoalLandmarkGoal,
  PossessionCarrier,
  PossessionEventItem,
  PossessionState,
  PossessionStatus,
  PossessionSummary,
  TeamClusterInfo,
} from '@/types/football';
import {
  analyzeVideoWithYOLO,
  checkYOLOStatus,
  getBackgroundJobStatus,
  getGoalLandmarks,
  getSavedHomography,
  YOLOTimeline,
} from '@/lib/yoloApi';

const BATCH_SAMPLE_FPS = 10.0;
const MAX_LIVE_EVENTS = 150;

/** Unified possession data shown in the Team Grouping & Ball Possession section. */
interface PossessionView {
  source: 'Live' | 'Batch' | '5s Chunked';
  teams: TeamClusterInfo[];
  teamsReady: boolean;
  status: PossessionStatus;
  carrier: PossessionCarrier | null;
  currTeam: number | null;
  currPlayerId: number | null;
  totalLosses: number;
  totalPasses: number;
  events: PossessionEventItem[];
  /** Goals from the marked goal landmarks. */
  goals: GoalEvent[];
  score: { team_1: number; team_2: number };
  /** Fouls confirmed by the foul model, and fouls committed per team. */
  fouls: FoulEvent[];
  foulCounts: { team_1: number; team_2: number };
  foulsEnabled: boolean;
}

const ZERO_SCORE = { team_1: 0, team_2: 0 };

const EMPTY_TEAMS: TeamClusterInfo[] = [1, 2].map((id) => ({
  team_id: id as 1 | 2,
  label: `Team ${id}`,
  color_hex: null,
  color_name: null,
  lab: null,
  player_count: 0,
  frames_held: 0,
  possession_percent: 0,
  losses: 0,
  passes: 0,
}));

function formatEventTime(seconds: number | null): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '--:--';
  const m = Math.floor(seconds / 60);
  const s = seconds - m * 60;
  return `${m.toString().padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
}

function teamName(teamId: number | null): string {
  if (teamId === 1 || teamId === 2) return `Team ${teamId}`;
  if (teamId === 0) return 'Other';
  return 'Unassigned';
}

function summaryToView(
  summary: PossessionSummary,
  source: PossessionView['source']
): PossessionView {
  return {
    source,
    teams: summary.teams?.length ? summary.teams : EMPTY_TEAMS,
    teamsReady: summary.teams_ready,
    status: summary.current_status,
    carrier: summary.current_carrier,
    currTeam: summary.current_carrier?.team_id ?? null,
    currPlayerId: summary.current_carrier?.track_id ?? null,
    totalLosses: summary.total_losses,
    totalPasses: summary.total_passes,
    events: summary.events || [],
    goals: summary.goals?.goals || [],
    score: summary.goals?.score || ZERO_SCORE,
    fouls: summary.fouls?.events || [],
    foulCounts: summary.fouls?.fouls || ZERO_SCORE,
    foulsEnabled: summary.fouls?.enabled ?? false,
  };
}

export const AnalysisView: React.FC = () => {
  const {
    activeVideo,
    setActivePage,
    confidenceThreshold,
    setConfidenceThreshold,
    classConfidences,
    setClassConfidences,
    updateClassConfidence,
    activeBackgroundJob,
    setActiveBackgroundJob,
    analysisMode,
    setAnalysisMode,
    startBackgroundSession,
    showToast,
    detectFouls,
    setDetectFouls,
  } = useFootball();

  const [selectedChunkIndex, setSelectedChunkIndex] = useState<number>(0);
  const [playFullVideo, setPlayFullVideo] = useState<boolean>(false);
  const [isReannotating, setIsReannotating] = useState<boolean>(false);
  const chunkVideoRef = useRef<HTMLVideoElement>(null);

  // Model connection status
  const [modelStatus, setModelStatus] = useState<'checking' | 'ready' | 'offline'>('checking');
  const [modelName, setModelName] = useState<string>('improve_model_best.pt');

  // Real-time detection state updated during video playback
  const [liveDetections, setLiveDetections] = useState<DetectionBox[]>([]);
  const [liveClassCounts, setLiveClassCounts] = useState<{
    player: number;
    football: number;
    'football goal': number;
    /** improve_model_best.pt also detects match officials (never counted as players). */
    referee: number;
    assistant_referee: number;
  }>({
    player: 0,
    football: 0,
    'football goal': 0,
    referee: 0,
    assistant_referee: 0,
  });
  const [inferenceLatency, setInferenceLatency] = useState<number>(36);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isBatchAnalyzing, setIsBatchAnalyzing] = useState<boolean>(false);
  const [batchProgressMsg, setBatchProgressMsg] = useState<string | null>(null);
  const [timelineData, setTimelineData] = useState<YOLOTimeline | undefined>(
    activeVideo.timeline as YOLOTimeline | undefined
  );

  // Team grouping & ball possession
  const [livePossession, setLivePossession] = useState<PossessionState | null>(null);
  const [liveEvents, setLiveEvents] = useState<PossessionEventItem[]>([]);
  const [liveGoals, setLiveGoals] = useState<GoalEvent[]>([]);
  const [liveFouls, setLiveFouls] = useState<FoulEvent[]>([]);

  // Goal landmarks (optional): when marked, goals are detected from these goal
  // mouths; otherwise the backend detects them from the model's goal boxes.
  const videoBackendName = activeVideo.savedFilename || activeVideo.filename;
  const [goalMarks, setGoalMarks] = useState<GoalLandmarkGoal[]>([]);
  const [goalModal, setGoalModal] = useState<null | 'edit' | 'before-analysis'>(null);
  const [batchPossession, setBatchPossession] = useState<PossessionSummary | null>(null);

  // Check YOLO backend connectivity
  useEffect(() => {
    let mounted = true;
    checkYOLOStatus().then((status) => {
      if (mounted) {
        if (status.ready) {
          setModelStatus('ready');
          if (status.model_file) {
            setModelName(status.model_file);
          }
        } else {
          setModelStatus('offline');
        }
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  // Update timeline if active video changes
  useEffect(() => {
    if (activeVideo.timeline) {
      setTimelineData(activeVideo.timeline as YOLOTimeline);
    }
    // Batch possession belongs to the previous video's analysis.
    setBatchPossession(null);
  }, [activeVideo]);

  // Load the goals marked for this video.
  useEffect(() => {
    let alive = true;
    getGoalLandmarks(videoBackendName).then((data) => {
      if (alive) setGoalMarks(data?.goals ?? []);
    });
    return () => {
      alive = false;
    };
  }, [videoBackendName]);

  // Callback when TacticalVideoPlayer detects a frame
  const handleDetectionsUpdate = useCallback(
    (
      detections: DetectionBox[],
      counts: Record<string, number>,
      latencyMs: number,
      possession?: PossessionState | null
    ) => {
      setLiveDetections(detections);
      setLiveClassCounts({
        player: counts['player'] ?? 0,
        football: counts['football'] ?? (counts['ball'] ?? 0),
        'football goal': counts['football goal'] ?? (counts['goal'] ?? 0),
        referee: counts['referee'] ?? 0,
        assistant_referee: counts['assistant_referee'] ?? 0,
      });
      if (latencyMs) setInferenceLatency(latencyMs);
      if (possession) {
        setLivePossession(possession);
        const event = possession.event;
        if (event) {
          setLiveEvents((prev) =>
            prev.some((e) => e.id === event.id)
              ? prev
              : [...prev, event].slice(-MAX_LIVE_EVENTS)
          );
        }
        const goal = possession.goal_event;
        if (goal) {
          setLiveGoals((prev) => (prev.some((g) => g.id === goal.id) ? prev : [...prev, goal]));
        }
        const foul = possession.foul_event;
        if (foul) {
          setLiveFouls((prev) => (prev.some((f) => f.id === foul.id) ? prev : [...prev, foul]));
        }
      }
    },
    []
  );

  const handlePossessionReset = useCallback(() => {
    setLivePossession(null);
    setLiveEvents([]);
    setLiveGoals([]);
    setLiveFouls([]);
  }, []);

  // One view model for Live, Batch (timeline) and 5s Chunked modes.
  const possessionView: PossessionView | null = useMemo(() => {
    if (analysisMode === 'chunked') {
      const summary = activeBackgroundJob?.possession_summary;
      return summary ? summaryToView(summary, '5s Chunked') : null;
    }
    const usingBatch = !!(batchPossession && timelineData);
    if (livePossession) {
      return {
        source: usingBatch ? 'Batch' : 'Live',
        teams: livePossession.teams?.length ? livePossession.teams : EMPTY_TEAMS,
        teamsReady: livePossession.teams_ready,
        status: livePossession.status,
        carrier: livePossession.carrier,
        currTeam: livePossession.curr_team,
        currPlayerId: livePossession.curr_player_id,
        totalLosses: livePossession.total_losses,
        totalPasses: livePossession.total_passes,
        events: usingBatch && batchPossession ? batchPossession.events : liveEvents,
        goals: usingBatch && batchPossession ? batchPossession.goals?.goals || [] : liveGoals,
        score:
          usingBatch && batchPossession
            ? batchPossession.goals?.score || ZERO_SCORE
            : livePossession.score || ZERO_SCORE,
        fouls: usingBatch && batchPossession ? batchPossession.fouls?.events || [] : liveFouls,
        foulCounts:
          usingBatch && batchPossession
            ? batchPossession.fouls?.fouls || ZERO_SCORE
            : livePossession.fouls || ZERO_SCORE,
        foulsEnabled:
          usingBatch && batchPossession
            ? batchPossession.fouls?.enabled ?? false
            : livePossession.fouls_enabled ?? false,
      };
    }
    return usingBatch && batchPossession ? summaryToView(batchPossession, 'Batch') : null;
  }, [
    analysisMode,
    activeBackgroundJob,
    batchPossession,
    timelineData,
    livePossession,
    liveEvents,
    liveGoals,
    liveFouls,
  ]);

  const lastPossessionEvent =
    possessionView && possessionView.events.length > 0
      ? possessionView.events[possessionView.events.length - 1]
      : null;

  // Polling for background annotation job updates
  useEffect(() => {
    if (
      !activeBackgroundJob ||
      activeBackgroundJob.status === 'completed' ||
      activeBackgroundJob.status === 'failed'
    ) {
      return;
    }

    const interval = setInterval(async () => {
      try {
        const updated = await getBackgroundJobStatus(activeBackgroundJob.job_id);
        if (updated) {
          setActiveBackgroundJob(updated);
        }
      } catch (err) {
        console.warn('Background job poll exception:', err);
        // If job was lost due to server restart, stop polling
        if (err instanceof Error && err.message.includes('404')) {
          setActiveBackgroundJob(null);
        }
      }
    }, 1500);

    return () => clearInterval(interval);
  }, [activeBackgroundJob, setActiveBackgroundJob]);

  const [showCalibration, setShowCalibration] = useState<boolean>(false);

  // Handle re-triggering background 5s chunked annotation.
  // The pitch landmarks (homography) must be placed before analysis starts.
  const handleTriggerBackgroundAnnotation = async (skipCalibrationCheck = false) => {
    if (!skipCalibrationCheck) {
      const saved = await getSavedHomography(activeVideo.savedFilename || activeVideo.filename);
      if (!saved) {
        showToast('Place the pitch landmarks first to calibrate the full-field view.');
        setShowCalibration(true);
        return;
      }
    }
    setIsReannotating(true);
    setSelectedChunkIndex(0);
    setPlayFullVideo(false);
    try {
      showToast('Starting 5-second background annotation pipeline...');
      const job = await startBackgroundSession(activeVideo, classConfidences, {
        inferFps: 5,
        requireCalibration: true,
      });
      if (job) {
        showToast('Background annotation started! First 5s subvideo will stream shortly.');
      }
    } catch (err) {
      console.error(err);
      showToast('Could not start background annotation.');
    } finally {
      setIsReannotating(false);
    }
  };

  // Auto-advance to next 5s chunk when current chunk finishes playing
  const handleChunkEnded = () => {
    if (!activeBackgroundJob?.chunks || activeBackgroundJob.chunks.length === 0) return;
    const nextIdx = selectedChunkIndex + 1;
    if (nextIdx < activeBackgroundJob.chunks.length) {
      setSelectedChunkIndex(nextIdx);
    } else if (activeBackgroundJob.status === 'completed' && activeBackgroundJob.full_video_url) {
      setPlayFullVideo(true);
    }
  };

  // Ensure video begins playing automatically as soon as a chunk finishes annotating
  useEffect(() => {
    if (chunkVideoRef.current) {
      const playPromise = chunkVideoRef.current.play();
      if (playPromise !== undefined) {
        playPromise.catch((err) => {
          console.warn('Autoplay caught browser interaction notice:', err);
        });
      }
    }
  }, [selectedChunkIndex, activeBackgroundJob?.chunks?.length, playFullVideo]);

  // Run full batch video analysis for smooth scrubbing
  const handleRunBatchAnalysis = async () => {
    if (isBatchAnalyzing) return;
    setIsBatchAnalyzing(true);
    setBatchProgressMsg('Sampling video frames & extracting YOLO detections...');

    try {
      const filename = activeVideo.filename;
      const res = await analyzeVideoWithYOLO(
        filename,
        BATCH_SAMPLE_FPS,
        confidenceThreshold,
        classConfidences,
        detectFouls
      );
      if (res && res.success) {
        setTimelineData(res.timeline);
        setBatchPossession(res.possession_summary ?? null);
        setBatchProgressMsg(null);
        showToast(`Analyzed ${res.frames_analyzed} frames with model ${modelName}!`);
      }
    } catch (err: unknown) {
      setBatchProgressMsg(null);
      const errMsg = err instanceof Error ? err.message : 'Check video format';
      showToast(`Batch analysis notice: ${errMsg}`);
    } finally {
      setIsBatchAnalyzing(false);
    }
  };

  // Export detections JSON
  const handleExportJSON = () => {
    const payload = {
      model: modelName,
      session: activeVideo.matchName,
      video: activeVideo.filename,
      timestamp: new Date().toISOString(),
      confidence_threshold: confidenceThreshold,
      active_counts: liveClassCounts,
      current_detections: liveDetections,
      possession: possessionView,
      timeline: timelineData || null,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `yolo_analysis_${activeVideo.filename.replace(/\.[^/.]+$/, '')}.json`;
    a.click();
    showToast('Exported YOLO detections to JSON.');
  };

  // Stats for the Match Stats panel: the same numbers the backend draws on the video.
  const hudStats = useMemo(() => {
    const job = analysisMode === 'chunked' ? activeBackgroundJob : null;
    const chunks = job?.chunks ?? [];
    const chunk = chunks.length
      ? chunks[playFullVideo ? chunks.length - 1 : Math.min(selectedChunkIndex, chunks.length - 1)]
      : null;

    let segmentLabel: string;
    if (analysisMode === 'live') {
      segmentLabel = isPlaying ? 'Live frame analysis' : 'Press play to start live analysis';
    } else if (!job) {
      segmentLabel = 'No analysis yet';
    } else if (!chunk) {
      segmentLabel = 'Annotating the first 5s chunk…';
    } else if (playFullVideo) {
      segmentLabel = `Full video · ${chunks.length}/${job.total_chunks} chunks`;
    } else {
      segmentLabel = `5s chunk ${chunk.chunk_index + 1}/${job.total_chunks} · ${chunk.start_time.toFixed(1)}s – ${chunk.end_time.toFixed(1)}s`;
    }

    const c = chunk?.counts ?? {};
    const counts =
      analysisMode === 'chunked'
        ? {
            player: c['player'] ?? 0,
            football: c['football'] ?? c['ball'] ?? 0,
            goal: c['football goal'] ?? c['goal'] ?? 0,
            referee: c['referee'] ?? 0,
            assistant_referee: c['assistant_referee'] ?? 0,
          }
        : {
            player: liveClassCounts.player,
            football: liveClassCounts.football,
            goal: liveClassCounts['football goal'],
            referee: liveClassCounts.referee,
            assistant_referee: liveClassCounts.assistant_referee,
          };

    const ms = job?.match_stats ?? null;
    const teams = possessionView?.teams ?? null;
    const fromTeams = (f: (t: TeamClusterInfo) => number) => ({
      team_1: teams?.find((t) => t.team_id === 1) ? f(teams.find((t) => t.team_id === 1)!) : 0,
      team_2: teams?.find((t) => t.team_id === 2) ? f(teams.find((t) => t.team_id === 2)!) : 0,
    });

    const carrier = possessionView?.carrier;
    const ballStatus =
      carrier && carrier.track_id != null
        ? `${carrier.team_label} #${carrier.track_id} has the ball`
        : possessionView?.status === 'in_transit'
        ? 'Ball in transit'
        : counts.football > 0
        ? 'Ball detected — no carrier yet'
        : 'Searching for the ball';

    return {
      segmentLabel,
      sourceLabel: possessionView?.source ?? (analysisMode === 'chunked' ? '5s Chunked' : 'Live'),
      counts,
      teams,
      score: ms?.score ?? possessionView?.score ?? ZERO_SCORE,
      possession: ms
        ? { team_1: ms.teams.team_1.possession_percent, team_2: ms.teams.team_2.possession_percent }
        : fromTeams((t) => t.possession_percent),
      passes: ms
        ? { team_1: ms.teams.team_1.passes_completed, team_2: ms.teams.team_2.passes_completed }
        : fromTeams((t) => t.passes),
      losses: ms
        ? { team_1: ms.teams.team_1.turnovers, team_2: ms.teams.team_2.turnovers }
        : fromTeams((t) => t.losses),
      fouls: ms?.fouls
        ? { team_1: ms.fouls.team_1, team_2: ms.fouls.team_2 }
        : possessionView?.foulsEnabled
        ? possessionView.foulCounts
        : null,
      ballStatus,
    };
  }, [
    analysisMode,
    activeBackgroundJob,
    playFullVideo,
    selectedChunkIndex,
    isPlaying,
    liveClassCounts,
    possessionView,
  ]);

  // Compute average confidence
  const avgConfidence = liveDetections.length > 0
    ? (
        (liveDetections.reduce((sum, d) => sum + (d.confidence || 0), 0) /
          liveDetections.length) *
        100
      ).toFixed(1)
    : '0.0';

  return (
    <div className="space-y-8 animate-in fade-in duration-200">
      {/* 1. UNIFIED PAGE HEADER */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-[#E8E3D8]">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="text-2xl sm:text-3xl font-black text-[#242424] tracking-tight">
              Video Analysis
            </h1>
            <StatusBadge status={activeVideo.status} size="sm" />
          </div>

          <div className="flex flex-wrap items-center gap-3 mt-2 text-xs text-[#858585]">
            <span className="text-[#242424] font-semibold">
              {activeVideo.matchName}
            </span>
            <span>•</span>
            <span className="font-mono">{activeVideo.filename}</span>
            <span>•</span>
            <span>{activeVideo.date}</span>
            <span>•</span>
            <span>{activeVideo.duration}</span>
          </div>
        </div>

        {/* Action Pills & Model Status */}
        <div className="flex flex-wrap items-center gap-2 self-start md:self-auto">
          <div className="px-3 py-1.5 rounded-xl bg-[#FAF8F4] border border-[#E8E3D8] text-xs text-[#404040] flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${
                modelStatus === 'ready'
                  ? 'bg-[#16A34A]'
                  : modelStatus === 'offline'
                  ? 'bg-[#DC2626]'
                  : 'bg-[#D97706] animate-pulse'
              }`}
            />
            <span className="font-medium">
              {modelStatus === 'ready'
                ? `Model: ${modelName} (Ready)`
                : modelStatus === 'offline'
                ? 'Backend Offline'
                : 'Connecting to Model...'}
            </span>
          </div>

          <button
            onClick={() => setActivePage('upload')}
            className="px-3 py-1.5 rounded-xl bg-[#FAF8F4] hover:bg-[#EEEBE3] border border-[#E8E3D8] text-xs font-semibold text-[#404040] flex items-center gap-1.5 transition-colors cursor-pointer"
            title="Upload another video"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload Video</span>
          </button>
        </div>
      </div>

      {/* Play Video banner prompt */}
      {analysisMode === 'live' && !isPlaying && (
        <div className="p-3.5 rounded-2xl bg-[#FAF8F4] border border-[#E8E3D8] flex items-center justify-between text-xs text-[#404040]">
          <div className="flex items-center gap-2.5">
            <Play className="w-4 h-4 fill-[#262626] text-[#262626] shrink-0" />
            <span className="font-medium">
              Click <strong>Play Video</strong> on the player below to start real-time YOLO frame analysis with synchronized class detection.
            </span>
          </div>
          <span className="text-[11px] font-mono font-bold text-[#858585] hidden sm:inline">
            YOLOv11 • {modelName}
          </span>
        </div>
      )}

      {/* 2. UNIFIED MAIN WORKSPACE */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-start">
        {/* LEFT COLUMN: Large Tactical Video Player with Live Overlays OR 5s Progressive Chunk Stream */}
        <div className="xl:col-span-8 space-y-5">
          {/* ANALYSIS MODE SELECTOR */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-2.5 rounded-2xl bg-[#FAF8F4] border border-[#E8E3D8]">
            <div className="flex items-center gap-1.5 bg-[#EEEBE3] p-1 rounded-xl">
              <button
                onClick={() => setAnalysisMode('live')}
                className={`px-3.5 py-1.5 rounded-lg text-xs font-bold transition-all flex items-center gap-1.5 cursor-pointer ${
                  analysisMode === 'live'
                    ? 'bg-[#262626] text-white shadow-2xs'
                    : 'text-[#666666] hover:text-[#242424]'
                }`}
              >
                <Play className="w-3.5 h-3.5" />
                <span>Live Canvas Player</span>
              </button>
              <button
                onClick={() => {
                  setAnalysisMode('chunked');
                  if (!activeBackgroundJob) {
                    handleTriggerBackgroundAnnotation();
                  }
                }}
                className={`px-3.5 py-1.5 rounded-lg text-xs font-bold transition-all flex items-center gap-1.5 cursor-pointer ${
                  analysisMode === 'chunked'
                    ? 'bg-[#262626] text-white shadow-2xs'
                    : 'text-[#666666] hover:text-[#242424]'
                }`}
              >
                <Film className="w-3.5 h-3.5 fill-white" />
                <span>5s Chunked Stream & Render</span>
              </button>
            </div>

            {analysisMode === 'chunked' && (
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-mono text-[#858585]">
                  {activeBackgroundJob?.status === 'completed'
                    ? `✓ Complete (${activeBackgroundJob.total_chunks} chunks)`
                    : activeBackgroundJob
                    ? `Chunk ${activeBackgroundJob.completed_chunks}/${activeBackgroundJob.total_chunks} (${activeBackgroundJob.progress_percent}%)`
                    : 'Ready to start'}
                </span>
                <button
                  onClick={() => handleTriggerBackgroundAnnotation()}
                  disabled={isReannotating}
                  className="px-3 py-1.5 rounded-xl bg-[#262626] hover:bg-[#171717] text-white font-semibold flex items-center gap-1 text-xs cursor-pointer disabled:opacity-50"
                  title="Re-run background annotation with current class confidence thresholds"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isReannotating ? 'animate-spin' : ''}`} />
                  <span>Re-render</span>
                </button>
              </div>
            )}
          </div>

          {analysisMode === 'live' ? (
            /* MODE 1: LIVE CANVAS PLAYER */
            <>
              <TacticalVideoPlayer
                imageSrc={activeVideo.thumbnail || '/match_tactical_frame.jpg'}
                videoUrl={activeVideo.videoUrl || '/football_match_demo.mp4'}
                matchName={activeVideo.matchName}
                duration={activeVideo.duration}
                confidenceThreshold={confidenceThreshold}
                classConfidences={classConfidences}
                timeline={timelineData}
                modelName={modelName}
                showTimeline={true}
                onDetectionsUpdate={handleDetectionsUpdate}
                onPossessionReset={handlePossessionReset}
                onPlayStateChange={setIsPlaying}
                videoFilename={videoBackendName}
                goalMarks={goalMarks}
                detectFouls={detectFouls}
              />

              {/* Real-time Detections Stream Table */}
              <div className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-5 shadow-2xs space-y-3">
                <div className="flex items-center justify-between pb-3 border-b border-[#E8E3D8]">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-[#262626]" />
                    <h4 className="text-xs font-bold uppercase tracking-wider text-[#242424]">
                      Active Model Detections ({liveDetections.length})
                    </h4>
                  </div>
                  <span className="text-[11px] text-[#858585] font-mono">
                    Latency: {inferenceLatency}ms
                  </span>
                </div>

                {liveDetections.length === 0 ? (
                  <div className="py-6 text-center text-xs text-[#858585]">
                    <span>No detections at current threshold. Click Play to analyze video frames.</span>
                  </div>
                ) : (
                  <div className="max-h-52 overflow-y-auto divide-y divide-[#E8E3D8] text-xs">
                    {liveDetections.slice(0, 10).map((det, i) => (
                      <div
                        key={det.id || i}
                        className="py-2 px-1 flex items-center justify-between hover:bg-[#FBFAF7] rounded transition-colors"
                      >
                        <div className="flex items-center gap-2.5">
                          <span
                            className={`w-2 h-2 rounded-full ${
                              det.class === 'player'
                                ? 'bg-[#2563EB]'
                                : det.class === 'football' || det.class === 'ball'
                                ? 'bg-[#D97706]'
                                : det.class === 'football goal' || det.class === 'goal'
                                ? 'bg-[#DC2626]'
                                : 'bg-[#059669]'
                            }`}
                          />
                          <span className="font-semibold text-[#242424] capitalize">
                            {det.class}
                          </span>
                          <span className="text-[11px] font-mono text-[#858585]">
                            ({det.x.toFixed(1)}%, {det.y.toFixed(1)}%)
                          </span>
                        </div>

                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs font-bold text-[#16A34A]">
                            {((det.confidence || 0) * 100).toFixed(0)}% conf
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            /* MODE 2: 5S CHUNKED PROGRESSIVE STREAM & COMPLETE RENDERED VIDEO */
            <div className="space-y-4">
              {/* Progress and status banner */}
              {activeBackgroundJob?.status === 'processing' && (
                <div className="p-4 rounded-2xl bg-[#ECFDF5] border border-[#A7F3D0] space-y-2">
                  <div className="flex items-center justify-between text-xs text-[#065F46] font-semibold">
                    <span className="flex items-center gap-1.5">
                      <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#10B981]" />
                      <span>Partitioning & annotating in 5-second subvideos...</span>
                    </span>
                    <span className="font-mono font-bold">
                      Chunk {activeBackgroundJob.completed_chunks} of {activeBackgroundJob.total_chunks} ready ({activeBackgroundJob.progress_percent}%)
                    </span>
                  </div>
                  <div className="w-full h-2 rounded-full bg-[#D1FAE5] overflow-hidden">
                    <div
                      className="h-full bg-[#10B981] transition-all duration-500 rounded-full"
                      style={{ width: `${activeBackgroundJob.progress_percent}%` }}
                    />
                  </div>
                  <p className="text-[11px] text-[#047857]">
                    Streaming Segment {selectedChunkIndex + 1} now so you don&apos;t get bored while subsequent chunks render in background!
                  </p>
                </div>
              )}

              {activeBackgroundJob?.status === 'completed' && (
                <div className="p-4 rounded-2xl bg-[#F0FDF4] border border-[#BBF7D0] flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs text-[#166534]">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-[#16A34A] shrink-0" />
                    <div>
                      <span className="font-bold block">All 5-Second Subvideos Annotated Successfully!</span>
                      <span className="text-[11px] text-[#15803D]">
                        Total {activeBackgroundJob.chunks.length} chunks ({activeBackgroundJob.duration_sec}s). Full continuous video is ready.
                      </span>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      onClick={() => setPlayFullVideo(!playFullVideo)}
                      className={`px-3 py-1.5 rounded-xl font-bold transition-all text-xs flex items-center gap-1.5 cursor-pointer ${
                        playFullVideo
                          ? 'bg-[#16A34A] text-white shadow-2xs'
                          : 'bg-white border border-[#BBF7D0] text-[#166534] hover:bg-[#DCFCE7]'
                      }`}
                    >
                      <Video className="w-3.5 h-3.5" />
                      <span>{playFullVideo ? 'Playing Full Video' : 'Play Full Video'}</span>
                    </button>
                    {activeBackgroundJob.full_video_url && (
                      <a
                        href={activeBackgroundJob.full_video_url}
                        download={`annotated_${activeVideo.filename}`}
                        className="px-3 py-1.5 rounded-xl font-bold bg-[#262626] hover:bg-[#171717] text-white transition-all text-xs flex items-center gap-1.5 shadow-2xs"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Download MP4</span>
                      </a>
                    )}
                  </div>
                </div>
              )}

              {!activeBackgroundJob && (
                <div className="p-8 rounded-3xl bg-[#FAF8F4] border border-[#E8E3D8] text-center space-y-3">
                  <Film className="w-10 h-10 text-[#16A34A] mx-auto" />
                  <h4 className="text-base font-bold text-[#242424]">Start 5-Second Background Annotation</h4>
                  <p className="text-xs text-[#858585] max-w-md mx-auto">
                    Partition this video into 5s subvideos with per-class confidence filtering (Football Goal 35%, Football 30%, Player 25%).
                  </p>
                  <button
                    onClick={() => handleTriggerBackgroundAnnotation()}
                    disabled={isReannotating}
                    className="px-5 py-2.5 rounded-xl bg-[#262626] hover:bg-[#171717] text-white text-xs font-bold inline-flex items-center gap-2 cursor-pointer shadow-xs"
                  >
                    <Film className="w-4 h-4 fill-white" />
                    <span>Start 5s Background Annotation</span>
                  </button>
                </div>
              )}

              {/* While Chunk 1 is currently annotating in background */}
              {activeBackgroundJob && (!activeBackgroundJob.chunks || activeBackgroundJob.chunks.length === 0) && (
                <div className="relative rounded-2xl overflow-hidden bg-black aspect-video border border-[#262626] shadow-md flex items-center justify-center">
                  {activeVideo.videoUrl ? (
                    <video
                      src={activeVideo.videoUrl}
                      autoPlay
                      muted
                      loop
                      playsInline
                      className="w-full h-full object-contain opacity-50"
                    />
                  ) : (
                    <div className="w-full h-full flex items-center justify-center bg-[#171717]">
                      <Film className="w-12 h-12 text-[#16A34A] animate-pulse" />
                    </div>
                  )}
                  <div className="absolute inset-0 bg-black/60 backdrop-blur-xs flex flex-col items-center justify-center text-center p-6 space-y-3">
                    <RefreshCw className="w-10 h-10 text-[#10B981] animate-spin" />
                    <div>
                      <h4 className="text-base font-bold text-white">
                        Annotating 5-Second Segment 1 in Background...
                      </h4>
                      <p className="text-xs text-[#D4D4D4] max-w-md mt-1">
                        Processing &quot;{activeVideo.matchName}&quot;. Playback will begin automatically the moment Segment 1 is ready!
                      </p>
                    </div>
                    <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#10B981]/20 border border-[#10B981]/30 text-[#10B981] text-xs font-mono font-bold">
                      <Clock className="w-3.5 h-3.5" />
                      <span>Ready shortly • Subsequent chunks will queue automatically</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Subvideo Player */}
              {activeBackgroundJob && activeBackgroundJob.chunks && activeBackgroundJob.chunks.length > 0 && (
                <>
                  <div className="relative rounded-2xl overflow-hidden bg-black aspect-video border border-[#262626] shadow-md flex items-center justify-center">
                    <video
                      ref={chunkVideoRef}
                      key={playFullVideo ? 'full-video' : `chunk-${selectedChunkIndex}`}
                      src={
                        playFullVideo
                          ? activeBackgroundJob.full_video_url || activeBackgroundJob.chunks[0].video_url
                          : activeBackgroundJob.chunks[selectedChunkIndex]?.video_url
                      }
                      controls
                      autoPlay
                      playsInline
                      onEnded={handleChunkEnded}
                      className="w-full h-full object-contain"
                    />
                  </div>

                  {/* 5-Second Subvideo Segment Track / Playlist */}
                  <div className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-4 shadow-2xs space-y-3">
                    <div className="flex items-center justify-between pb-2 border-b border-[#E8E3D8]">
                      <div className="flex items-center gap-2">
                        <Film className="w-4 h-4 text-[#262626]" />
                        <h4 className="text-xs font-bold uppercase tracking-wider text-[#242424]">
                          5-Second Subvideo Segments ({activeBackgroundJob.chunks.length}/{activeBackgroundJob.total_chunks})
                        </h4>
                      </div>
                      <span className="text-[11px] text-[#858585] font-mono">
                        Auto-advances to next segment
                      </span>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
                      {activeBackgroundJob.chunks.map((chunk, idx) => {
                        const isCurrent = !playFullVideo && selectedChunkIndex === idx;
                        return (
                          <button
                            key={chunk.chunk_index}
                            onClick={() => {
                              setPlayFullVideo(false);
                              setSelectedChunkIndex(idx);
                            }}
                            className={`p-2.5 rounded-xl text-left transition-all border cursor-pointer ${
                              isCurrent
                                ? 'bg-[#262626] text-white border-[#171717] shadow-xs'
                                : 'bg-white hover:bg-[#F5F2EB] text-[#242424] border-[#E8E3D8]'
                            }`}
                          >
                            <div className="flex items-center justify-between mb-1">
                              <span className="text-xs font-bold">
                                Chunk {idx + 1}
                              </span>
                              <span
                                className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                                  isCurrent
                                    ? 'bg-white/20 text-white'
                                    : 'bg-[#EEEBE3] text-[#555555]'
                                }`}
                              >
                                {chunk.start_time.toFixed(1)}s - {chunk.end_time.toFixed(1)}s
                              </span>
                            </div>
                            <div
                              className={`text-[10px] truncate ${
                                isCurrent ? 'text-white/80' : 'text-[#858585]'
                              }`}
                            >
                              Players: {chunk.counts?.player || 0} • Goal: {chunk.counts?.['football goal'] || 0}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}
            </div>
          )}
        </div>

        {/* RIGHT COLUMN: match stats first, detection settings below */}
        <div className="xl:col-span-4 space-y-5 xl:sticky xl:top-16">
          <LiveStatsPanel {...hudStats} />

          <DetectionSettingsPanel
            modelName={modelName}
            modelStatus={modelStatus}
            inferenceLatency={inferenceLatency}
            avgConfidence={avgConfidence}
            confidenceThreshold={confidenceThreshold}
            onConfidenceThresholdChange={setConfidenceThreshold}
            classConfidences={classConfidences}
            onClassConfidenceChange={updateClassConfidence}
            onResetDefaults={() => {
              setClassConfidences({
                football: 0.3,
                'football goal': 0.35,
                player: 0.25,
                referee: 0.25,
                assistant_referee: 0.25,
              });
              showToast(
                'Reset to recommended thresholds (Goal 35%, Football 30%, Player 25%, Referees 25%)'
              );
            }}
            onApplyRender={() => {
              setAnalysisMode('chunked');
              handleTriggerBackgroundAnnotation();
            }}
            isReannotating={isReannotating}
            onAnalyzeFull={handleRunBatchAnalysis}
            isBatchAnalyzing={isBatchAnalyzing}
            batchProgressMsg={batchProgressMsg}
            onExport={handleExportJSON}
          />
        </div>
      </div>

      {/* MATCH ANALYTICS (pitch-calibrated: possession, passes, goals, logs) */}
      {analysisMode === 'chunked' && activeBackgroundJob && (
        <div className="space-y-4 pt-4 border-t border-[#E8E3D8]">
          <div className="flex items-center gap-4">
            <span className="text-[11px] font-bold uppercase tracking-[0.18em] text-[#858585] whitespace-nowrap">
              Match Analytics (pitch view)
            </span>
            <div className="flex-1 h-px bg-[#E8E3D8]" />
            <button
              onClick={() => setShowCalibration(true)}
              className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#EEEBE3] text-[#404040] hover:bg-[#E8E3D8] cursor-pointer"
            >
              Edit pitch landmarks
            </button>
          </div>
          {activeBackgroundJob.match_stats ? (
            <MatchStatsPanel
              stats={activeBackgroundJob.match_stats}
              logs={activeBackgroundJob.logs}
              teams={activeBackgroundJob.possession_summary?.teams}
              onSeek={(t) => {
                const idx = activeBackgroundJob.chunks.findIndex(
                  (c) => t >= c.start_time && t < c.end_time
                );
                if (idx >= 0) {
                  setPlayFullVideo(false);
                  setSelectedChunkIndex(idx);
                }
              }}
            />
          ) : (
            <div className="p-4 rounded-2xl bg-[#FAF8F4] border border-[#E8E3D8] text-xs text-[#858585]">
              {activeBackgroundJob.calibrated === false
                ? 'This job ran without a pitch calibration, so pitch-based possession, passes and goals are unavailable. Place the landmarks and re-run.'
                : 'Waiting for the first 5-second chunk to finish…'}
            </div>
          )}
        </div>
      )}

      {showCalibration && (
        <PitchCalibrationModal
          video={activeVideo}
          onClose={() => setShowCalibration(false)}
          continueLabel="Save & start analysis"
          onCalibrated={() => {
            setShowCalibration(false);
            if (goalMarks.length === 0) {
              // Offer goal marking before the analysis starts (optional).
              setGoalModal('before-analysis');
            } else {
              handleTriggerBackgroundAnnotation(true);
            }
          }}
        />
      )}

      {goalModal && (
        <GoalLandmarkModal
          video={activeVideo}
          onClose={() => setGoalModal(null)}
          continueLabel={goalModal === 'before-analysis' ? 'Save goals & start analysis' : 'Save goals'}
          onSkip={
            goalModal === 'before-analysis'
              ? () => {
                  setGoalModal(null);
                  handleTriggerBackgroundAnnotation(true);
                }
              : undefined
          }
          onSaved={(data) => {
            const startAfter = goalModal === 'before-analysis';
            setGoalMarks(data.goals);
            setGoalModal(null);
            showToast(
              `${data.goals.length} goal${data.goals.length === 1 ? '' : 's'} marked — goal detection will use your marks.`
            );
            if (startAfter) handleTriggerBackgroundAnnotation(true);
          }}
        />
      )}

      {/* 3. TEAM GROUPING & BALL POSSESSION */}
      <div className="space-y-4 pt-4 border-t border-[#E8E3D8]">
        <div className="flex items-center gap-4">
          <span className="text-[11px] font-bold uppercase tracking-[0.18em] text-[#858585] whitespace-nowrap">
            Team Grouping &amp; Ball Possession
          </span>
          <div className="flex-1 h-px bg-[#E8E3D8]" />
          <button
            onClick={() => setGoalModal('edit')}
            className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#FEF3C7] text-[#92400E] hover:bg-[#FDE68A] cursor-pointer flex items-center gap-1"
            title="Optional: click the goal corners on a frame. Without marks, goals are detected automatically."
          >
            <Goal className="w-3 h-3" />
            {goalMarks.length ? `Goals marked (${goalMarks.length}) · edit` : 'Mark goals'}
          </button>
          {possessionView && (
            <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-[#262626] text-white">
              {possessionView.source}
            </span>
          )}
        </div>

        {!possessionView || !possessionView.teamsReady ? (
          <div className="p-6 rounded-2xl bg-[#FAF8F4] border border-[#E8E3D8] text-center text-xs text-[#858585] space-y-1.5">
            <Users className="w-6 h-6 mx-auto text-[#858585]" />
            <p className="font-semibold text-[#404040]">
              {possessionView ? 'Clustering jersey colours…' : 'No team data yet'}
            </p>
            <p>
              {analysisMode === 'chunked'
                ? 'Team grouping appears as soon as the first 5s chunk has been annotated.'
                : 'Play the video or run “Analyze Full Video” — players are grouped into two teams by jersey colour and the ball carrier is tracked frame by frame.'}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Team cards + split bar + live status */}
            <div className="lg:col-span-7 space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {possessionView.teams.map((team) => {
                  const holding = possessionView.currTeam === team.team_id;
                  return (
                    <div
                      key={team.team_id}
                      className={`bg-[#FAF8F4] border rounded-2xl p-4 shadow-2xs space-y-3 transition-colors ${
                        holding ? 'border-[#F5B700] ring-1 ring-[#F5B700]/40' : 'border-[#E8E3D8]'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2.5">
                          <span
                            className="w-8 h-8 rounded-lg border-2 border-white shadow-xs shrink-0"
                            style={{ backgroundColor: team.color_hex || '#D4D4D4' }}
                            title={team.color_hex || undefined}
                          />
                          <div>
                            <span className="text-sm font-black text-[#242424] block">{team.label}</span>
                            <span className="text-[11px] text-[#858585]">
                              {team.color_name || 'Unknown'} kit
                              {team.color_hex && (
                                <span className="font-mono ml-1">{team.color_hex}</span>
                              )}
                            </span>
                          </div>
                        </div>
                        {holding && (
                          <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#F5B700]/15 text-[#A16207] border border-[#F5B700]/40 flex items-center gap-1">
                            <CircleDot className="w-3 h-3" />
                            On ball
                          </span>
                        )}
                      </div>

                      <div className="grid grid-cols-3 gap-2 text-center">
                        <div className="rounded-xl bg-white border border-[#E8E3D8] py-2">
                          <span className="block text-lg font-black text-[#242424]">
                            {team.possession_percent.toFixed(1)}%
                          </span>
                          <span className="text-[10px] text-[#858585]">Possession</span>
                        </div>
                        <div className="rounded-xl bg-white border border-[#E8E3D8] py-2">
                          <span className="block text-lg font-black text-[#242424]">{team.player_count}</span>
                          <span className="text-[10px] text-[#858585]">Players in frame</span>
                        </div>
                        <div className="rounded-xl bg-white border border-[#E8E3D8] py-2">
                          <span className="block text-lg font-black text-[#DC2626]">{team.losses}</span>
                          <span className="text-[10px] text-[#858585]">Losses</span>
                        </div>
                      </div>
                      <div className="text-[11px] text-[#858585] flex justify-between">
                        <span>Same-team passes</span>
                        <span className="font-mono font-bold text-[#16A34A]">{team.passes}</span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Goals (from the marked goal landmarks) */}
              <div className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-4 shadow-2xs space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[#242424] flex items-center gap-2">
                    <Trophy className="w-4 h-4 text-[#D97706]" />
                    Goals
                  </h4>
                  <div className="flex items-center gap-2 font-mono font-black text-lg text-[#242424]">
                    {possessionView.teams.map((t, i) => (
                      <React.Fragment key={t.team_id}>
                        {i > 0 && <span className="text-[#858585]">–</span>}
                        <span className="flex items-center gap-1.5">
                          <span
                            className="w-2.5 h-2.5 rounded-sm"
                            style={{ backgroundColor: t.color_hex || '#A3A3A3' }}
                          />
                          {t.team_id === 1 ? possessionView.score.team_1 : possessionView.score.team_2}
                        </span>
                      </React.Fragment>
                    ))}
                  </div>
                </div>
                {/* Which goal detection mode is active (landmarks are optional) */}
                <div className="text-[11px] text-[#858585] flex flex-wrap items-center gap-2">
                  {goalMarks.length > 0 ? (
                    <span>
                      Using your {goalMarks.length} marked goal{goalMarks.length === 1 ? '' : 's'}.
                    </span>
                  ) : (
                    <>
                      <span>
                        Goals are detected automatically from the model&apos;s goal detections. For a fixed
                        camera, marking the goals is more accurate.
                      </span>
                      <button
                        onClick={() => setGoalModal('edit')}
                        className="px-2 py-0.5 rounded-full bg-[#FEF3C7] text-[#92400E] font-bold hover:bg-[#FDE68A] cursor-pointer"
                      >
                        Mark goals (optional)
                      </button>
                    </>
                  )}
                </div>
                {possessionView.goals.length === 0 ? (
                  <p className="text-[11px] text-[#858585]">
                    No goals yet. A goal counts when the ball enters the goal through its mouth, its ground
                    point is behind the goal line, and it stays in the net.
                  </p>
                ) : (
                  <div className="divide-y divide-[#E8E3D8] text-xs">
                    {possessionView.goals.map((g) => {
                      const team = possessionView.teams.find((t) => t.team_id === g.team);
                      return (
                        <div key={g.id} className="py-2 flex items-center justify-between gap-2">
                          <span className="font-mono text-[11px] text-[#858585] w-14 shrink-0">
                            {formatEventTime(g.timestamp)}
                          </span>
                          <div className="flex items-center gap-1.5 flex-1 min-w-0 font-semibold text-[#242424]">
                            <span
                              className="w-2.5 h-2.5 rounded-sm shrink-0"
                              style={{ backgroundColor: team?.color_hex || '#A3A3A3' }}
                            />
                            <span className="truncate">
                              {g.team != null
                                ? `${teamName(g.team)}${g.scorer != null ? ` #${g.scorer}` : ''}`
                                : 'Scorer not identified'}
                            </span>
                            <span className="text-[10px] text-[#858585] font-normal truncate">
                              · {g.goal_label}
                            </span>
                          </div>
                          <span
                            className="text-[10px] font-mono text-[#858585] whitespace-nowrap"
                            title={
                              g.confirmation === 'dwell'
                                ? 'Confirmed: ball stayed in the net'
                                : 'Confirmed: ball disappeared into the net'
                            }
                          >
                            {Math.round(g.confidence * 100)}% conf
                          </span>
                          <span className="text-[10px] font-bold px-2 py-0.5 rounded-full whitespace-nowrap bg-[#FEF3C7] text-[#92400E]">
                            {g.score.team_1}–{g.score.team_2}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Fouls (from the separate foul model, fouldetection.pt) */}
              <div className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-4 shadow-2xs space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[#242424] flex items-center gap-2">
                    <Flag className="w-4 h-4 text-[#DC143C]" />
                    Fouls
                  </h4>
                  <div className="flex items-center gap-3">
                    {possessionView.foulsEnabled && (
                      <div
                        className="flex items-center gap-2 font-mono font-black text-lg text-[#242424]"
                        title="Fouls committed per team"
                      >
                        {possessionView.teams.map((t, i) => (
                          <React.Fragment key={t.team_id}>
                            {i > 0 && <span className="text-[#858585]">–</span>}
                            <span className="flex items-center gap-1.5">
                              <span
                                className="w-2.5 h-2.5 rounded-sm"
                                style={{ backgroundColor: t.color_hex || '#A3A3A3' }}
                              />
                              {t.team_id === 1
                                ? possessionView.foulCounts.team_1
                                : possessionView.foulCounts.team_2}
                            </span>
                          </React.Fragment>
                        ))}
                      </div>
                    )}
                    <label className="flex items-center gap-1.5 text-[11px] font-semibold text-[#555555] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={detectFouls}
                        onChange={(e) => setDetectFouls(e.target.checked)}
                        className="w-3.5 h-3.5 accent-[#DC143C] cursor-pointer"
                      />
                      Detect fouls
                    </label>
                  </div>
                </div>
                {!possessionView.foulsEnabled ? (
                  <p className="text-[11px] text-[#858585]">
                    {detectFouls
                      ? 'Foul detection did not run for this analysis (the foul model is not loaded, or it was switched off when the analysis started).'
                      : 'Foul detection is off. Switch it on to run the foul model on the next analysis.'}
                  </p>
                ) : possessionView.fouls.length === 0 ? (
                  <p className="text-[11px] text-[#858585]">
                    No fouls yet. A foul counts when the foul model sees it on at least two nearby
                    samples; one long foul is counted once.
                  </p>
                ) : (
                  <div className="divide-y divide-[#E8E3D8] text-xs">
                    {possessionView.fouls.map((f) => {
                      const team = possessionView.teams.find((t) => t.team_id === f.team);
                      return (
                        <div key={f.id} className="py-2 flex items-center justify-between gap-2">
                          <span className="font-mono text-[11px] text-[#858585] w-14 shrink-0">
                            {formatEventTime(f.timestamp)}
                          </span>
                          <div className="flex items-center gap-1.5 flex-1 min-w-0 font-semibold text-[#242424]">
                            <span
                              className="w-2.5 h-2.5 rounded-sm shrink-0"
                              style={{ backgroundColor: team?.color_hex || '#A3A3A3' }}
                            />
                            <span className="truncate">{f.description}</span>
                          </div>
                          <span className="text-[10px] font-mono text-[#858585] whitespace-nowrap">
                            {Math.round(f.confidence * 100)}% conf
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Possession split bar */}
              <div className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-4 shadow-2xs space-y-2">
                <div className="flex items-center justify-between text-xs font-bold text-[#242424]">
                  {possessionView.teams.map((t) => (
                    <span key={t.team_id}>
                      {t.label} {t.possession_percent.toFixed(1)}%
                    </span>
                  ))}
                </div>
                <div className="h-3 w-full rounded-full overflow-hidden flex bg-[#E8E3D8]">
                  {possessionView.teams.map((t) => (
                    <div
                      key={t.team_id}
                      className="h-full transition-all duration-500"
                      style={{
                        width: `${t.possession_percent}%`,
                        backgroundColor: t.color_hex || '#A3A3A3',
                      }}
                    />
                  ))}
                </div>
                <p className="text-[10px] text-[#858585]">
                  Share of analysed frames in which each team&apos;s player was detected with the ball.
                </p>
              </div>

              {/* Live status badge */}
              {lastPossessionEvent ? (
                <div
                  className={`p-4 rounded-2xl border flex items-start gap-3 ${
                    lastPossessionEvent.status === 'lost'
                      ? 'bg-[#FEF2F2] border-[#FECACA] text-[#991B1B]'
                      : 'bg-[#F0FDF4] border-[#BBF7D0] text-[#166534]'
                  }`}
                >
                  {lastPossessionEvent.status === 'lost' ? (
                    <ShieldAlert className="w-5 h-5 shrink-0 text-[#DC2626]" />
                  ) : (
                    <ArrowRightLeft className="w-5 h-5 shrink-0 text-[#16A34A]" />
                  )}
                  <div className="text-xs space-y-0.5">
                    <span className="font-black text-sm block">
                      {lastPossessionEvent.status === 'lost'
                        ? 'Possession Lost — Ball Changed Team'
                        : 'Possession Not Lost — Same Team Pass'}
                    </span>
                    <span className="font-mono">
                      {formatEventTime(lastPossessionEvent.timestamp)} • {lastPossessionEvent.description}
                    </span>
                    <span className="block opacity-80">
                      Current state:{' '}
                      {possessionView.status === 'in_transit'
                        ? `ball in transit (last carrier ${teamName(possessionView.currTeam)} #${possessionView.currPlayerId ?? '?'})`
                        : possessionView.carrier
                        ? `${possessionView.carrier.team_label} #${possessionView.carrier.track_id} holding`
                        : 'no carrier'}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="p-4 rounded-2xl border bg-[#FAF8F4] border-[#E8E3D8] text-xs text-[#555555] flex items-center gap-2">
                  <CircleDot className="w-4 h-4 text-[#F5B700]" />
                  <span>
                    {possessionView.carrier
                      ? `${possessionView.carrier.team_label} #${possessionView.carrier.track_id} has the ball — no possession change yet.`
                      : 'Waiting for the first ball carrier (nearest player to the ball).'}
                  </span>
                </div>
              )}
            </div>

            {/* Possession transition log */}
            <div className="lg:col-span-5 bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-4 shadow-2xs flex flex-col">
              <div className="flex items-center justify-between pb-3 border-b border-[#E8E3D8]">
                <h4 className="text-xs font-bold uppercase tracking-wider text-[#242424] flex items-center gap-2">
                  <Clock className="w-4 h-4" />
                  Possession Transition Log
                </h4>
                <span className="text-[10px] font-mono text-[#858585]">
                  {possessionView.totalLosses} lost • {possessionView.totalPasses} not lost
                </span>
              </div>
              {possessionView.events.length === 0 ? (
                <div className="py-8 text-center text-xs text-[#858585]">
                  No possession transitions recorded yet.
                </div>
              ) : (
                <div className="mt-2 max-h-80 overflow-y-auto divide-y divide-[#E8E3D8] text-xs">
                  {possessionView.events.map((evt) => {
                    const fromTeam = possessionView.teams.find((t) => t.team_id === evt.from_team);
                    const toTeam = possessionView.teams.find((t) => t.team_id === evt.to_team);
                    return (
                      <div key={evt.id} className="py-2 flex items-center justify-between gap-2">
                        <span className="font-mono text-[11px] text-[#858585] w-14 shrink-0">
                          {formatEventTime(evt.timestamp)}
                        </span>
                        <div className="flex items-center gap-1.5 flex-1 min-w-0 font-semibold text-[#242424]">
                          <span
                            className="w-2.5 h-2.5 rounded-sm shrink-0"
                            style={{ backgroundColor: fromTeam?.color_hex || '#A3A3A3' }}
                          />
                          <span className="truncate">
                            {teamName(evt.from_team)} #{evt.from_player_id}
                          </span>
                          <ArrowRight className="w-3.5 h-3.5 text-[#858585] shrink-0" />
                          <span
                            className="w-2.5 h-2.5 rounded-sm shrink-0"
                            style={{ backgroundColor: toTeam?.color_hex || '#A3A3A3' }}
                          />
                          <span className="truncate">
                            {teamName(evt.to_team)} #{evt.to_player_id}
                          </span>
                        </div>
                        <span
                          className={`text-[10px] font-bold px-2 py-0.5 rounded-full whitespace-nowrap ${
                            evt.status === 'lost'
                              ? 'bg-[#FEE2E2] text-[#B91C1C]'
                              : 'bg-[#DCFCE7] text-[#15803D]'
                          }`}
                        >
                          {evt.status === 'lost' ? 'Lost' : 'Not lost'}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}
      </div>

    </div>
  );
};
