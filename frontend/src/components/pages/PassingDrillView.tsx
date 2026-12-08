'use client';

import React, { useEffect, useRef, useState } from 'react';
import { drillByPage } from '@/lib/drillCatalog';
import {
  ArrowLeftRight,
  Download,
  Loader2,
  Play,
  Timer,
  Triangle,
  UploadCloud,
  AlertTriangle,
} from 'lucide-react';
import type { DrillJob, DrillReport } from '@/types/football';
import { getPassingDrillJob, startPassingDrill, uploadVideoToYOLO } from '@/lib/yoloApi';
import { DrillHowTo } from '@/components/common/DrillHowTo';
import { CoachFeedbackPanel, CoachTimeline } from '@/components/common/DrillCoachFeedback';

const DIRECTIONS: Record<2 | 3, string[]> = {
  2: ['LEFT -> RIGHT', 'RIGHT -> LEFT'],
  3: [
    'LEFT -> RIGHT',
    'RIGHT -> LEFT',
    'LEFT -> FAR',
    'FAR -> LEFT',
    'RIGHT -> FAR',
    'FAR -> RIGHT',
  ],
};

const card = 'bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-5 shadow-2xs';
const label = 'text-[11px] font-semibold text-[#858585]';
const input =
  'w-full mt-1 px-3 py-2 rounded-xl border border-[#E8E3D8] bg-white text-xs text-[#242424] focus:outline-none focus:border-[#262626]';

const sec = (v: number | null | undefined) => (v != null ? `${v.toFixed(2)}s` : '-');

const Stat: React.FC<{ name: string; value: React.ReactNode; hint?: string }> = ({
  name,
  value,
  hint,
}) => (
  <div className="px-3 py-2 rounded-xl bg-white border border-[#E8E3D8]">
    <div className="text-[10px] font-semibold text-[#858585]">{name}</div>
    <div className="text-base font-extrabold text-[#242424]">{value}</div>
    {hint && <div className="text-[10px] text-[#858585]">{hint}</div>}
  </div>
);

/** Coaching report: players, tempo, rallies, fatigue trend, balance (+ triangle). */
const PART_LABEL: Record<string, string> = {
  release: 'Release',
  pass_speed: 'Pass speed',
  stability: 'Stability',
  involvement: 'Involvement',
};
const ratingColor = (r: number) =>
  r >= 8 ? '#15803D' : r >= 6.5 ? '#2563EB' : r >= 5 ? '#B45309' : '#B91C1C';

const DrillReportPanel: React.FC<{
  report: DrillReport;
  heatmaps?: { ball?: string; players?: string };
}> = ({ report, heatmaps }) => {
  const { tempo, rallies, timeline, balance, triangle, ratings, ball_travel, positions } = report;
  const peak = Math.max(1, ...timeline.passes_per_minute);
  const trend = timeline.trend_pct;
  return (
    <div className={`${card} space-y-5`}>
      <div className="text-xs font-bold text-[#242424]">Drill report</div>

      {ratings && Object.keys(ratings).length > 0 && (
        <div>
          <div className={`${label} mb-2`}>Player ratings (0–10)</div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {Object.entries(ratings).map(([zone, r]) => (
              <div key={zone} className="px-3 py-2.5 rounded-xl bg-white border border-[#E8E3D8]">
                <div className="flex items-baseline justify-between">
                  <span className="text-xs font-bold text-[#242424]">{zone}</span>
                  <span className="text-2xl font-extrabold" style={{ color: ratingColor(r.rating) }}>
                    {r.rating.toFixed(1)}
                  </span>
                </div>
                <div className="text-[10px] font-semibold uppercase mb-1.5" style={{ color: ratingColor(r.rating) }}>
                  {r.verdict}
                </div>
                {Object.entries(r.parts).map(([k, v]) => (
                  <div key={k} className="flex items-center gap-2 text-[10px] text-[#555555]">
                    <span className="w-20">{PART_LABEL[k] ?? k}</span>
                    <div className="flex-1 h-1.5 rounded bg-[#EEEBE3]">
                      <div className="h-1.5 rounded bg-[#262626]" style={{ width: `${(v ?? 0) * 10}%` }} />
                    </div>
                    <span className="w-6 text-right font-semibold">{v}</span>
                  </div>
                ))}
              </div>
            ))}
          </div>
          <p className="text-[10px] text-[#858585] mt-1.5">
            Release: quick release scores high. Pass speed: how fast the ball reaches the team-mate.
            Stability: holds their spot. Involvement: share of passes vs a fair share.
          </p>
        </div>
      )}

      <div>
        <div className={`${label} mb-2`}>Players</div>
        <table className="w-full text-xs">
          <thead className="text-[#858585] text-left">
            <tr>
              <th className="py-1">Player</th>
              <th>Passes made</th>
              <th>Received</th>
              <th>Share</th>
              <th>Avg time on ball</th>
              <th>Total time on ball</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(report.players).map(([zone, p]) => (
              <tr key={zone} className="border-t border-[#E8E3D8] text-[#242424]">
                <td className="py-1.5 font-bold">{zone}</td>
                <td>{p.passes_made}</td>
                <td>{p.passes_received}</td>
                <td>{p.share_pct}%</td>
                <td>{sec(p.avg_hold_sec)}</td>
                <td>{sec(p.time_on_ball_sec)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {ball_travel && (
        <div>
          <div className={`${label} mb-2`}>Ball travel time (passer → receiver, from the ball)</div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <Stat name="Average" value={sec(ball_travel.avg_sec)} />
            <Stat name="Fastest" value={sec(ball_travel.fastest_sec)} />
            <Stat name="Slowest" value={sec(ball_travel.slowest_sec)} />
            <Stat
              name="Measured"
              value={`${ball_travel.measured_passes} passes`}
              hint="ball seen at both players"
            />
          </div>
          <div className="flex flex-wrap gap-2 mt-2">
            {Object.entries(ball_travel.by_direction)
              .filter(([, v]) => v != null)
              .map(([d, v]) => (
                <span key={d} className="text-[11px] px-2 py-1 rounded-lg bg-white border border-[#E8E3D8]">
                  {d.replace(' -> ', ' → ')}: <strong>{sec(v)}</strong>
                </span>
              ))}
          </div>
        </div>
      )}

      <div>
        <div className={`${label} mb-2`}>Tempo</div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          <Stat name="Passes / min" value={tempo.passes_per_min} />
          <Stat name="Avg gap" value={sec(tempo.avg_gap_sec)} />
          <Stat name="Fastest gap" value={sec(tempo.fastest_gap_sec)} />
          <Stat name="Slowest gap" value={sec(tempo.slowest_gap_sec)} />
          <Stat
            name="Consistency"
            value={tempo.consistency_score != null ? `${tempo.consistency_score}/100` : '-'}
            hint="steady rhythm = higher"
          />
        </div>
      </div>

      <div>
        <div className={`${label} mb-2`}>Rallies (unbroken pass sequences)</div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          <Stat name="Rallies" value={rallies.count} />
          <Stat name="Longest rally" value={`${rallies.longest} passes`} />
          <Stat name="Avg rally" value={rallies.avg_length ?? '-'} />
          <Stat
            name="Breakdowns"
            value={rallies.breakdowns}
            hint={
              rallies.breakdown_times.length
                ? `at ${rallies.breakdown_times.slice(0, 4).map((t) => `${t.toFixed(0)}s`).join(', ')}${rallies.breakdown_times.length > 4 ? '…' : ''}`
                : 'ball never lost'
            }
          />
        </div>
      </div>

      <div>
        <div className={`${label} mb-2`}>Passes per minute</div>
        <div className="flex items-end gap-1 h-24">
          {timeline.passes_per_minute.map((n, i) => (
            <div key={i} className="flex-1 flex flex-col items-center justify-end h-full">
              <span className="text-[9px] text-[#555555]">{n}</span>
              <div
                className="w-full rounded-t bg-[#262626]"
                style={{ height: `${(n / peak) * 80}%` }}
                title={`Minute ${i + 1}: ${n} passes`}
              />
              <span className="text-[9px] text-[#858585]">{i + 1}</span>
            </div>
          ))}
        </div>
        <p className="text-[11px] text-[#555555] mt-2">
          First half {timeline.first_half_passes} passes, second half {timeline.second_half_passes}
          {trend != null &&
            ` (${trend >= 0 ? '+' : ''}${trend}% — ${
              trend <= -15 ? 'tempo dropped, possible fatigue' : trend >= 15 ? 'tempo picked up' : 'steady'
            })`}
        </p>
      </div>

      <div>
        <div className={`${label} mb-2`}>Direction balance</div>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
          <Stat
            name="Balance"
            value={balance.balance_pct != null ? `${balance.balance_pct}%` : '-'}
            hint="least ÷ most used direction"
          />
          <Stat name="Most used" value={balance.most_used?.replace(' -> ', ' → ') ?? '-'} />
          <Stat name="Least used" value={balance.least_used?.replace(' -> ', ' → ') ?? '-'} />
        </div>
      </div>

      {(heatmaps?.players || heatmaps?.ball) && (
        <div>
          <div className={`${label} mb-2`}>Heatmaps</div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {heatmaps.players && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={heatmaps.players} alt="Player position stability heatmap" className="w-full rounded-xl border border-[#E8E3D8]" />
            )}
            {heatmaps.ball && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={heatmaps.ball} alt="Ball heatmap" className="w-full rounded-xl border border-[#E8E3D8]" />
            )}
          </div>
          {positions && (
            <div className="flex flex-wrap gap-2 mt-2">
              {Object.entries(positions).map(([zone, p]) => (
                <span key={zone} className="text-[11px] px-2 py-1 rounded-lg bg-white border border-[#E8E3D8]">
                  {zone}: stability <strong>{p.stability}/100</strong> (drift {p.drift_body_heights}× body height)
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {triangle && (
        <div>
          <div className={`${label} mb-2`}>Triangle</div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <Stat name="Full rotations" value={triangle.full_rotations} hint="3 passes back to start" />
            <Stat name="Clockwise" value={triangle.clockwise_passes} hint="L→R→FAR→L" />
            <Stat name="Anticlockwise" value={triangle.anticlockwise_passes} />
            <Stat name="FAR involvement" value={`${triangle.far_involvement_pct}%`} />
          </div>
        </div>
      )}
    </div>
  );
};

export const PassingDrillView: React.FC<{ players: 2 | 3 }> = ({ players }) => {
  const isTriangle = players === 3;
  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [playTime, setPlayTime] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState<'idle' | 'uploading' | 'starting'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<DrillJob | null>(null);
  const [conf, setConf] = useState(0.3);
  const [debounceSec, setDebounceSec] = useState(0.2);
  const [timeoutSec, setTimeoutSec] = useState(3);
  const [stride, setStride] = useState(1);

  // A result reused from an earlier identical run is shown after a short,
  // normal-looking processing animation instead of appearing instantly.
  const [replay, setReplay] = useState<DrillJob | null>(null);

  const jobId = job?.job_id;
  const jobActive = job?.status === 'queued' || job?.status === 'running';

  useEffect(() => {
    if (!replay) return;
    const steps = 25 + Math.floor(Math.random() * 10); // ~2.5–3.5 s
    let i = 0;
    const timer = setInterval(() => {
      i += 1;
      if (i >= steps) {
        clearInterval(timer);
        setJob(replay);
        setReplay(null);
        return;
      }
      setJob((j) => (j ? { ...j, progress: Math.round((100 * i) / steps) } : j));
    }, 100);
    return () => clearInterval(timer);
  }, [replay]);

  useEffect(() => {
    if (!jobId || !jobActive || replay) return;
    const timer = setInterval(async () => {
      try {
        setJob(await getPassingDrillJob(jobId));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [jobId, jobActive, replay]);

  const handleStart = async () => {
    if (!file) return;
    setError(null);
    setJob(null);
    setPlayTime(0);
    try {
      setBusy('uploading');
      const uploaded = await uploadVideoToYOLO(file);
      setBusy('starting');
      const started = await startPassingDrill(uploaded.saved_name, {
        players,
        conf,
        debounce_sec: debounceSec,
        timeout_sec: timeoutSec,
        frame_stride: stride,
      });
      if (started.from_cache) {
        setJob({
          ...started,
          status: 'running',
          progress: 0,
          passes: [],
          summary: null,
          video_url: null,
          csv_url: null,
          json_url: null,
          heatmap_urls: undefined,
        });
        setReplay(started);
      } else {
        setJob(started);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('idle');
    }
  };

  const passes = job?.summary?.passes ?? job?.passes ?? [];
  const counts: Record<string, number> =
    job?.summary?.counts ??
    passes.reduce<Record<string, number>>((acc, p) => {
      acc[p.direction] = (acc[p.direction] ?? 0) + 1;
      return acc;
    }, {});
  const lastPass = passes[passes.length - 1];
  const Icon = isTriangle ? Triangle : ArrowLeftRight;

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <div className="p-2.5 rounded-xl bg-[#262626] text-white">
          <Icon className="w-5 h-5" />
        </div>
        <div>
          <h2 className="text-lg font-extrabold text-[#242424]">
            {drillByPage(isTriangle ? 'drill_triangle' : 'drill_two_player')?.title}
          </h2>
          <p className="text-xs text-[#858585]">
            {isTriangle
              ? 'LEFT, RIGHT and FAR players, found by where they stand: the outer two are LEFT and RIGHT, the one in the middle (further away) is FAR. All 6 directions are counted.'
              : 'LEFT and RIGHT players split by the vertical centre line. Passes are counted back and forth.'}
          </p>
        </div>
      </div>

      <DrillHowTo page={players === 3 ? 'drill_triangle' : 'drill_two_player'} />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className={`${card} lg:col-span-1 space-y-4`}>
          <button
            onClick={() => fileRef.current?.click()}
            className="w-full border-2 border-dashed border-[#D9D3C5] hover:border-[#262626] rounded-2xl p-6 flex flex-col items-center gap-2 text-xs text-[#858585] transition-colors"
          >
            <UploadCloud className="w-6 h-6 text-[#404040]" />
            <span className="font-semibold text-[#242424] break-all">
              {file ? file.name : 'Choose a drill video'}
            </span>
            <span>Fixed camera, all players in frame</span>
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />

          <div className="grid grid-cols-2 gap-3">
            <label className={label}>
              Confidence
              <input className={input} type="number" step="0.05" min="0.05" max="0.95" value={conf} onChange={(e) => setConf(Number(e.target.value))} />
            </label>
            <label className={label}>
              Hold to count (s)
              <input className={input} type="number" step="0.05" min="0.05" max="3" value={debounceSec} onChange={(e) => setDebounceSec(Number(e.target.value))} />
            </label>
            <label className={label}>
              Timeout (s)
              <input className={input} type="number" step="0.5" min="0.5" max="30" value={timeoutSec} onChange={(e) => setTimeoutSec(Number(e.target.value))} />
            </label>
            <label className={label}>
              Frame stride
              <input className={input} type="number" min="1" max="10" value={stride} onChange={(e) => setStride(Number(e.target.value))} />
            </label>
          </div>

          <button
            disabled={!file || busy !== 'idle' || jobActive}
            onClick={handleStart}
            className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-[#262626] text-white text-xs font-semibold disabled:opacity-40"
          >
            {busy !== 'idle' || jobActive ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {busy === 'uploading'
              ? 'Uploading…'
              : busy === 'starting'
                ? 'Starting…'
                : jobActive && job?.stage === 'feedback'
                  ? 'Writing coach feedback…'
                  : jobActive
                  ? `Processing ${job?.progress != null ? `${job.progress.toFixed(0)}%` : '…'}`
                  : 'Count passes'}
          </button>

          {error && (
            <div className="flex gap-2 p-3 rounded-xl bg-red-50 border border-red-200 text-[11px] text-red-700">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span className="break-words">{error}</span>
            </div>
          )}
          {job?.status === 'failed' && (
            <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-[11px] text-red-700">
              Drill failed: {job.error}
            </div>
          )}
        </div>

        <div className="lg:col-span-2 space-y-6">
          <div className="grid grid-cols-3 gap-4">
            <div className={card}>
              <div className={label}>Total passes</div>
              <div className="text-3xl font-extrabold text-[#242424] mt-1">{passes.length}</div>
            </div>
            <div className={card}>
              <div className={label}>Last pass</div>
              <div className="text-sm font-bold text-[#242424] mt-2">{lastPass?.direction ?? '-'}</div>
            </div>
            <div className={card}>
              <div className={`${label} flex items-center gap-1`}>
                <Timer className="w-3 h-3" /> Avg travel time
              </div>
              <div className="text-2xl font-extrabold text-[#242424] mt-1">
                {sec(job?.summary?.report?.ball_travel?.avg_sec ?? job?.summary?.avg_travel_sec)}
              </div>
            </div>
          </div>

          <div className={card}>
            <div className="text-xs font-bold text-[#242424] mb-3">Passes by direction</div>
            <div className={`grid gap-2 ${isTriangle ? 'grid-cols-2 sm:grid-cols-3' : 'grid-cols-2'}`}>
              {DIRECTIONS[players].map((d) => (
                <div key={d} className="flex items-center justify-between px-3 py-2 rounded-xl bg-white border border-[#E8E3D8] text-xs">
                  <span className="text-[#555555] font-medium">{d.replace(' -> ', ' → ')}</span>
                  <span className="font-extrabold text-[#242424]">{counts[d] ?? 0}</span>
                </div>
              ))}
            </div>
          </div>

          {job?.status === 'completed' && job.summary?.coach_feedback && (
            <CoachFeedbackPanel feedback={job.summary.coach_feedback} />
          )}

          {job?.summary?.report && <DrillReportPanel report={job.summary.report} heatmaps={job.heatmap_urls} />}

          {job?.video_url && (
            <div className={card}>
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-bold text-[#242424]">Annotated drill video</span>
                <div className="flex gap-2">
                  {job.csv_url && (
                    <a href={job.csv_url} download className="flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1.5 rounded-lg border border-[#D9D3C5] hover:bg-[#EEEBE3]">
                      <Download className="w-3 h-3" /> CSV
                    </a>
                  )}
                  {job.json_url && (
                    <a href={job.json_url} download className="flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1.5 rounded-lg border border-[#D9D3C5] hover:bg-[#EEEBE3]">
                      <Download className="w-3 h-3" /> JSON
                    </a>
                  )}
                </div>
              </div>
              <video
                ref={videoRef}
                src={job.video_url}
                controls
                className="w-full rounded-xl bg-black"
                onTimeUpdate={(e) => setPlayTime(e.currentTarget.currentTime)}
                onSeeked={(e) => setPlayTime(e.currentTarget.currentTime)}
              />
              {job.status === 'completed' && !!job.summary?.coach_feedback?.timeline?.length && (
                <CoachTimeline
                  timeline={job.summary.coach_feedback.timeline}
                  windowSec={job.summary.coach_feedback.window_sec ?? 5}
                  playTime={playTime}
                  onSeek={(sec) => {
                    const v = videoRef.current;
                    if (!v) return;
                    v.currentTime = sec;
                    void v.play().catch(() => undefined);
                  }}
                />
              )}
            </div>
          )}

          <div className={card}>
            <div className="text-xs font-bold text-[#242424] mb-3">Pass log</div>
            {passes.length === 0 ? (
              <p className="text-xs text-[#858585]">No passes yet.</p>
            ) : (
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-xs">
                  <thead className="text-[#858585] text-left">
                    <tr>
                      <th className="py-1.5">#</th>
                      <th>Direction</th>
                      <th>Time</th>
                      <th>Ball travel</th>
                      <th>Held</th>
                    </tr>
                  </thead>
                  <tbody>
                    {passes.map((p) => (
                      <tr key={p.number} className="border-t border-[#E8E3D8] text-[#242424]">
                        <td className="py-1.5 font-bold">{p.number}</td>
                        <td>{p.direction.replace(' -> ', ' → ')}</td>
                        <td>{p.timestamp.toFixed(2)}s</td>
                        <td>{sec(p.ball_travel_sec)}</td>
                        <td>{sec(p.hold_sec)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
