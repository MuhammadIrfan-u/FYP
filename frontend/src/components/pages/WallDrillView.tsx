'use client';

import React, { useEffect, useRef, useState } from 'react';
import { drillByPage } from '@/lib/drillCatalog';
import { AlertTriangle, BrickWall, Download, Loader2, Play, UploadCloud } from 'lucide-react';
import type { DrillJob, WallDrillSummary, WallRep } from '@/types/football';
import { getPassingDrillJob, startWallDrill, uploadVideoToYOLO } from '@/lib/yoloApi';
import { DrillHowTo } from '@/components/common/DrillHowTo';
import { CoachFeedbackPanel, CoachTimeline } from '@/components/common/DrillCoachFeedback';

const card = 'bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-5 shadow-2xs';
const label = 'text-[11px] font-semibold text-[#858585]';

const sec = (v: number | null | undefined) => (v != null ? `${v.toFixed(2)}s` : '-');
const ratingColor = (r: number) =>
  r >= 8 ? '#15803D' : r >= 6.5 ? '#2563EB' : r >= 5 ? '#B45309' : '#B91C1C';
const PART_LABEL: Record<string, string> = {
  accuracy: 'Accuracy',
  return_speed: 'Return speed',
  first_touch: 'First touch',
  rhythm: 'Rhythm',
};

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

/** Wall passing drill: one player, ball to the wall and back. */
export const WallDrillView: React.FC = () => {
  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [playTime, setPlayTime] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState<'idle' | 'uploading' | 'starting'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<DrillJob | null>(null);
  const [replay, setReplay] = useState<DrillJob | null>(null);

  const jobId = job?.job_id;
  const jobActive = job?.status === 'queued' || job?.status === 'running';

  // Results reused from an identical earlier run still show a short processing animation.
  useEffect(() => {
    if (!replay) return;
    const steps = 25 + Math.floor(Math.random() * 10);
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
      // Fixed drill settings (backend defaults): not user-editable.
      const started = await startWallDrill(uploaded.saved_name, {});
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

  const summary = job?.summary as unknown as WallDrillSummary | null | undefined;
  const report = summary?.wall_report;
  const reps: WallRep[] = summary?.passes ?? ((job?.passes ?? []) as unknown as WallRep[]);
  const peak = Math.max(1, ...(report?.timeline.reps_per_minute ?? [1]));

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <div className="p-2.5 rounded-xl bg-[#262626] text-white">
          <BrickWall className="w-5 h-5" />
        </div>
        <div>
          <h2 className="text-lg font-extrabold text-[#242424]">{drillByPage('drill_wall')?.title}</h2>
          <p className="text-xs text-[#858585]">
            One player passes the ball against a wall and controls the return. A rep counts when
            the ball leaves the player, goes away and comes back. A ball that does not come back in
            time is a miss.
          </p>
        </div>
      </div>

      <DrillHowTo page="drill_wall" />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className={`${card} lg:col-span-1 space-y-4`}>
          <button
            onClick={() => fileRef.current?.click()}
            className="w-full border-2 border-dashed border-[#D9D3C5] hover:border-[#262626] rounded-2xl p-6 flex flex-col items-center gap-2 text-xs text-[#858585] transition-colors"
          >
            <UploadCloud className="w-6 h-6 text-[#404040]" />
            <span className="font-semibold text-[#242424] break-all">
              {file ? file.name : 'Choose a wall drill video'}
            </span>
            <span>Fixed camera, player and ball in frame</span>
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />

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
                  : 'Count wall passes'}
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
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className={card}>
              <div className={label}>Reps</div>
              <div className="text-3xl font-extrabold text-[#242424] mt-1">{report?.reps ?? reps.length}</div>
            </div>
            <div className={card}>
              <div className={label}>Misses</div>
              <div className="text-3xl font-extrabold text-[#242424] mt-1">{report?.misses ?? '-'}</div>
            </div>
            <div className={card}>
              <div className={label}>Success</div>
              <div className="text-2xl font-extrabold text-[#242424] mt-1">
                {report?.success_pct != null ? `${report.success_pct}%` : '-'}
              </div>
            </div>
            <div className={card}>
              <div className={label}>Avg round trip</div>
              <div className="text-2xl font-extrabold text-[#242424] mt-1">{sec(report?.return.avg_sec)}</div>
            </div>
          </div>

          {job?.status === 'completed' && summary?.coach_feedback && (
            <CoachFeedbackPanel feedback={summary.coach_feedback} />
          )}

          {report && (
            <div className={`${card} space-y-5`}>
              <div className="text-xs font-bold text-[#242424]">Drill report</div>

              <div className="flex flex-col sm:flex-row gap-4">
                <div className="px-4 py-3 rounded-xl bg-white border border-[#E8E3D8] sm:w-56">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs font-bold text-[#242424]">Rating</span>
                    <span className="text-3xl font-extrabold" style={{ color: ratingColor(report.rating.rating) }}>
                      {report.rating.rating.toFixed(1)}
                    </span>
                  </div>
                  <div className="text-[10px] font-semibold uppercase mb-2" style={{ color: ratingColor(report.rating.rating) }}>
                    {report.rating.verdict}
                  </div>
                  {Object.entries(report.rating.parts).map(([k, v]) => (
                    <div key={k} className="flex items-center gap-2 text-[10px] text-[#555555]">
                      <span className="w-20">{PART_LABEL[k] ?? k}</span>
                      <div className="flex-1 h-1.5 rounded bg-[#EEEBE3]">
                        <div className="h-1.5 rounded bg-[#262626]" style={{ width: `${(v ?? 0) * 10}%` }} />
                      </div>
                      <span className="w-6 text-right font-semibold">{v}</span>
                    </div>
                  ))}
                </div>
                <div className="flex-1 grid grid-cols-2 sm:grid-cols-3 gap-2">
                  <Stat name="Reps / min" value={report.reps_per_min} />
                  <Stat name="Best streak" value={`${report.best_streak} reps`} hint="in a row without a miss" />
                  <Stat name="Avg touch time" value={sec(report.touch.avg_hold_sec)} hint="control before next kick" />
                  <Stat name="Fastest round trip" value={sec(report.return.fastest_sec)} />
                  <Stat name="Slowest round trip" value={sec(report.return.slowest_sec)} />
                  <Stat
                    name="Rhythm"
                    value={report.tempo.consistency_score != null ? `${report.tempo.consistency_score}/100` : '-'}
                    hint="steady timing = higher"
                  />
                </div>
              </div>
              <p className="text-[10px] text-[#858585]">
                Accuracy: reps vs misses. Return speed: round trip to the wall and back. First touch:
                quick control before the next pass. Rhythm: how even the time between passes is.
              </p>

              <div>
                <div className={`${label} mb-2`}>Reps per minute</div>
                <div className="flex items-end gap-1 h-24">
                  {report.timeline.reps_per_minute.map((n, i) => (
                    <div key={i} className="flex-1 flex flex-col items-center justify-end h-full">
                      <span className="text-[9px] text-[#555555]">{n}</span>
                      <div className="w-full rounded-t bg-[#262626]" style={{ height: `${(n / peak) * 80}%` }} />
                      <span className="text-[9px] text-[#858585]">{i + 1}</span>
                    </div>
                  ))}
                </div>
                {report.miss_times.length > 0 && (
                  <p className="text-[11px] text-[#555555] mt-2">
                    Misses at {report.miss_times.map((t) => `${t.toFixed(1)}s`).join(', ')}
                  </p>
                )}
              </div>

              {(job?.heatmap_urls?.players || job?.heatmap_urls?.ball) && (
                <div>
                  <div className={`${label} mb-2`}>Heatmaps</div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {job.heatmap_urls.players && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={job.heatmap_urls.players} alt="Player position heatmap" className="w-full rounded-xl border border-[#E8E3D8]" />
                    )}
                    {job.heatmap_urls.ball && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={job.heatmap_urls.ball} alt="Ball heatmap" className="w-full rounded-xl border border-[#E8E3D8]" />
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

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
              {job.status === 'completed' && !!summary?.coach_feedback?.timeline?.length && (
                <CoachTimeline
                  timeline={summary.coach_feedback.timeline}
                  windowSec={summary.coach_feedback.window_sec ?? 5}
                  playTime={playTime}
                  unit="rep"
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
            <div className="text-xs font-bold text-[#242424] mb-3">Rep log</div>
            {reps.length === 0 ? (
              <p className="text-xs text-[#858585]">No reps yet.</p>
            ) : (
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-xs">
                  <thead className="text-[#858585] text-left">
                    <tr>
                      <th className="py-1.5">#</th>
                      <th>Kick</th>
                      <th>Round trip</th>
                      <th>Touch</th>
                      <th>Wall side</th>
                    </tr>
                  </thead>
                  <tbody>
                    {reps.map((r) => (
                      <tr key={r.number} className="border-t border-[#E8E3D8] text-[#242424]">
                        <td className="py-1.5 font-bold">{r.number}</td>
                        <td>{r.kick_time.toFixed(2)}s</td>
                        <td>{sec(r.return_sec)}</td>
                        <td>{sec(r.hold_sec)}</td>
                        <td className="capitalize">{r.wall_side}</td>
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
