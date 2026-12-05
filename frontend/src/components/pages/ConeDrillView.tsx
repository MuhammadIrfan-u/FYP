'use client';

import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Download, Loader2, Play, UploadCloud } from 'lucide-react';
import type {
  ConeCircuitReport,
  ConeDrillKind,
  ConeDrillSummary,
  ConeLap,
  ConePass,
  ConeTargetReport,
  DrillJob,
  PageId,
} from '@/types/football';
import { getPassingDrillJob, startConeDrill, uploadVideoToYOLO } from '@/lib/yoloApi';
import { DrillHowTo } from '@/components/common/DrillHowTo';
import { drillByPage } from '@/lib/drillCatalog';

const card = 'bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-5 shadow-2xs';
const label = 'text-[11px] font-semibold text-[#858585]';

const sec = (v: number | null | undefined) => (v != null ? `${v.toFixed(2)}s` : '-');
const ratingColor = (r: number) =>
  r >= 8 ? '#15803D' : r >= 6.5 ? '#2563EB' : r >= 5 ? '#B45309' : '#B91C1C';
const PART_LABEL: Record<string, string> = {
  completion: 'Completion',
  speed: 'Speed',
  tight_turns: 'Tight turns',
  consistency: 'Consistency',
  ball_control: 'Ball control',
  accuracy: 'Accuracy',
  near_misses: 'Near misses',
  pass_power: 'Pass power',
};
const PAGE: Record<ConeDrillKind, PageId> = {
  cone_circuit: 'drill_cone_circuit',
  cone_shuttle: 'drill_cone_shuttle',
  cone_target: 'drill_cone_target',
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

const Big: React.FC<{ name: string; value: React.ReactNode }> = ({ name, value }) => (
  <div className={card}>
    <div className={label}>{name}</div>
    <div className="text-2xl font-extrabold text-[#242424] mt-1">{value}</div>
  </div>
);

const Rating: React.FC<{ r: ConeCircuitReport['rating'] }> = ({ r }) => (
  <div className="px-4 py-3 rounded-xl bg-white border border-[#E8E3D8] sm:w-56">
    <div className="flex items-baseline justify-between">
      <span className="text-xs font-bold text-[#242424]">Rating</span>
      <span className="text-3xl font-extrabold" style={{ color: ratingColor(r.rating) }}>
        {r.rating.toFixed(1)}
      </span>
    </div>
    <div className="text-[10px] font-semibold uppercase mb-2" style={{ color: ratingColor(r.rating) }}>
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
);

/** Cone drills: 2-cone roundabout (8 laps), cone shuttle sprint, pass at the cone. */
export const ConeDrillView: React.FC<{ kind: ConeDrillKind }> = ({ kind }) => {
  const guide = drillByPage(PAGE[kind])!;
  const Icon = guide.icon;
  const isTarget = kind === 'cone_target';
  const fileRef = useRef<HTMLInputElement>(null);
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
    try {
      setBusy('uploading');
      const uploaded = await uploadVideoToYOLO(file);
      setBusy('starting');
      const started = await startConeDrill(uploaded.saved_name, kind, 8);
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

  const summary = job?.summary as unknown as ConeDrillSummary | null | undefined;
  const items = (summary?.passes ?? job?.passes ?? []) as unknown[];
  const laps = isTarget ? [] : (items as ConeLap[]);
  const shots = isTarget ? (items as ConePass[]) : [];
  const circuit = !isTarget ? (summary?.cone_report as ConeCircuitReport | undefined) : undefined;
  const target = isTarget ? (summary?.cone_report as ConeTargetReport | undefined) : undefined;
  const turnLabel = 'At the cone';
  const ra = kind === 'cone_circuit'; // 2-cone roundabout: two halves, no turn phase

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <div className="p-2.5 rounded-xl bg-[#262626] text-white">
          <Icon className="w-5 h-5" />
        </div>
        <div>
          <h2 className="text-lg font-extrabold text-[#242424]">{guide.title}</h2>
          <p className="text-xs text-[#858585]">{guide.summary}</p>
        </div>
      </div>

      <DrillHowTo page={PAGE[kind]} />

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
            <span>Fixed camera, {ra ? 'both cones' : 'cone'} visible at the start</span>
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
                : jobActive
                  ? `Processing ${job?.progress != null ? `${job.progress.toFixed(0)}%` : '…'}`
                  : 'Analyse drill'}
          </button>
          {summary?.cone && (
            <p className="text-[11px] text-[#555555]">
              {ra ? '2 cones found' : 'Cone found'}: <span className="font-semibold capitalize">{summary.cone.colour}</span>
            </p>
          )}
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
          {isTarget ? (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <Big name="Passes" value={target?.passes ?? shots.length} />
              <Big name="Hits" value={target?.hits ?? shots.filter((s) => s.hit).length} />
              <Big name="Accuracy" value={target?.accuracy_pct != null ? `${target.accuracy_pct}%` : '-'} />
              <Big name="Avg miss" value={target?.avg_miss_m != null ? `${target.avg_miss_m} m` : '-'} />
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <Big name="Laps" value={`${circuit?.laps ?? laps.length} / ${circuit?.target_laps ?? 8}`} />
              <Big name="Incomplete" value={circuit?.incomplete ?? '-'} />
              <Big name="Avg lap" value={sec(circuit?.lap_time.avg_sec)} />
              <Big name="Fastest lap" value={sec(circuit?.lap_time.fastest_sec)} />
            </div>
          )}

          {circuit && (
            <div className={`${card} space-y-4`}>
              <div className="text-xs font-bold text-[#242424]">Drill report</div>
              <div className="flex flex-col sm:flex-row gap-4">
                <Rating r={circuit.rating} />
                <div className="flex-1 grid grid-cols-2 sm:grid-cols-3 gap-2">
                  <Stat name={ra ? 'Round the far cone' : 'To the cone'} value={sec(circuit.phases.out_sec)} hint="average" />
                  {!ra && <Stat name={turnLabel} value={sec(circuit.phases.circle_sec)} hint="average" />}
                  <Stat name={ra ? 'Back round the first' : 'Back to start'} value={sec(circuit.phases.back_sec)} hint="average" />
                  <Stat
                    name="Fatigue"
                    value={circuit.fatigue_pct != null ? `${circuit.fatigue_pct > 0 ? '+' : ''}${circuit.fatigue_pct}%` : '-'}
                    hint="later laps vs early laps (+ = slower)"
                  />
                  <Stat
                    name="Consistency"
                    value={circuit.consistency_score != null ? `${circuit.consistency_score}/100` : '-'}
                    hint="even lap times = higher"
                  />
                  <Stat name="Laps / min" value={circuit.laps_per_min} />
                  <Stat
                    name="Ball control"
                    value={circuit.ball_control_pct != null ? `${circuit.ball_control_pct}%` : '-'}
                    hint="ball at the feet while running"
                  />
                  {Object.keys(circuit.directions).length > 0 && (
                    <Stat
                      name="Direction"
                      value={
                        Object.entries(circuit.directions)
                          .map(([k, v]) => `${v} ${k === 'clockwise' ? '↻' : '↺'}`)
                          .join('  ') || '-'
                      }
                      hint="clockwise ↻ / anticlockwise ↺"
                    />
                  )}
                </div>
              </div>
            </div>
          )}

          {target && (
            <div className={`${card} space-y-4`}>
              <div className="text-xs font-bold text-[#242424]">Drill report</div>
              <div className="flex flex-col sm:flex-row gap-4">
                <Rating r={target.rating} />
                <div className="flex-1 grid grid-cols-2 sm:grid-cols-3 gap-2">
                  <Stat name="Best streak" value={`${target.best_streak} hits`} hint="in a row" />
                  <Stat name="Pass speed" value={target.avg_speed_mps != null ? `${target.avg_speed_mps} m/s` : '-'} hint="rough" />
                  <Stat name="Distance" value={target.avg_distance_m != null ? `${target.avg_distance_m} m` : '-'} hint="to the cone, rough" />
                  <Stat
                    name="Misses went"
                    value={
                      Object.entries(target.miss_sides)
                        .map(([k, v]) => `${v} ${k}`)
                        .join(', ') || '-'
                    }
                  />
                  <Stat name="Passes / min" value={target.passes_per_min} />
                </div>
              </div>
              <p className="text-[10px] text-[#858585]">
                Distances and speeds are estimated from the player&apos;s height in the video, so treat them as rough.
              </p>
            </div>
          )}

          {(job?.heatmap_urls?.players || job?.heatmap_urls?.ball) && (
            <div className={card}>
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
              <video src={job.video_url} controls className="w-full rounded-xl bg-black" />
            </div>
          )}

          <div className={card}>
            <div className="text-xs font-bold text-[#242424] mb-3">{isTarget ? 'Pass log' : 'Lap log'}</div>
            {items.length === 0 ? (
              <p className="text-xs text-[#858585]">Nothing yet.</p>
            ) : isTarget ? (
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-xs">
                  <thead className="text-[#858585] text-left">
                    <tr>
                      <th className="py-1.5">#</th>
                      <th>Time</th>
                      <th>Result</th>
                      <th>Miss by</th>
                      <th>Speed</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shots.map((p) => (
                      <tr key={p.number} className="border-t border-[#E8E3D8] text-[#242424]">
                        <td className="py-1.5 font-bold">{p.number}</td>
                        <td>{p.kick_time.toFixed(2)}s</td>
                        <td className={p.hit ? 'text-[#15803D] font-semibold' : 'text-[#B91C1C]'}>
                          {p.hit ? 'Hit' : `Miss${p.side ? ` (${p.side})` : ''}`}
                        </td>
                        <td>{p.hit ? '-' : p.miss_m != null ? `${p.miss_m} m` : '-'}</td>
                        <td>{p.speed_mps != null ? `${p.speed_mps} m/s` : '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-xs">
                  <thead className="text-[#858585] text-left">
                    <tr>
                      <th className="py-1.5">Lap</th>
                      <th>Start</th>
                      <th>Total</th>
                      <th>{ra ? '1st half' : 'Out'}</th>
                      {!ra && <th>{turnLabel}</th>}
                      <th>{ra ? '2nd half' : 'Back'}</th>
                      {laps.some((l) => l.direction !== 'none') && <th>Dir</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {laps.map((l) => (
                      <tr key={l.number} className="border-t border-[#E8E3D8] text-[#242424]">
                        <td className="py-1.5 font-bold">{l.number}</td>
                        <td>{l.start_time.toFixed(1)}s</td>
                        <td className="font-semibold">{sec(l.lap_sec)}</td>
                        <td>{sec(l.out_sec)}</td>
                        {!ra && <td>{sec(l.circle_sec)}</td>}
                        <td>{sec(l.back_sec)}</td>
                        {laps.some((x) => x.direction !== 'none') && (
                          <td>{l.direction === 'clockwise' ? '↻' : l.direction === 'anticlockwise' ? '↺' : '-'}</td>
                        )}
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
