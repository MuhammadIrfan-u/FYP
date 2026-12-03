'use client';

import React, { useEffect, useRef, useState } from 'react';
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
const DrillReportPanel: React.FC<{ report: DrillReport }> = ({ report }) => {
  const { tempo, rallies, timeline, balance, triangle } = report;
  const peak = Math.max(1, ...timeline.passes_per_minute);
  const trend = timeline.trend_pct;
  return (
    <div className={`${card} space-y-5`}>
      <div className="text-xs font-bold text-[#242424]">Drill report</div>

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
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState<'idle' | 'uploading' | 'starting'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<DrillJob | null>(null);
  const [conf, setConf] = useState(0.3);
  const [debounce, setDebounce] = useState(4);
  const [timeoutSec, setTimeoutSec] = useState(3);
  const [farY, setFarY] = useState(0.65);
  const [farMaxH, setFarMaxH] = useState('');
  const [stride, setStride] = useState(1);

  const jobId = job?.job_id;
  const jobActive = job?.status === 'queued' || job?.status === 'running';

  useEffect(() => {
    if (!jobId || !jobActive) return;
    const timer = setInterval(async () => {
      try {
        setJob(await getPassingDrillJob(jobId));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [jobId, jobActive]);

  const handleStart = async () => {
    if (!file) return;
    setError(null);
    setJob(null);
    try {
      setBusy('uploading');
      const uploaded = await uploadVideoToYOLO(file);
      setBusy('starting');
      const started = await startPassingDrill(uploaded.saved_name, {
        players,
        conf,
        debounce_frames: debounce,
        timeout_sec: timeoutSec,
        far_y_ratio: farY,
        far_max_height_ratio: isTriangle && farMaxH ? Number(farMaxH) : null,
        frame_stride: stride,
      });
      setJob(started);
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
            {isTriangle ? '3-Player Triangle Passing Drill' : '2-Player Passing Drill'}
          </h2>
          <p className="text-xs text-[#858585]">
            {isTriangle
              ? 'LEFT, RIGHT and FAR players. Players whose feet are above the FAR line count as FAR. All 6 directions are counted.'
              : 'LEFT and RIGHT players split by the vertical centre line. Passes are counted back and forth.'}
          </p>
        </div>
      </div>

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
              Debounce (frames)
              <input className={input} type="number" min="1" max="30" value={debounce} onChange={(e) => setDebounce(Number(e.target.value))} />
            </label>
            <label className={label}>
              Timeout (s)
              <input className={input} type="number" step="0.5" min="0.5" max="30" value={timeoutSec} onChange={(e) => setTimeoutSec(Number(e.target.value))} />
            </label>
            <label className={label}>
              Frame stride
              <input className={input} type="number" min="1" max="10" value={stride} onChange={(e) => setStride(Number(e.target.value))} />
            </label>
            {isTriangle && (
              <>
                <label className={label}>
                  FAR line (height ratio)
                  <input className={input} type="number" step="0.05" min="0.1" max="0.95" value={farY} onChange={(e) => setFarY(Number(e.target.value))} />
                </label>
                <label className={label}>
                  FAR max box height
                  <input className={input} type="number" step="0.05" min="0.05" max="1" placeholder="off" value={farMaxH} onChange={(e) => setFarMaxH(e.target.value)} />
                </label>
              </>
            )}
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
                {job?.summary?.avg_travel_sec != null ? `${job.summary.avg_travel_sec.toFixed(2)}s` : '-'}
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

          {job?.summary?.report && <DrillReportPanel report={job.summary.report} />}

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
                      <th>Travel</th>
                      <th>Held</th>
                    </tr>
                  </thead>
                  <tbody>
                    {passes.map((p) => (
                      <tr key={p.number} className="border-t border-[#E8E3D8] text-[#242424]">
                        <td className="py-1.5 font-bold">{p.number}</td>
                        <td>{p.direction.replace(' -> ', ' → ')}</td>
                        <td>{p.timestamp.toFixed(2)}s</td>
                        <td>{p.travel_sec != null ? `${p.travel_sec.toFixed(2)}s` : '-'}</td>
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
