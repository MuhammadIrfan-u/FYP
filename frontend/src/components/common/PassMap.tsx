'use client';

import React, { useMemo, useState } from 'react';
import { MoveUpRight } from 'lucide-react';
import type { PassMapEntry } from '@/types/football';
import { PitchLines } from '@/components/common/PassNetwork';

interface PassMapProps {
  passes: PassMapEntry[];
  pitch: { length: number; width: number };
  color: (team: number) => string;
  teamName: (team: number) => string;
}

const fmt = (t: number) => {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
};

/**
 * Every pass drawn on the 2D pitch as an arrow from where it was played to
 * where it ended, labelled with its time. Intercepted passes are dashed.
 */
export const PassMap: React.FC<PassMapProps> = ({ passes, pitch, color, teamName }) => {
  const [team, setTeam] = useState<0 | 1 | 2>(0); // 0 = both teams
  const [active, setActive] = useState<number | null>(null);
  const { length: L, width: W } = pitch;

  const shown = useMemo(
    () =>
      passes
        .map((p, i) => ({ ...p, i }))
        .filter((p) => team === 0 || p.team === team)
        .sort((a, b) => a.timestamp - b.timestamp),
    [passes, team]
  );
  const tint = (p: PassMapEntry) => (p.team === 1 || p.team === 2 ? color(p.team) : '#E5E5E5');
  const markerId = (p: PassMapEntry) => `pm-arrow-${p.team ?? 0}`;

  return (
    <div className="p-4 rounded-2xl bg-white border border-[#E8E3D8] space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-[#242424]">
          <MoveUpRight className="w-3.5 h-3.5" /> Pass map
          <span className="font-normal text-[#858585]">({shown.length} passes)</span>
        </div>
        <div className="flex items-center gap-2">
          {([0, 1, 2] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTeam(t)}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${
                team === t ? 'text-white border-transparent' : 'border-[#E8E3D8] text-[#555555]'
              }`}
              style={team === t ? { background: t === 0 ? '#242424' : color(t) } : undefined}
            >
              {t === 0 ? 'Both' : teamName(t)}
            </button>
          ))}
        </div>
      </div>

      {shown.length === 0 ? (
        <p className="text-xs text-[#858585]">No passes with pitch positions yet.</p>
      ) : (
        <>
          <svg viewBox={`-2 -2 ${L + 4} ${W + 4}`} className="w-full rounded-xl bg-[#1F5F2E]">
            <defs>
              {[0, 1, 2].map((t) => (
                <marker
                  key={t}
                  id={`pm-arrow-${t}`}
                  viewBox="0 0 10 10"
                  refX={9}
                  refY={5}
                  markerWidth={4}
                  markerHeight={4}
                  orient="auto"
                >
                  <path d="M0,0 L10,5 L0,10 z" fill={t === 0 ? '#E5E5E5' : color(t)} />
                </marker>
              ))}
            </defs>
            <PitchLines L={L} W={W} />
            {shown.map((p) => {
              const on = active === null || active === p.i;
              const [x1, y1] = p.start;
              const [x2, y2] = p.end;
              return (
                <g
                  key={p.id ?? p.i}
                  opacity={on ? 1 : 0.2}
                  onMouseEnter={() => setActive(p.i)}
                  onMouseLeave={() => setActive(null)}
                  style={{ cursor: 'pointer' }}
                >
                  <title>
                    {`${fmt(p.timestamp)} · ${p.team ? teamName(p.team) : 'Unknown team'} · ${
                      p.completed ? 'pass' : 'intercepted'
                    }${p.distance_m != null ? ` · ${p.distance_m.toFixed(1)} m` : ''}`}
                  </title>
                  <circle cx={x1} cy={y1} r={0.7} fill={tint(p)} />
                  <line
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke={tint(p)}
                    strokeWidth={active === p.i ? 0.7 : 0.4}
                    strokeDasharray={p.completed ? undefined : '1.2 0.8'}
                    markerEnd={`url(#${markerId(p)})`}
                  />
                  <text
                    x={(x1 + x2) / 2}
                    y={(y1 + y2) / 2 - 0.8}
                    fontSize={1.9}
                    textAnchor="middle"
                    fill="white"
                    stroke="rgba(0,0,0,0.6)"
                    strokeWidth={0.25}
                    paintOrder="stroke"
                  >
                    {fmt(p.timestamp)}
                  </text>
                </g>
              );
            })}
          </svg>

          <div className="max-h-40 overflow-y-auto">
            <table className="w-full text-[11px]">
              <thead className="text-[#858585] text-left">
                <tr>
                  <th className="py-1 pr-3 font-semibold">Time</th>
                  <th className="py-1 pr-3 font-semibold">Team</th>
                  <th className="py-1 pr-3 font-semibold">Result</th>
                  <th className="py-1 pr-3 font-semibold">Length</th>
                </tr>
              </thead>
              <tbody className="text-[#242424]">
                {shown.map((p) => (
                  <tr
                    key={p.id ?? p.i}
                    onMouseEnter={() => setActive(p.i)}
                    onMouseLeave={() => setActive(null)}
                    className={active === p.i ? 'bg-[#F4F1EA]' : undefined}
                  >
                    <td className="py-0.5 pr-3 font-mono">{fmt(p.timestamp)}</td>
                    <td className="py-0.5 pr-3">
                      <span
                        className="inline-block w-2 h-2 rounded-full mr-1.5"
                        style={{ background: tint(p) }}
                      />
                      {p.team ? teamName(p.team) : '—'}
                    </td>
                    <td className="py-0.5 pr-3">{p.completed ? 'Completed' : 'Intercepted'}</td>
                    <td className="py-0.5 pr-3">
                      {p.distance_m != null ? `${p.distance_m.toFixed(1)} m` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
};
