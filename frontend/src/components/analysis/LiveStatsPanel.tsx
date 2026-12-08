'use client';

import React from 'react';
import { Activity, CircleDot, Film, Flag, Trophy, ArrowRightLeft, ShieldAlert } from 'lucide-react';
import type { TeamClusterInfo } from '@/types/football';

export interface TeamPair {
  team_1: number;
  team_2: number;
}

export interface DetectedCounts {
  player: number;
  football: number;
  goal: number;
  referee: number;
  assistant_referee: number;
}

interface LiveStatsPanelProps {
  /** e.g. "Chunk 5 / 46 · 20.0s – 25.0s" or "Live frame". */
  segmentLabel: string;
  /** Where the numbers come from (Live, Batch, 5s Chunked). */
  sourceLabel: string | null;
  counts: DetectedCounts;
  teams: TeamClusterInfo[] | null;
  score: TeamPair;
  possession: TeamPair;
  passes: TeamPair;
  losses: TeamPair;
  /** null when foul detection did not run. */
  fouls: TeamPair | null;
  ballStatus: string;
}

const FALLBACK_COLOR: Record<number, string> = { 1: '#E5E5E5', 2: '#2563EB' };

const pick = (pair: TeamPair, id: number) => (id === 1 ? pair.team_1 : pair.team_2);

const fmtPct = (v: number) => `${Math.round(v)}%`;

export const LiveStatsPanel: React.FC<LiveStatsPanelProps> = ({
  segmentLabel,
  sourceLabel,
  counts,
  teams,
  score,
  possession,
  passes,
  losses,
  fouls,
  ballStatus,
}) => {
  const teamList = teams && teams.length ? teams : null;
  const color = (id: number) =>
    teamList?.find((t) => t.team_id === id)?.color_hex || FALLBACK_COLOR[id];
  const label = (id: number) => {
    const t = teamList?.find((x) => x.team_id === id);
    return t?.color_name ? `Team ${id} · ${t.color_name}` : `Team ${id}`;
  };

  const p1 = possession.team_1;
  const p2 = possession.team_2;
  const pSum = p1 + p2;
  const p1Width = pSum > 0 ? (p1 / pSum) * 100 : 50;

  const compareRows: Array<{ name: string; pair: TeamPair; icon: React.ElementType }> = [
    { name: 'Passes', pair: passes, icon: ArrowRightLeft },
    { name: 'Possession lost', pair: losses, icon: ShieldAlert },
    ...(fouls ? [{ name: 'Fouls', pair: fouls, icon: Flag }] : []),
  ];

  const classTiles: Array<{ name: string; value: number; color: string }> = [
    { name: 'Players', value: counts.player, color: '#60A5FA' },
    { name: 'Ball', value: counts.football, color: '#FBBF24' },
    { name: 'Goals', value: counts.goal, color: '#F87171' },
    { name: 'Referees', value: counts.referee, color: '#22D3EE' },
    { name: 'Assistants', value: counts.assistant_referee, color: '#22D3EE' },
  ];

  return (
    <div className="relative bg-[#141A16] text-white rounded-2xl shadow-sm overflow-hidden border border-[#262626]">
      {/* Background: dark turf with mowing stripes and faint pitch markings */}
      <div
        aria-hidden
        className="absolute inset-0 pointer-events-none"
        style={{
          backgroundImage:
            'repeating-linear-gradient(180deg, rgba(255,255,255,0.025) 0 36px, transparent 36px 72px), radial-gradient(120% 80% at 50% 0%, rgba(34,197,94,0.16), transparent 60%), linear-gradient(180deg, #16241B 0%, #111613 100%)',
        }}
      />
      <svg
        aria-hidden
        className="absolute inset-0 w-full h-full pointer-events-none"
        viewBox="0 0 100 160"
        preserveAspectRatio="none"
        fill="none"
        stroke="rgba(255,255,255,0.07)"
        strokeWidth="0.6"
        vectorEffect="non-scaling-stroke"
      >
        <rect x="4" y="4" width="92" height="152" rx="1" vectorEffect="non-scaling-stroke" />
        <line x1="4" y1="80" x2="96" y2="80" vectorEffect="non-scaling-stroke" />
        <ellipse cx="50" cy="80" rx="14" ry="9" vectorEffect="non-scaling-stroke" />
        <rect x="26" y="4" width="48" height="22" vectorEffect="non-scaling-stroke" />
        <rect x="38" y="4" width="24" height="9" vectorEffect="non-scaling-stroke" />
        <rect x="26" y="134" width="48" height="22" vectorEffect="non-scaling-stroke" />
        <rect x="38" y="147" width="24" height="9" vectorEffect="non-scaling-stroke" />
      </svg>

      {/* Header strip */}
      <div className="relative px-5 py-3 flex items-center justify-between border-b border-white/10 bg-black/20 backdrop-blur-[2px]">
        <h4 className="text-xs font-bold uppercase tracking-wider flex items-center gap-2">
          <Activity className="w-4 h-4" />
          Match Stats
        </h4>
        {sourceLabel && (
          <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-white/10 text-white/80">
            {sourceLabel}
          </span>
        )}
      </div>

      <div className="relative p-5 space-y-5">
        {/* Segment */}
        <div className="flex items-center gap-2 text-[11px] font-mono text-white/60">
          <Film className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">{segmentLabel}</span>
        </div>

        {/* Scoreboard */}
        <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-3">
          {[1, 2].map((id, i) => (
            <React.Fragment key={id}>
              {i === 1 && (
                <div className="flex items-center gap-2 text-3xl font-black tabular-nums">
                  <span>{score.team_1}</span>
                  <span className="text-white/30 text-xl">–</span>
                  <span>{score.team_2}</span>
                </div>
              )}
              <div className={`flex items-center gap-2 min-w-0 ${id === 2 ? 'justify-end order-last' : ''}`}>
                {id === 1 && (
                  <span className="w-3 h-3 rounded-sm shrink-0 border border-white/30" style={{ backgroundColor: color(1) }} />
                )}
                <span className="text-xs font-semibold text-white/80 truncate">{label(id)}</span>
                {id === 2 && (
                  <span className="w-3 h-3 rounded-sm shrink-0 border border-white/30" style={{ backgroundColor: color(2) }} />
                )}
              </div>
            </React.Fragment>
          ))}
        </div>
        <div className="flex items-center justify-center gap-1.5 text-[10px] text-white/50 -mt-3">
          <Trophy className="w-3 h-3" />
          Goals
        </div>

        {/* Possession bar */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px] font-bold">
            <span>{fmtPct(p1)}</span>
            <span className="text-white/50 font-medium uppercase tracking-wider text-[10px]">Possession</span>
            <span>{fmtPct(p2)}</span>
          </div>
          <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-white/10">
            <div className="h-full transition-all duration-500" style={{ width: `${p1Width}%`, backgroundColor: color(1) }} />
            <div className="h-full flex-1 transition-all duration-500" style={{ backgroundColor: color(2) }} />
          </div>
        </div>

        {/* Team comparison rows */}
        <div className="space-y-2">
          {compareRows.map(({ name, pair, icon: Icon }) => {
            const a = pick(pair, 1);
            const b = pick(pair, 2);
            const total = a + b;
            return (
              <div key={name} className="grid grid-cols-[2rem_1fr_2rem] items-center gap-2 text-xs">
                <span className="font-black tabular-nums text-left">{a}</span>
                <div className="space-y-1">
                  <div className="flex items-center justify-center gap-1.5 text-[10px] text-white/60 uppercase tracking-wider">
                    <Icon className="w-3 h-3" />
                    {name}
                  </div>
                  <div className="h-1 w-full rounded-full overflow-hidden flex bg-white/10">
                    <div className="h-full" style={{ width: `${total ? (a / total) * 100 : 0}%`, backgroundColor: color(1) }} />
                    <div className="h-full ml-auto" style={{ width: `${total ? (b / total) * 100 : 0}%`, backgroundColor: color(2) }} />
                  </div>
                </div>
                <span className="font-black tabular-nums text-right">{b}</span>
              </div>
            );
          })}
        </div>

        {/* Ball status */}
        <div className="flex items-center gap-2 px-3 py-2 rounded-xl bg-black/30 border border-white/10 text-xs backdrop-blur-[2px]">
          <CircleDot className="w-4 h-4 text-[#F5B700] shrink-0" />
          <span className="truncate">{ballStatus}</span>
        </div>

        {/* Detected classes */}
        <div className="space-y-2">
          <div className="text-[10px] font-bold uppercase tracking-wider text-white/50">Detected in frame</div>
          <div className="grid grid-cols-5 gap-1.5">
            {classTiles.map((c) => (
              <div key={c.name} className="rounded-xl bg-black/30 border border-white/10 py-2 text-center backdrop-blur-[2px]">
                <span className="block text-lg font-black tabular-nums" style={{ color: c.color }}>
                  {c.value}
                </span>
                <span className="text-[9px] text-white/60">{c.name}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
