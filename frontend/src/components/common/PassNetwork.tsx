'use client';

import React, { useMemo, useState } from 'react';
import { Share2 } from 'lucide-react';
import type { PassNetworkPlayer } from '@/types/football';

interface PassNetworkProps {
  edges: { from: number; to: number; count: number }[];
  nodes: PassNetworkPlayer[];
  pitch: { length: number; width: number };
  color: (team: number) => string;
  teamName: (team: number) => string;
}

/** Pitch outline in metres (same layout as the 2D view). */
export const PitchLines: React.FC<{ L: number; W: number }> = ({ L, W }) => {
  const box = (x: number, w: number, h: number) => (
    <rect x={x} y={(W - h) / 2} width={w} height={h} />
  );
  return (
    <g fill="none" stroke="rgba(255,255,255,0.75)" strokeWidth={0.3}>
      <rect x={0} y={0} width={L} height={W} />
      <line x1={L / 2} y1={0} x2={L / 2} y2={W} />
      <circle cx={L / 2} cy={W / 2} r={9.15} />
      {box(0, 16.5, 40.3)}
      {box(L - 16.5, 16.5, 40.3)}
      {box(0, 5.5, 18.3)}
      {box(L - 5.5, 5.5, 18.3)}
    </g>
  );
};

/**
 * Who passes to whom: each player at their average position, an arrow per
 * passing pair whose thickness grows with how often that pass happened.
 */
export const PassNetwork: React.FC<PassNetworkProps> = ({
  edges,
  nodes,
  pitch,
  color,
  teamName,
}) => {
  const [team, setTeam] = useState<1 | 2>(1);
  const [minPasses, setMinPasses] = useState(1);
  const { length: L, width: W } = pitch;

  const view = useMemo(() => {
    const byId = new Map(nodes.filter((n) => n.team === team).map((n) => [n.id, n]));
    const links = edges.filter(
      (e) => e.count >= minPasses && byId.has(e.from) && byId.has(e.to) && e.from !== e.to
    );
    const used = new Set(links.flatMap((e) => [e.from, e.to]));
    const shown = [...byId.values()].filter((n) => used.has(n.id));
    const maxCount = Math.max(1, ...links.map((e) => e.count));
    const maxTouches = Math.max(1, ...shown.map((n) => n.passes + n.received));
    return { byId, links, shown, maxCount, maxTouches };
  }, [edges, nodes, team, minPasses]);

  const teamColor = color(team);
  const top = [...view.links].sort((a, b) => b.count - a.count).slice(0, 5);
  const nodeR = (n: PassNetworkPlayer) => 1.4 + 1.8 * Math.sqrt((n.passes + n.received) / view.maxTouches);

  return (
    <div className="p-4 rounded-2xl bg-white border border-[#E8E3D8] space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-[#242424]">
          <Share2 className="w-3.5 h-3.5" /> Pass network
        </div>
        <div className="flex items-center gap-2">
          {([1, 2] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTeam(t)}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${
                team === t ? 'text-white border-transparent' : 'border-[#E8E3D8] text-[#555555]'
              }`}
              style={team === t ? { background: color(t) } : undefined}
            >
              {teamName(t)}
            </button>
          ))}
          <label className="text-[11px] text-[#858585] flex items-center gap-1">
            min passes
            <input
              type="number"
              min={1}
              max={20}
              value={minPasses}
              onChange={(e) => setMinPasses(Math.max(1, Number(e.target.value) || 1))}
              className="w-12 px-1.5 py-0.5 rounded-md border border-[#E8E3D8] text-[#242424]"
            />
          </label>
        </div>
      </div>

      {view.links.length === 0 ? (
        <p className="text-xs text-[#858585]">
          No completed passes between tracked players of this team yet
          {minPasses > 1 ? ` with ${minPasses}+ passes` : ''}.
        </p>
      ) : (
        <>
          <svg viewBox={`-2 -2 ${L + 4} ${W + 4}`} className="w-full rounded-xl bg-[#1F5F2E]">
            <defs>
              <marker
                id={`pn-arrow-${team}`}
                viewBox="0 0 10 10"
                refX={9}
                refY={5}
                markerWidth={4}
                markerHeight={4}
                orient="auto-start-reverse"
              >
                <path d="M0,0 L10,5 L0,10 z" fill={teamColor} />
              </marker>
            </defs>
            <PitchLines L={L} W={W} />
            {view.links.map((e) => {
              const a = view.byId.get(e.from)!;
              const b = view.byId.get(e.to)!;
              const dx = b.x - a.x;
              const dy = b.y - a.y;
              const d = Math.hypot(dx, dy) || 1;
              const ux = dx / d;
              const uy = dy / d;
              // Shift sideways so A→B and B→A are two separate arrows.
              const off = 0.9;
              const ox = -uy * off;
              const oy = ux * off;
              const ra = nodeR(a) + 0.3;
              const rb = nodeR(b) + 0.6;
              const w = 0.25 + 1.6 * (e.count / view.maxCount);
              return (
                <line
                  key={`${e.from}-${e.to}`}
                  x1={a.x + ux * ra + ox}
                  y1={a.y + uy * ra + oy}
                  x2={b.x - ux * rb + ox}
                  y2={b.y - uy * rb + oy}
                  stroke={teamColor}
                  strokeOpacity={0.35 + 0.6 * (e.count / view.maxCount)}
                  strokeWidth={w}
                  strokeLinecap="round"
                  markerEnd={`url(#pn-arrow-${team})`}
                >
                  <title>{`#${e.from} → #${e.to}: ${e.count} pass${e.count === 1 ? '' : 'es'}`}</title>
                </line>
              );
            })}
            {view.shown.map((n) => (
              <g key={n.id}>
                <circle cx={n.x} cy={n.y} r={nodeR(n)} fill={teamColor} stroke="#fff" strokeWidth={0.35}>
                  <title>{`#${n.id}: ${n.passes} passes, ${n.received} received`}</title>
                </circle>
                <text
                  x={n.x}
                  y={n.y + 0.9}
                  textAnchor="middle"
                  fontSize={2.4}
                  fontWeight={700}
                  fill="#fff"
                  style={{ pointerEvents: 'none' }}
                >
                  {n.id}
                </text>
              </g>
            ))}
          </svg>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-[11px] text-[#555555]">
            <p>
              Circles: players at their average position (bigger = more involved). Arrows: passes
              between them (thicker = more often). Numbers are tracking IDs.
            </p>
            <div>
              <div className="font-semibold text-[#242424] mb-1">Most frequent passes</div>
              {top.map((e) => (
                <div key={`${e.from}-${e.to}`} className="flex justify-between">
                  <span>
                    #{e.from} → #{e.to}
                  </span>
                  <span className="font-bold text-[#242424]">{e.count}</span>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
