'use client';

import React, { useState } from 'react';
import type { PageId } from '@/types/football';

/*
 * Top-down illustrations of each drill: grass, players, cone, ball paths with
 * numbered steps that match the "How to do it" list, and where to put the
 * camera. If an image exists at /drills/<page>.png (e.g. an AI-generated
 * picture), it is shown instead.
 */

const W = 320;
const H = 180;
const C = {
  grass: '#2F7D3B',
  stripe: '#2A7135',
  line: 'rgba(255,255,255,0.55)',
  a: '#2563EB',
  b: '#DC2626',
  c: '#F59E0B',
  cone: '#F97316',
  path: '#FFFFFF',
  run: '#FDE047',
};

const Defs: React.FC = () => (
  <defs>
    <marker id="dd-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill={C.path} />
    </marker>
    <marker id="dd-arrow-run" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill={C.run} />
    </marker>
  </defs>
);

const Grass: React.FC = () => (
  <>
    <rect width={W} height={H} rx={14} fill={C.grass} />
    {[0, 1, 2, 3, 4].map((i) => (
      <rect key={i} x={i * 64} y={0} width={32} height={H} fill={C.stripe} opacity={0.5} />
    ))}
  </>
);

const Player: React.FC<{ x: number; y: number; color: string; label: string }> = ({ x, y, color, label }) => (
  <g>
    <ellipse cx={x} cy={y + 13} rx={9} ry={3} fill="rgba(0,0,0,0.25)" />
    <circle cx={x} cy={y} r={11} fill={color} stroke="white" strokeWidth={2} />
    <text x={x} y={y + 4} fontSize={11} fontWeight={800} textAnchor="middle" fill="white">
      {label}
    </text>
  </g>
);

const ConeShape: React.FC<{ x: number; y: number }> = ({ x, y }) => (
  <g>
    <ellipse cx={x} cy={y + 9} rx={11} ry={3.5} fill="rgba(0,0,0,0.25)" />
    <path d={`M${x - 9},${y + 8} L${x},${y - 12} L${x + 9},${y + 8} z`} fill={C.cone} stroke="white" strokeWidth={1.5} />
    <rect x={x - 6} y={y - 2} width={12} height={3} fill="white" opacity={0.8} />
  </g>
);

const Ball: React.FC<{ x: number; y: number }> = ({ x, y }) => (
  <g>
    <circle cx={x} cy={y} r={4.5} fill="white" stroke="#111" strokeWidth={1} />
    <circle cx={x} cy={y} r={1.6} fill="#111" />
  </g>
);

const Step: React.FC<{ x: number; y: number; n: number }> = ({ x, y, n }) => (
  <g>
    <circle cx={x} cy={y} r={8} fill="#111" stroke="white" strokeWidth={1.5} />
    <text x={x} y={y + 3.5} fontSize={10} fontWeight={800} textAnchor="middle" fill="white">
      {n}
    </text>
  </g>
);

const Arrow: React.FC<{ d: string; run?: boolean; dashed?: boolean }> = ({ d, run, dashed }) => (
  <path
    d={d}
    fill="none"
    stroke={run ? C.run : C.path}
    strokeWidth={2.2}
    strokeDasharray={dashed ? '5 4' : undefined}
    strokeLinecap="round"
    markerEnd={`url(#${run ? 'dd-arrow-run' : 'dd-arrow'})`}
  />
);

/** Phone on a tripod at the bottom edge: where to film from. */
const Camera: React.FC<{ x: number; y?: number }> = ({ x, y = H - 14 }) => (
  <g>
    <path d={`M${x},${y - 6} L${x - 46},${y - 70} M${x},${y - 6} L${x + 46},${y - 70}`} stroke="rgba(255,255,255,0.35)" strokeWidth={1} strokeDasharray="3 3" />
    <rect x={x - 12} y={y - 7} width={24} height={14} rx={3} fill="#111" stroke="white" strokeWidth={1.2} />
    <circle cx={x} cy={y} r={3.5} fill="#60A5FA" />
    <text x={x + 18} y={y + 4} fontSize={9} fill="white" fontWeight={700}>
      camera
    </text>
  </g>
);

const Note: React.FC<{ x: number; y: number; children: React.ReactNode; anchor?: 'start' | 'middle' | 'end' }> = ({
  x,
  y,
  children,
  anchor = 'middle',
}) => (
  <text x={x} y={y} fontSize={9} fill="white" fontWeight={600} textAnchor={anchor} opacity={0.9}>
    {children}
  </text>
);

const DIAGRAMS: Partial<Record<PageId, React.ReactNode>> = {
  drill_two_player: (
    <>
      <Player x={50} y={70} color={C.a} label="L" />
      <Player x={270} y={70} color={C.b} label="R" />
      <Arrow d="M66,62 Q160,40 252,62" />
      <Arrow d="M254,80 Q160,100 68,80" dashed />
      <Ball x={110} y={51} />
      <Step x={160} y={36} n={2} />
      <Step x={160} y={106} n={2} />
      <Note x={160} y={20}>5–15 m apart, pass along the ground</Note>
      <Step x={30} y={100} n={1} />
      <Note x={50} y={124}>LEFT</Note>
      <Note x={270} y={124}>RIGHT</Note>
      <Camera x={160} />
    </>
  ),
  drill_triangle: (
    <>
      <Player x={160} y={34} color={C.c} label="F" />
      <Player x={60} y={112} color={C.a} label="L" />
      <Player x={260} y={112} color={C.b} label="R" />
      <Arrow d="M72,100 L148,44" />
      <Arrow d="M172,44 L248,100" />
      <Arrow d="M244,112 L78,112" dashed />
      <Ball x={110} y={72} />
      <Step x={98} y={64} n={2} />
      <Step x={222} y={64} n={2} />
      <Note x={160} y={14}>middle player stands further away</Note>
      <Step x={30} y={140} n={1} />
      <Camera x={160} />
    </>
  ),
  drill_wall: (
    <>
      <rect x={W - 26} y={10} width={16} height={H - 50} fill="#9CA3AF" stroke="white" strokeWidth={1.5} />
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <line key={i} x1={W - 26} x2={W - 10} y1={28 + i * 20} y2={28 + i * 20} stroke="#6B7280" />
      ))}
      <Note x={W - 18} y={H - 28}>wall</Note>
      <Player x={90} y={70} color={C.a} label="P" />
      <Arrow d="M106,62 L286,52" />
      <Arrow d="M286,80 L108,80" dashed />
      <Ball x={180} y={57} />
      <Step x={200} y={40} n={2} />
      <Step x={200} y={96} n={2} />
      <Step x={60} y={100} n={1} />
      <Note x={190} y={120}>2–6 m from the wall</Note>
      <Camera x={150} />
    </>
  ),
  drill_cone_circuit: (
    <>
      <Player x={48} y={82} color={C.a} label="P" />
      <circle cx={48} cy={82} r={19} fill="none" stroke="white" strokeDasharray="3 3" opacity={0.7} />
      <Note x={48} y={118}>start spot</Note>
      <ConeShape x={262} y={80} />
      <Arrow d="M70,72 L244,72" run />
      <path d="M248,74 q12,8 0,16" fill="none" stroke={C.run} strokeWidth={2.2} />
      <Arrow d="M244,92 L70,92" run />
      <Step x={22} y={56} n={2} />
      <Step x={150} y={58} n={3} />
      <Step x={150} y={108} n={4} />
      <Step x={262} y={118} n={1} />
      <Step x={292} y={60} n={5} />
      <Note x={160} y={20}>5–10 m · to the cone and back · ×8</Note>
      <Camera x={150} />
    </>
  ),
  drill_cone_shuttle: (
    <>
      <Player x={44} y={82} color={C.a} label="P" />
      <Note x={44} y={118}>start</Note>
      <ConeShape x={270} y={80} />
      <Arrow d="M64,72 L254,72" run />
      <path d="M256,74 q14,8 0,16" fill="none" stroke={C.run} strokeWidth={2.2} />
      <Arrow d="M252,92 L66,92" run />
      <Ball x={110} y={72} />
      <Step x={160} y={60} n={3} />
      <Step x={294} y={82} n={3} />
      <Step x={160} y={106} n={3} />
      <Step x={20} y={56} n={2} />
      <Step x={270} y={118} n={1} />
      <Note x={160} y={20}>10–20 m · sprint, turn, sprint back · ×8</Note>
      <Camera x={150} />
    </>
  ),
  drill_cone_target: (
    <>
      <Player x={50} y={84} color={C.a} label="P" />
      <ConeShape x={262} y={80} />
      <Arrow d="M66,82 L248,82" />
      <Arrow d="M66,78 L250,50" dashed />
      <Ball x={140} y={82} />
      <Note x={276} y={46} anchor="start">miss</Note>
      <Note x={276} y={102} anchor="start">hit</Note>
      <Step x={160} y={98} n={2} />
      <Step x={262} y={118} n={1} />
      <Step x={200} y={130} n={3} />
      <Note x={200} y={148}>fetch the ball, go back, repeat</Note>
      <Note x={160} y={20}>5–15 m · pass along the ground at the cone</Note>
      <Camera x={100} />
    </>
  ),
};

export const hasDrillDiagram = (page: PageId) => page in DIAGRAMS;

export const DrillDiagram: React.FC<{ page: PageId; className?: string }> = ({ page, className }) => {
  const [imgFailed, setImgFailed] = useState(false);
  const drawing = DIAGRAMS[page];
  if (!imgFailed) {
    // Your own picture (e.g. AI-generated) at public/drills/<page>.png wins.
    return (
      // eslint-disable-next-line @next/next/no-img-element
      <img
        src={`/drills/${page}.png`}
        alt="How to do this drill"
        className={`w-full rounded-xl border border-[#E8E3D8] ${className ?? ''}`}
        onError={() => setImgFailed(true)}
      />
    );
  }
  if (!drawing) return null;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className={`w-full rounded-xl ${className ?? ''}`} role="img" aria-label="Drill diagram">
      <Defs />
      <Grass />
      <rect x={6} y={6} width={W - 12} height={H - 12} rx={10} fill="none" stroke={C.line} />
      {drawing}
    </svg>
  );
};
