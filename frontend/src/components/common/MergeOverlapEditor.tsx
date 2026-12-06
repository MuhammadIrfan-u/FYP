'use client';

import React, { useEffect, useRef, useState } from 'react';
import { Move, RotateCcw } from 'lucide-react';
import { videoFrameUrl } from '@/lib/yoloApi';

/** How Camera 2 sits on Camera 1 in the merged video. */
export interface MergeOverlap {
  /** Fraction of Camera 2's width that covers Camera 1 (0 = plain side by side). */
  overlapRatio: number;
  /** Camera 2's vertical shift as a fraction of the height (+ = down). */
  offsetYRatio: number;
}

interface Props {
  filenameA: string;
  filenameB: string;
  /** Sync points: the frames shown are the first frame of the merge. */
  timeA: number;
  timeB: number;
  value: MergeOverlap;
  onChange: (v: MergeOverlap) => void;
  disabled?: boolean;
}

const MAX_OVERLAP = 0.9;
const MAX_OFFSET_Y = 0.5;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/**
 * Drag Camera 2 over Camera 1 until the shared part of the pitch lines up.
 * The overlap is kept once in the merged video, with the seam in its middle.
 */
export const MergeOverlapEditor: React.FC<Props> = ({
  filenameA,
  filenameB,
  timeA,
  timeB,
  value,
  onChange,
  disabled,
}) => {
  const boxRef = useRef<HTMLDivElement>(null);
  const [boxW, setBoxW] = useState(800);
  const [sizeA, setSizeA] = useState<{ w: number; h: number } | null>(null);
  const [sizeB, setSizeB] = useState<{ w: number; h: number } | null>(null);
  const [opacity, setOpacity] = useState(0.55);
  const drag = useRef<{ x: number; y: number; start: MergeOverlap } | null>(null);

  useEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBoxW(el.clientWidth));
    ro.observe(el);
    setBoxW(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  // Both panes at one display height; sized so plain side by side fills the box.
  const aspectA = sizeA ? sizeA.w / sizeA.h : 16 / 9;
  const aspectB = sizeB ? sizeB.w / sizeB.h : 16 / 9;
  const H = boxW / (aspectA + aspectB);
  const wA = H * aspectA;
  const wB = H * aspectB;
  const leftB = wA - value.overlapRatio * wB;
  const topB = value.offsetYRatio * H;
  const seamX = wA - (value.overlapRatio * wB) / 2;
  const mergedW = wA + wB * (1 - value.overlapRatio);

  const onPointerDown = (e: React.PointerEvent) => {
    if (disabled) return;
    e.preventDefault();
    (e.target as Element).setPointerCapture?.(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, start: value };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    onChange({
      overlapRatio: clamp(d.start.overlapRatio - (e.clientX - d.x) / wB, 0, MAX_OVERLAP),
      offsetYRatio: clamp(d.start.offsetYRatio + (e.clientY - d.y) / H, -MAX_OFFSET_Y, MAX_OFFSET_Y),
    });
  };
  const endDrag = () => {
    drag.current = null;
  };

  const nudge = (dOverlap: number, dY: number) =>
    onChange({
      overlapRatio: clamp(value.overlapRatio + dOverlap, 0, MAX_OVERLAP),
      offsetYRatio: clamp(value.offsetYRatio + dY, -MAX_OFFSET_Y, MAX_OFFSET_Y),
    });

  // Pixel numbers in Camera 2's own resolution, for a readable readout.
  const overlapPx = sizeB ? Math.round(value.overlapRatio * sizeB.w) : null;
  const outW = sizeA && sizeB ? Math.round(sizeA.w + sizeB.w * (1 - value.overlapRatio)) : null;

  return (
    <div className="space-y-3">
      <div
        ref={boxRef}
        className="relative w-full bg-[#1A1A1A] rounded-xl overflow-hidden select-none"
        style={{ height: Math.max(120, H * (1 + Math.abs(value.offsetYRatio))) }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={videoFrameUrl(filenameA, timeA)}
          alt="Camera 1 frame at the sync point"
          draggable={false}
          onLoad={(e) => setSizeA({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
          className="absolute"
          style={{ left: 0, top: Math.max(0, -topB), width: wA, height: H }}
        />
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={videoFrameUrl(filenameB, timeB)}
          alt="Camera 2 frame at the sync point — drag to overlap"
          draggable={false}
          onLoad={(e) => setSizeB({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className={`absolute touch-none outline outline-2 outline-[#22D3EE] ${
            disabled ? 'cursor-not-allowed' : 'cursor-grab active:cursor-grabbing'
          }`}
          style={{
            left: leftB,
            top: Math.max(0, topB),
            width: wB,
            height: H,
            opacity,
          }}
        />
        {value.overlapRatio > 0 && (
          <div
            className="absolute top-0 bottom-0 border-l-2 border-dashed border-[#FACC15] pointer-events-none"
            style={{ left: seamX }}
            title="Seam: Camera 1 left of it, Camera 2 right of it"
          />
        )}
        {/* Merged frame outline */}
        <div
          className="absolute top-0 bottom-0 border-r-2 border-white/40 pointer-events-none"
          style={{ left: 0, width: mergedW }}
        />
        <div className="absolute left-2 top-2 px-2 py-0.5 rounded bg-black/70 text-white text-[10px] font-bold pointer-events-none">
          Camera 1
        </div>
        <div
          className="absolute top-2 px-2 py-0.5 rounded bg-[#0891B2]/90 text-white text-[10px] font-bold pointer-events-none flex items-center gap-1"
          style={{ left: Math.min(boxW - 110, leftB + 8) }}
        >
          <Move className="w-3 h-3" /> Camera 2 — drag
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-[#555555]">
        <span>
          Overlap <span className="font-mono font-bold text-[#242424]">{(value.overlapRatio * 100).toFixed(1)}%</span>
          {overlapPx != null && <span className="font-mono"> ({overlapPx}px of Camera 2)</span>}
        </span>
        <span>
          Vertical <span className="font-mono font-bold text-[#242424]">{(value.offsetYRatio * 100).toFixed(1)}%</span>
        </span>
        {outW != null && (
          <span>
            Merged width ≈ <span className="font-mono font-bold text-[#242424]">{outW}px</span> (at source height)
          </span>
        )}
        <div className="flex items-center gap-1 ml-auto">
          {[
            ['◀', 0.002, 0],
            ['▶', -0.002, 0],
            ['▲', 0, -0.002],
            ['▼', 0, 0.002],
          ].map(([label, dx, dy]) => (
            <button
              key={label as string}
              disabled={disabled}
              onClick={() => nudge(dx as number, dy as number)}
              className="w-7 h-7 rounded-lg bg-white border border-[#E8E3D8] hover:bg-[#EEEBE3] font-bold disabled:opacity-40 cursor-pointer"
              aria-label={`Nudge Camera 2 ${label}`}
            >
              {label}
            </button>
          ))}
          <button
            disabled={disabled}
            onClick={() => onChange({ overlapRatio: 0, offsetYRatio: 0 })}
            className="px-2 h-7 rounded-lg bg-white border border-[#E8E3D8] hover:bg-[#EEEBE3] flex items-center gap-1 disabled:opacity-40 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" /> Side by side
          </button>
        </div>
        <label className="flex items-center gap-1.5 w-full sm:w-auto">
          Camera 2 transparency
          <input
            type="range"
            min={0.2}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(parseFloat(e.target.value))}
          />
        </label>
      </div>
    </div>
  );
};
