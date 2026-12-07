'use client';

import React from 'react';
import { Sparkles } from 'lucide-react';
import type { DrillCoachFeedback, DrillCoachTimelineEntry } from '@/types/football';

/**
 * RAG coaching feedback for the passing drills (backend/Rag_Passes_Drill/drill_coach.py):
 * 2-Player Passing, 3-Player Triangle and Wall Passing.
 */

/** Whole-drill sentence plus one cue per player (none for the one-player wall drill). */
export const CoachFeedbackPanel: React.FC<{ feedback: DrillCoachFeedback }> = ({ feedback }) => {
  const players = Object.entries(feedback.players);
  return (
    <div className="bg-[#F0FDF4] border border-[#BBF7D0] rounded-2xl p-5 shadow-2xs space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-bold text-[#14532D]">
          <Sparkles className="w-4 h-4" /> Coach feedback
        </div>
        {feedback.label && (
          <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-white border border-[#BBF7D0] text-[#166534]">
            Focus: {feedback.label}
          </span>
        )}
      </div>

      <p className="text-sm font-semibold text-[#14532D]">{feedback.feedback}</p>

      {players.length > 0 && (
        <div className={`grid grid-cols-1 gap-3 ${players.length >= 3 ? 'sm:grid-cols-3' : 'sm:grid-cols-2'}`}>
          {players.map(([zone, cue]) => (
            <div key={zone} className="px-3 py-2.5 rounded-xl bg-white border border-[#BBF7D0]">
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="text-xs font-bold text-[#242424]">{zone} player</span>
                <span className="text-[10px] font-semibold text-[#166534] text-right">{cue.label}</span>
              </div>
              <p className="text-xs text-[#242424]">{cue.feedback}</p>
              {!cue.grounded && <p className="text-[10px] text-[#858585] mt-1">General tip</p>}
            </div>
          ))}
        </div>
      )}

      {feedback.sources.length > 0 && (
        <p className="text-[10px] text-[#166534]">Based on: {feedback.sources.join(' · ')}</p>
      )}
      {!feedback.grounded && feedback.focus && (
        <p className="text-[10px] text-[#858585]">
          General coaching tips: the knowledge base or the AI model was not available for this run.
        </p>
      )}
    </div>
  );
};

/** Colour per timeline weakness emitted by drill_coach.py. */
const CUE_STYLE: Record<string, { bar: string; chip: string; text: string }> = {
  control: { bar: '#DC2626', chip: '#FEE2E2', text: '#991B1B' },
  accuracy: { bar: '#E11D48', chip: '#FFE4E6', text: '#9F1239' },
  weight: { bar: '#EA580C', chip: '#FFEDD5', text: '#9A3412' },
  release: { bar: '#7C3AED', chip: '#EDE9FE', text: '#5B21B6' },
  tempo: { bar: '#F59E0B', chip: '#FEF3C7', text: '#92400E' },
  progress: { bar: '#16A34A', chip: '#DCFCE7', text: '#166534' },
  idle: { bar: '#9CA3AF', chip: '#F3F4F6', text: '#4B5563' },
};
const cueStyle = (code: string) => CUE_STYLE[code] ?? CUE_STYLE.idle;

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

/** Coaching cue every few seconds, following the video as it plays. */
export const CoachTimeline: React.FC<{
  timeline: DrillCoachTimelineEntry[];
  windowSec: number;
  playTime: number;
  onSeek: (sec: number) => void;
  /** What one counted event is called: "pass" (passing drills) or "rep" (wall drill). */
  unit?: string;
}> = ({ timeline, windowSec, playTime, onSeek, unit = 'pass' }) => {
  const last = timeline[timeline.length - 1];
  const active =
    timeline.find((e) => playTime >= e.start_sec && playTime < e.end_sec) ??
    (last && playTime >= last.end_sec ? last : timeline[0]);
  const legend = [...new Map(timeline.map((e) => [e.weakness, e.label])).entries()];
  const st = cueStyle(active.weakness);
  const plural = unit.endsWith('s') ? `${unit}es` : `${unit}s`;

  return (
    <div className="mt-3 space-y-2">
      <div className="flex items-center justify-between text-[11px]">
        <span className="font-semibold text-[#242424]">
          Coaching timeline
          <span className="ml-1.5 font-normal text-[#858585]">one cue every {windowSec}s</span>
        </span>
        <span className="flex flex-wrap gap-x-2.5 gap-y-1 justify-end">
          {legend.map(([code, name]) => (
            <span key={code} className="flex items-center gap-1 text-[#555555]">
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: cueStyle(code).bar }} />
              {name}
            </span>
          ))}
        </span>
      </div>

      <div className="flex h-3 w-full gap-[1px] rounded-full overflow-hidden">
        {timeline.map((e) => (
          <button
            key={e.start_sec}
            type="button"
            title={`${mmss(e.start_sec)}–${mmss(e.end_sec)} · ${e.label}`}
            onClick={() => onSeek(e.start_sec)}
            className="transition-opacity hover:opacity-100"
            style={{
              flexGrow: Math.max(0.1, e.end_sec - e.start_sec),
              backgroundColor: cueStyle(e.weakness).bar,
              opacity: active.start_sec === e.start_sec ? 1 : 0.4,
            }}
          />
        ))}
      </div>

      <div className="flex items-start gap-2.5 p-3 rounded-xl" style={{ backgroundColor: st.chip }}>
        <Sparkles className="w-4 h-4 shrink-0 mt-0.5" style={{ color: st.bar }} />
        <div className="min-w-0">
          <div className="text-[10px] font-semibold uppercase tracking-wide" style={{ color: st.text }}>
            {mmss(active.start_sec)}–{mmss(active.end_sec)} · {active.label}
            {active.passes > 0 && ` · ${active.passes} ${active.passes === 1 ? unit : plural}`}
          </div>
          <p className="text-sm font-semibold" style={{ color: st.text }}>
            {active.feedback}
          </p>
          {!active.grounded && active.weakness !== 'idle' && (
            <p className="text-[10px] text-[#858585] mt-0.5">General tip</p>
          )}
        </div>
      </div>
    </div>
  );
};
