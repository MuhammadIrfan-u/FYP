'use client';

import React, { useState } from 'react';
import { ChevronDown, Cpu, Download, Film, RefreshCw, RotateCcw, Sliders } from 'lucide-react';

/** Per-class thresholds shown in the settings card (keys match classConfidences). */
const CLASS_META: Array<{ key: string; label: string; color: string; recommended: number }> = [
  { key: 'player', label: 'Player', color: '#2563EB', recommended: 0.25 },
  { key: 'football', label: 'Ball', color: '#D97706', recommended: 0.3 },
  { key: 'football goal', label: 'Goal', color: '#DC2626', recommended: 0.35 },
  { key: 'referee', label: 'Referee', color: '#0891B2', recommended: 0.25 },
  { key: 'assistant_referee', label: 'Assistant', color: '#0891B2', recommended: 0.25 },
];

interface DetectionSettingsPanelProps {
  modelName: string;
  modelStatus: 'checking' | 'ready' | 'offline';
  inferenceLatency: number;
  avgConfidence: string;
  confidenceThreshold: number;
  onConfidenceThresholdChange: (v: number) => void;
  classConfidences: Record<string, number>;
  onClassConfidenceChange: (cls: string, v: number) => void;
  onResetDefaults: () => void;
  onApplyRender: () => void;
  isReannotating: boolean;
  onAnalyzeFull: () => void;
  isBatchAnalyzing: boolean;
  batchProgressMsg: string | null;
  onExport: () => void;
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

export const DetectionSettingsPanel: React.FC<DetectionSettingsPanelProps> = ({
  modelName,
  modelStatus,
  inferenceLatency,
  avgConfidence,
  confidenceThreshold,
  onConfidenceThresholdChange,
  classConfidences,
  onClassConfidenceChange,
  onResetDefaults,
  onApplyRender,
  isReannotating,
  onAnalyzeFull,
  isBatchAnalyzing,
  batchProgressMsg,
  onExport,
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl shadow-2xs overflow-hidden">
      {/* Toggle header */}
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full px-5 py-3.5 flex items-center justify-between cursor-pointer hover:bg-[#F5F2EB] transition-colors"
      >
        <span className="text-xs font-bold uppercase tracking-wider text-[#242424] flex items-center gap-2">
          <Sliders className="w-4 h-4" />
          Detection Settings
        </span>
        <ChevronDown className={`w-4 h-4 text-[#858585] transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {/* Model summary (always visible) */}
      <div className="px-5 pb-4 space-y-3">
        <div className="flex items-center justify-between gap-2 text-[11px]">
          <span className="flex items-center gap-1.5 min-w-0 text-[#404040]">
            <span
              className={`w-2 h-2 rounded-full shrink-0 ${
                modelStatus === 'ready'
                  ? 'bg-[#16A34A]'
                  : modelStatus === 'offline'
                  ? 'bg-[#DC2626]'
                  : 'bg-[#D97706] animate-pulse'
              }`}
            />
            <Cpu className="w-3.5 h-3.5 shrink-0" />
            <span className="font-mono font-semibold truncate">{modelName}</span>
          </span>
          <span className="font-mono text-[#858585] shrink-0">
            {inferenceLatency}ms · {avgConfidence}% mean conf
          </span>
        </div>

        {/* Threshold chips */}
        <div className="flex flex-wrap gap-1.5">
          {CLASS_META.map((c) => (
            <span
              key={c.key}
              className="inline-flex items-center gap-1.5 px-2 py-1 rounded-lg bg-white border border-[#E8E3D8] text-[10px] font-semibold text-[#404040]"
            >
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: c.color }} />
              {c.label}
              <span className="font-mono text-[#242424]">{pct(classConfidences[c.key] ?? c.recommended)}</span>
            </span>
          ))}
        </div>
      </div>

      {open && (
        <div className="px-5 pb-5 space-y-5 border-t border-[#E8E3D8] pt-4">
          {/* Per-class thresholds */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[#858585]">
                Class thresholds
              </span>
              <button
                onClick={onResetDefaults}
                className="flex items-center gap-1 text-[11px] text-[#858585] hover:text-[#242424] font-medium cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>
            {CLASS_META.map((c) => {
              const value = classConfidences[c.key] ?? c.recommended;
              return (
                <div key={c.key} className="grid grid-cols-[5.5rem_1fr_2.75rem] items-center gap-3 text-xs">
                  <span className="flex items-center gap-1.5 font-semibold text-[#242424]">
                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: c.color }} />
                    {c.label}
                  </span>
                  <input
                    type="range"
                    min="0.05"
                    max="0.95"
                    step="0.05"
                    value={value}
                    onChange={(e) => onClassConfidenceChange(c.key, parseFloat(e.target.value))}
                    className="w-full h-1.5 rounded-lg cursor-pointer"
                    style={{ accentColor: c.color }}
                    title={`Recommended: ${pct(c.recommended)}`}
                  />
                  <span className="font-mono font-bold text-right" style={{ color: c.color }}>
                    {pct(value)}
                  </span>
                </div>
              );
            })}
          </div>

          {/* Global threshold (live player) */}
          <div className="space-y-1.5 pt-4 border-t border-[#E8E3D8]">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[#858585]">
                Live player threshold
              </span>
              <span className="font-mono font-bold text-[#262626]">{confidenceThreshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              value={confidenceThreshold}
              onChange={(e) => onConfidenceThresholdChange(parseFloat(e.target.value))}
              className="w-full accent-[#262626] h-1.5 rounded-lg cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-[#858585] font-mono">
              <span>More detections</span>
              <span>Fewer, surer</span>
            </div>
          </div>

          {/* Actions */}
          <div className="pt-4 border-t border-[#E8E3D8] space-y-2">
            <button
              onClick={onApplyRender}
              disabled={isReannotating}
              className="w-full py-2.5 px-3 rounded-xl bg-[#262626] hover:bg-[#171717] disabled:opacity-50 text-white text-xs font-bold transition-all flex items-center justify-center gap-2 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isReannotating ? 'animate-spin' : ''}`} />
              {isReannotating ? 'Rendering 5s Subvideos...' : 'Apply & Render 5s Subvideos'}
            </button>
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={onAnalyzeFull}
                disabled={isBatchAnalyzing}
                className="py-2 px-3 rounded-xl bg-white hover:bg-[#EEEBE3] border border-[#E8E3D8] disabled:opacity-50 text-[#404040] text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
              >
                {isBatchAnalyzing ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Film className="w-3.5 h-3.5" />}
                {isBatchAnalyzing ? 'Analyzing…' : 'Analyze Full Video'}
              </button>
              <button
                onClick={onExport}
                className="py-2 px-3 rounded-xl bg-white hover:bg-[#EEEBE3] border border-[#E8E3D8] text-[#404040] text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Export JSON
              </button>
            </div>
            {batchProgressMsg && (
              <div className="p-2 rounded-lg bg-[#EEEBE3] text-[11px] text-[#404040] font-mono text-center">
                {batchProgressMsg}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
