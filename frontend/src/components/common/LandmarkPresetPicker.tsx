'use client';

import React, { useEffect, useState } from 'react';
import { FolderOpen } from 'lucide-react';
import type { CalibrationPreset } from '@/types/football';
import { listCalibrationPresets } from '@/lib/yoloApi';

/** "Load landmarks from…": reuse the landmarks saved for another video. */
export const LandmarkPresetPicker: React.FC<{
  kind: 'homography' | 'goals';
  /** The video being edited (left out of the list). */
  currentVideo: string;
  onPick: (videoFilename: string) => void;
  disabled?: boolean;
}> = ({ kind, currentVideo, onPick, disabled }) => {
  const [presets, setPresets] = useState<CalibrationPreset[]>([]);

  useEffect(() => {
    let alive = true;
    listCalibrationPresets(kind).then((p) => {
      if (alive) setPresets(p.filter((x) => x.video_filename !== currentVideo));
    });
    return () => {
      alive = false;
    };
  }, [kind, currentVideo]);

  if (!presets.length) return null;
  const noun = kind === 'homography' ? 'landmarks' : 'goals';

  return (
    <label className="flex items-center gap-1.5 text-xs text-[#555555]">
      <FolderOpen className="w-3.5 h-3.5" />
      <select
        disabled={disabled}
        value=""
        onChange={(e) => e.target.value && onPick(e.target.value)}
        className="max-w-[240px] px-2 py-1 rounded-lg bg-white border border-[#E8E3D8] text-xs disabled:opacity-50 cursor-pointer"
        title={`Reuse the ${noun} saved for another video (scaled to this frame)`}
      >
        <option value="">Load saved {noun} from…</option>
        {presets.map((p) => (
          <option key={p.video_filename} value={p.video_filename}>
            {p.video_filename} · {p.count} {kind === 'homography' ? 'pts' : 'goal(s)'}
            {p.image_width ? ` · ${p.image_width}×${p.image_height}` : ''}
          </option>
        ))}
      </select>
    </label>
  );
};
