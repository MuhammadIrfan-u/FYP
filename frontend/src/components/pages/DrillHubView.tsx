'use client';

import React, { useState } from 'react';
import { ArrowRight, ChevronDown, Dumbbell } from 'lucide-react';
import { useFootball } from '@/context/FootballContext';
import { DrillGuideBody } from '@/components/common/DrillHowTo';
import { DRILLS, DRILL_GROUPS, type DrillGroup } from '@/lib/drillCatalog';

/** Menu of the drills in one group, each with its "how to use" and a Start button. */
export const DrillHubView: React.FC<{ group: DrillGroup }> = ({ group }) => {
  const { setActivePage } = useFootball();
  const info = DRILL_GROUPS[group];
  const drills = DRILLS.filter((d) => d.group === group);
  const [open, setOpen] = useState<string | null>(null);
  const other: DrillGroup = group === 'passing' ? 'cone' : 'passing';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-[#262626] text-white">
            <Dumbbell className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-extrabold text-[#242424]">{info.title}</h2>
            <p className="text-xs text-[#858585] max-w-2xl">{info.intro}</p>
          </div>
        </div>
        <button
          onClick={() => setActivePage(DRILL_GROUPS[other].page)}
          className="text-[11px] font-semibold px-3 py-1.5 rounded-lg border border-[#D9D3C5] hover:bg-[#EEEBE3]"
        >
          {DRILL_GROUPS[other].title} →
        </button>
      </div>

      <div className="rounded-2xl border border-[#E8E3D8] bg-white p-5">
        <div className="text-sm font-extrabold text-[#242424] mb-2">How it works</div>
        <ol className="list-decimal pl-5 space-y-1 text-[13px] leading-relaxed text-[#404040]">
          <li>Pick a drill below and read its “How to do it” and “How to film it”.</li>
          <li>Do the drill and record it with a phone that does not move.</li>
          <li>Open the drill, upload the video and press start.</li>
          <li>You get an annotated video, a report with a rating, heatmaps and CSV/JSON logs.</li>
          <li>Running the same video again loads the saved result instantly.</li>
        </ol>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-4 grid-flow-row-dense">
        {drills.map((d) => {
          const Icon = d.icon;
          const isOpen = open === d.page;
          return (
            <div
              key={d.page}
              className={`bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-5 shadow-2xs flex flex-col gap-3 ${
                isOpen ? 'lg:col-span-2 xl:col-span-3' : ''
              }`}
            >
              <div className="flex items-start gap-3">
                <div className="p-2 rounded-xl bg-white border border-[#E8E3D8]">
                  <Icon className="w-5 h-5 text-[#242424]" />
                </div>
                <div className="flex-1">
                  <div className="flex items-center gap-2">
                    <h3 className="text-sm font-extrabold text-[#242424]">{d.title}</h3>
                    <span className="text-[9px] font-bold px-1.5 py-0.5 rounded bg-[#EEEBE3] text-[#404040] border border-[#D9D3C5]">
                      {d.badge}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#555555] mt-0.5">{d.summary}</p>
                </div>
              </div>

              <button
                onClick={() => setOpen(isOpen ? null : d.page)}
                className="flex items-center justify-between text-sm font-bold text-[#242424] px-4 py-3 rounded-xl bg-white border border-[#E8E3D8] hover:border-[#262626]"
              >
                How to use
                <ChevronDown className={`w-4 h-4 transition-transform ${isOpen ? 'rotate-180' : ''}`} />
              </button>
              {isOpen && (
                <div className="bg-white border border-[#E8E3D8] rounded-xl p-5">
                  <DrillGuideBody page={d.page} />
                </div>
              )}

              <button
                onClick={() => setActivePage(d.page)}
                className="mt-auto flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-[#262626] text-white text-xs font-semibold"
              >
                Open drill <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
};
