'use client';

import React, { useState } from 'react';
import { ChevronDown, ChevronLeft, Info } from 'lucide-react';
import { useFootball } from '@/context/FootballContext';
import { DRILL_GROUPS, drillByPage } from '@/lib/drillCatalog';
import { DrillDiagram } from '@/components/common/DrillDiagram';
import type { PageId } from '@/types/football';

const List: React.FC<{ title: string; items: string[]; ordered?: boolean }> = ({
  title,
  items,
  ordered,
}) => {
  const Tag = ordered ? 'ol' : 'ul';
  return (
    <div>
      <div className="text-sm font-extrabold text-[#242424] mb-1.5">{title}</div>
      <Tag
        className={`${ordered ? 'list-decimal marker:font-bold marker:text-[#242424]' : 'list-disc'} pl-5 space-y-1.5 text-[13px] leading-relaxed text-[#404040]`}
      >
        {items.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </Tag>
    </div>
  );
};

/** The full "how to use" for one drill (used on the hub cards and drill pages). */
export const DrillGuideBody: React.FC<{ page: PageId }> = ({ page }) => {
  const d = drillByPage(page);
  if (!d) return null;
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 xl:grid-cols-5 gap-5 items-start">
        <div className="xl:col-span-3">
          <DrillDiagram page={page} />
          <p className="text-xs text-[#858585] mt-2">
            Numbers in the picture match the steps under “How to do it”. Yellow = you run, white =
            the ball, dashed = the return / a miss.
          </p>
        </div>
        <div className="xl:col-span-2 rounded-xl bg-[#FAF8F4] border border-[#E8E3D8] p-4">
          <List title="How to do it" items={d.setup} ordered />
        </div>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <List title="You need" items={d.equipment} />
        <List title="How to film it" items={d.filming} />
        <List title="What you get" items={d.measures} />
      </div>
    </div>
  );
};

/** Back link + collapsible "How to use" box at the top of a drill page. */
export const DrillHowTo: React.FC<{ page: PageId; defaultOpen?: boolean }> = ({
  page,
  defaultOpen = true,
}) => {
  const { setActivePage } = useFootball();
  const [open, setOpen] = useState(defaultOpen);
  const d = drillByPage(page);
  if (!d) return null;
  const group = DRILL_GROUPS[d.group];
  return (
    <div className="space-y-2">
      <button
        onClick={() => setActivePage(group.page)}
        className="flex items-center gap-1 text-[11px] font-semibold text-[#858585] hover:text-[#242424]"
      >
        <ChevronLeft className="w-3.5 h-3.5" /> All {group.title.toLowerCase()}
      </button>
      <div className="rounded-2xl border border-[#E8E3D8] bg-white">
        <button
          onClick={() => setOpen((o) => !o)}
          className="w-full flex items-center justify-between px-5 py-4 text-base font-extrabold text-[#242424]"
        >
          <span className="flex items-center gap-2">
            <Info className="w-5 h-5" /> How to use this drill
          </span>
          <ChevronDown className={`w-5 h-5 transition-transform ${open ? 'rotate-180' : ''}`} />
        </button>
        {open && (
          <div className="px-5 pb-5">
            <DrillGuideBody page={page} />
          </div>
        )}
      </div>
    </div>
  );
};
