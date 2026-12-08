'use client';

import React, { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  UploadCloud,
  Cpu,
  Clapperboard,
  Target,
  Settings,
  Sparkles,
  ChevronRight,
  ChevronDown,
  Dumbbell,
  ArrowLeftRight as PassIcon,
} from 'lucide-react';
import { DRILLS, DRILL_GROUPS, DRILL_PAGES, type DrillGroup } from '@/lib/drillCatalog';
import { useFootball } from '@/context/FootballContext';
import { PageId } from '@/types/football';

interface NavItem {
  id: PageId;
  label: string;
  icon: React.ElementType;
}

export const Sidebar: React.FC = () => {
  const { activePage, setActivePage, setMobileMenuOpen } = useFootball();

  const navItems: NavItem[] = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'upload', label: 'Upload Video', icon: UploadCloud },
    { id: 'analysis', label: 'Video Analysis', icon: Cpu },
    { id: 'training_plans', label: 'Training Plans', icon: Target },
    { id: 'sync_training', label: 'Sync Training Videos', icon: Clapperboard },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  // Drills sits at 4th place: first three items, then Drills, then the rest.
  const navBeforeDrills = navItems.slice(0, 3);
  const navAfterDrills = navItems.slice(3);

  // Drills menu: "Drills" opens two options (passing / cone); each opens its drill list.
  const inDrills = DRILL_PAGES.includes(activePage);
  const activeGroup: DrillGroup | null = inDrills
    ? (DRILLS.find((d) => d.page === activePage)?.group ??
      (activePage === 'drills_cone' ? 'cone' : 'passing'))
    : null;
  const [drillsOpen, setDrillsOpen] = useState(inDrills);
  useEffect(() => {
    if (inDrills) setDrillsOpen(true);
  }, [inDrills]);

  const handleNavClick = (pageId: PageId) => {
    setActivePage(pageId);
    setMobileMenuOpen(false);
  };

  const renderNavItem = (item: NavItem) => {
    const Icon = item.icon;
    const isActive = activePage === item.id;

    return (
              <button
                key={item.id}
                onClick={() => handleNavClick(item.id)}
                className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl font-medium text-xs transition-all duration-150 group ${isActive
                    ? 'bg-[#262626] text-[#FFFFFF] shadow-sm font-semibold'
                    : 'text-[#858585] hover:bg-[#EEEBE3] hover:text-[#242424]'
                  }`}
              >
                <div className="flex items-center gap-3">
                  <Icon
                    className={`w-4 h-4 transition-colors ${isActive
                        ? 'text-white'
                        : 'text-[#555555] group-hover:text-[#242424]'
                      }`}
                  />
                  <span>{item.label}</span>
                </div>
              </button>
    );
  };

  return (
    <aside className="w-64 bg-[#F9F7F2] border-r border-[#E8E3D8] flex flex-col justify-between h-screen fixed left-0 top-0 z-40 select-none">
      {/* Brand Header */}
      <div>
        <div className="p-5 border-b border-[#E8E3D8] flex items-center gap-3">
          {/* Logo Icon in charcoal */}
          <div className="w-10 h-10 rounded-xl bg-[#262626] flex items-center justify-center shadow-sm border border-[#D9D3C5]">
            <svg
              className="w-6 h-6 text-[#F9F7F2]"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="12" cy="12" r="10" />
              <path d="m4.93 4.93 4.24 4.24" />
              <path d="m14.83 9.17 4.24-4.24" />
              <path d="m14.83 14.83 4.24 4.24" />
              <path d="m9.17 14.83-4.24 4.24" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          </div>
          <div>
            <h1 className="text-base font-extrabold tracking-tight text-[#242424] flex items-center gap-1.5">
              FootballCoach
              <span className="text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#EEEBE3] text-[#242424] border border-[#D9D3C5]">
                PRO
              </span>
            </h1>
            <p className="text-[11px] font-medium text-[#858585]">
              Train Smarter. Play Better.
            </p>
          </div>
        </div>

        {/* Navigation List */}
        <nav className="p-3 space-y-1 overflow-y-auto max-h-[calc(100vh-250px)]">
          <div className="space-y-1 pb-2">
            <div className="px-3 py-1.5 text-[10px] font-bold uppercase tracking-wider text-[#858585]">
              Main Navigation
            </div>
            {navBeforeDrills.map(renderNavItem)}
            <button
              onClick={() => setDrillsOpen((o) => !o)}
              className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl font-medium text-xs transition-all duration-150 group ${
                inDrills ? 'text-[#242424] font-semibold bg-[#EEEBE3]' : 'text-[#858585] hover:bg-[#EEEBE3] hover:text-[#242424]'
              }`}
            >
              <span className="flex items-center gap-3">
                <Dumbbell className="w-4 h-4 text-[#555555] group-hover:text-[#242424]" />
                Drills
              </span>
              <ChevronDown className={`w-3.5 h-3.5 transition-transform ${drillsOpen ? 'rotate-180' : ''}`} />
            </button>
            {drillsOpen && (
              <div className="ml-4 pl-2 border-l border-[#E8E3D8] space-y-1">
                {(['passing', 'cone'] as const).map((g) => {
                  const group = DRILL_GROUPS[g];
                  const GroupIcon = g === 'passing' ? PassIcon : DRILLS.find((d) => d.group === 'cone')!.icon;
                  const groupActive = activeGroup === g;
                  return (
                    <div key={g} className="space-y-1">
                      <button
                        onClick={() => handleNavClick(group.page)}
                        className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-xs transition-all ${
                          activePage === group.page
                            ? 'bg-[#262626] text-white font-semibold'
                            : groupActive
                              ? 'text-[#242424] font-semibold hover:bg-[#EEEBE3]'
                              : 'text-[#858585] hover:bg-[#EEEBE3] hover:text-[#242424]'
                        }`}
                      >
                        <GroupIcon className="w-3.5 h-3.5" />
                        {group.title}
                      </button>
                      {groupActive && (
                        <div className="ml-3 space-y-0.5">
                          {DRILLS.filter((d) => d.group === g).map((d) => {
                            const Icon = d.icon;
                            const on = activePage === d.page;
                            return (
                              <button
                                key={d.page}
                                onClick={() => handleNavClick(d.page)}
                                className={`w-full flex items-center justify-between px-3 py-1.5 rounded-lg text-[11px] transition-all ${
                                  on ? 'bg-[#262626] text-white font-semibold' : 'text-[#858585] hover:bg-[#EEEBE3] hover:text-[#242424]'
                                }`}
                              >
                                <span className="flex items-center gap-2">
                                  <Icon className="w-3.5 h-3.5" />
                                  {d.title}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
            {navAfterDrills.map(renderNavItem)}
          </div>
        </nav>
      </div>

      {/* YOLO Vision Status Card at Sidebar Bottom */}
      <div className="p-3 border-t border-[#E8E3D8]">
        <div
          onClick={() => handleNavClick('analysis')}
          className="relative group cursor-pointer bg-[#FAF8F4] hover:bg-[#FBFAF7] border border-[#E8E3D8] hover:border-[#D9D3C5] rounded-2xl p-3.5 transition-all duration-200 shadow-2xs overflow-hidden"
        >
          <div className="flex items-center gap-2 mb-1.5">
            <div className="p-1.5 rounded-lg bg-[#EEEBE3] text-[#242424] border border-[#E8E3D8]">
              <Cpu className="w-3.5 h-3.5" />
            </div>
            <span className="text-xs font-bold text-[#242424] tracking-wide">
              YOLO Analytics
            </span>
            <span className="ml-auto w-1.5 h-1.5 rounded-full bg-[#16A34A] animate-pulse" />
          </div>

          <p className="text-[11px] text-[#858585] leading-tight line-clamp-2">
            Computer vision detection breakdown & tactical feed.
          </p>

          <div className="mt-2.5 pt-2 border-t border-[#E8E3D8] flex items-center justify-between text-[11px] font-semibold text-[#242424] group-hover:text-[#171717]">
            <span>Open Analysis</span>
            <ChevronRight className="w-3.5 h-3.5 transition-transform group-hover:translate-x-1" />
          </div>
        </div>
      </div>
    </aside>
  );
};
