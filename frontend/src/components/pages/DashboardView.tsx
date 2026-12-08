'use client';

import React from 'react';
import {
  Calendar,
  CheckCircle2,
  Loader2,
  Clock,
  UploadCloud,
  Cpu,
  ArrowRight,
  ChevronRight,
} from 'lucide-react';
import { useFootball } from '@/context/FootballContext';
import { KpiCard } from '@/components/common/KpiCard';
import { StatusBadge } from '@/components/common/StatusBadge';

const SectionDivider = ({ label }: { label: string }) => (
  <div className="flex items-center gap-4 -mb-6">
    <span className="text-[11px] font-bold uppercase tracking-[0.18em] text-[#858585] whitespace-nowrap">
      {label}
    </span>
    <div className="flex-1 h-px bg-gradient-to-r from-[#D9D3C5] via-[#E8E3D8] to-transparent" />
  </div>
);

/** "mm:ss" or "hh:mm:ss" -> seconds (0 when unparseable). */
const parseDuration = (d: string): number => {
  const parts = (d || '').split(':').map(Number);
  if (parts.some((n) => Number.isNaN(n))) return 0;
  return parts.reduce((acc, n) => acc * 60 + n, 0);
};

const formatFootage = (sec: number): string => {
  if (sec < 60) return `${Math.round(sec)} sec`;
  const mins = Math.round(sec / 60);
  if (mins < 60) return `${mins} min`;
  return `${Math.floor(mins / 60)}h ${mins % 60}m`;
};

export const DashboardView: React.FC = () => {
  const { setActivePage, settings, videos } = useFootball();
  const recentSessions = videos.slice(0, 5);
  const completedCount = videos.filter((v) => v.status === 'Completed').length;
  const inProgressCount = videos.filter((v) =>
    v.status === 'Uploading' || v.status === 'Processing' || v.status === 'Analysing'
  ).length;
  const totalSeconds = videos.reduce((sum, v) => sum + (v.rawDurationSeconds ?? parseDuration(v.duration)), 0);

  const hour = new Date().getHours();
  const greeting = hour < 12 ? 'Good morning' : hour < 18 ? 'Good afternoon' : 'Good evening';

  return (
    <div className="space-y-12 animate-in fade-in duration-200">
      {/* 1. HERO BANNER */}
      <section className="relative overflow-hidden rounded-2xl border border-[#E8E3D8] min-h-[300px] sm:min-h-[340px] flex items-end">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src="/hero_section_image.jpg"
          alt="Football analytics stadium"
          className="absolute inset-0 w-full h-full object-cover contrast-[1.15] saturate-[1.15]"
        />
        {/* Blend into cream palette */}
        <div className="absolute inset-0 bg-gradient-to-r from-[#F7F4EE]/65 via-[#F7F4EE]/20 to-transparent" />
        <div className="absolute inset-x-0 bottom-0 h-1/3 bg-gradient-to-t from-[#F7F4EE]/55 to-transparent" />

        <div className="relative w-full p-6 sm:p-8 flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="max-w-xl bg-[#F7F4EE]/80 backdrop-blur-sm border border-[#E8E3D8]/70 rounded-xl p-5 sm:p-6">
            <span className="inline-flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#262626] text-white text-[10px] font-bold uppercase tracking-wider">
              <span className="w-1.5 h-1.5 rounded-full bg-[#16A34A] animate-pulse" />
              {settings.season}
            </span>
            <h2 className="mt-4 text-3xl sm:text-4xl font-black text-[#242424] tracking-tight leading-tight">
              {greeting},<br />
              <span className="text-[#262626]">Coach {settings.coachName}</span>
            </h2>
            <p className="mt-2 text-sm text-[#404040] max-w-md">
              Here&apos;s your team&apos;s performance overview for{' '}
              <span className="font-semibold text-[#242424]">{settings.teamName}</span>.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setActivePage('upload')}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#262626] hover:bg-[#171717] text-white text-xs font-semibold transition-colors"
            >
              <UploadCloud className="w-4 h-4" />
              Upload Match
            </button>
          </div>
        </div>
      </section>

      <SectionDivider label="Overview" />

      {/* 2. KPI CARDS ROW */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
        <KpiCard
          title="Total Sessions"
          value={videos.length.toString()}
          icon={Calendar}
          change={`${videos.length} uploaded`}
          isPositive={true}
          supportingText="database sessions"
          accentColor="blue"
        />

        <KpiCard
          title="Completed"
          value={completedCount.toString()}
          icon={CheckCircle2}
          change={`${videos.length ? Math.round((completedCount / videos.length) * 100) : 0}%`}
          isPositive={true}
          supportingText="sessions fully analysed"
          accentColor="green"
        />

        <KpiCard
          title="In Progress"
          value={inProgressCount.toString()}
          icon={Loader2}
          supportingText="uploading or analysing"
          accentColor="yellow"
        />

        <KpiCard
          title="Total Footage"
          value={formatFootage(totalSeconds)}
          icon={Clock}
          supportingText="video uploaded across sessions"
          accentColor="purple"
        />
      </section>

      {/* 3. RECENT SESSIONS (real uploaded sessions) */}
      <section className="bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl p-5 sm:p-6 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-[#E8E3D8]">
          <div>
            <div className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-[#262626]" />
              <h3 className="text-base sm:text-lg font-bold text-[#242424] tracking-tight uppercase">
                Recent Sessions
              </h3>
            </div>
            <p className="text-xs text-[#858585] mt-0.5">
              Your latest uploaded videos and their processing status.
            </p>
          </div>

          <button
            onClick={() => setActivePage('upload')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#262626] hover:bg-[#171717] text-white text-xs font-semibold shadow-xs transition-all"
          >
            <span>View all sessions</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {recentSessions.length === 0 ? (
          <div className="py-10 text-center">
            <p className="text-sm font-semibold text-[#242424]">No sessions yet</p>
            <p className="text-xs text-[#858585] mt-1">Upload a match or training video to get started.</p>
          </div>
        ) : (
          <div className="divide-y divide-[#E8E3D8]">
            {recentSessions.map((vid) => (
              <div key={vid.id} className="py-3 flex items-center justify-between gap-4">
                <div className="flex items-center gap-3.5 min-w-0">
                  <div className="relative w-20 h-14 rounded-lg overflow-hidden bg-[#EEEBE3] border border-[#E8E3D8] shrink-0">
                    {vid.thumbnail && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={vid.thumbnail} alt={vid.filename} className="w-full h-full object-cover" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <h5 className="text-xs sm:text-sm font-bold text-[#242424] tracking-tight truncate">
                      {vid.matchName}
                    </h5>
                    <div className="flex items-center gap-2 mt-1 text-[11px] text-[#858585] font-mono">
                      <span className="truncate max-w-[160px] sm:max-w-[260px]" title={vid.filename}>
                        {vid.filename}
                      </span>
                      <span>•</span>
                      <span>{vid.date}</span>
                      <span>•</span>
                      <span>{vid.duration}</span>
                    </div>
                  </div>
                </div>
                <StatusBadge status={vid.status} size="sm" />
              </div>
            ))}
          </div>
        )}
      </section>

      <SectionDivider label="Quick Actions" />

      {/* 4. QUICK ACTIONS ROW */}
      <section className="space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Card 1: Upload Video */}
          <div
            onClick={() => setActivePage('upload')}
            className="group cursor-pointer bg-[#FAF8F4] hover:bg-[#FBFAF7] border border-[#E8E3D8] hover:border-[#D9D3C5] rounded-2xl p-5 transition-all duration-200 shadow-2xs flex flex-col justify-between"
          >
            <div>
              <div className="w-11 h-11 rounded-xl bg-[#EFEBE1] border border-[#E8E3D8] text-[#242424] flex items-center justify-center mb-4 transition-transform group-hover:scale-110">
                <UploadCloud className="w-5 h-5 text-[#555555]" />
              </div>
              <h4 className="text-base font-bold text-[#242424] group-hover:text-[#171717] transition-colors">
                Upload Video
              </h4>
              <p className="text-xs text-[#858585] mt-1">
                Analyse your next session
              </p>
            </div>
            <div className="mt-5 pt-3 border-t border-[#E8E3D8] flex items-center justify-between text-xs font-semibold text-[#262626]">
              <span>Drop match or training file</span>
              <ChevronRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
            </div>
          </div>

          {/* Card 2: Video Analysis */}
          <div
            onClick={() => setActivePage('analysis')}
            className="group cursor-pointer bg-[#FAF8F4] hover:bg-[#FBFAF7] border border-[#E8E3D8] hover:border-[#D9D3C5] rounded-2xl p-5 transition-all duration-200 shadow-2xs flex flex-col justify-between"
          >
            <div>
              <div className="w-11 h-11 rounded-xl bg-[#EFEBE1] border border-[#E8E3D8] text-[#242424] flex items-center justify-center mb-4 transition-transform group-hover:scale-110">
                <Cpu className="w-5 h-5 text-[#555555]" />
              </div>
              <h4 className="text-base font-bold text-[#242424] group-hover:text-[#171717] transition-colors">
                Video Analysis
              </h4>
              <p className="text-xs text-[#858585] mt-1">
                YOLO detections & tactical pitch
              </p>
            </div>
            <div className="mt-5 pt-3 border-t border-[#E8E3D8] flex items-center justify-between text-xs font-semibold text-[#262626]">
              <span>Inspect active session</span>
              <ChevronRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
