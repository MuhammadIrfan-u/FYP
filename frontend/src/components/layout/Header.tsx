'use client';

import React, { useState } from 'react';
import {
  Menu,
  X,
  ChevronDown,
  LogOut,
  User as UserIcon,
  ShieldCheck,
} from 'lucide-react';
import { useFootball } from '@/context/FootballContext';
import { useAuth } from '@/context/AuthContext';

export const Header: React.FC = () => {
  const {
    setActivePage,
    mobileMenuOpen,
    setMobileMenuOpen,
    settings,
  } = useFootball();
  const { user, signOut } = useAuth();

  const [profileDropdownOpen, setProfileDropdownOpen] = useState<boolean>(false);

  const userInitial = user?.email ? user.email.substring(0, 2).toUpperCase() : 'CO';
  const displayName = user?.email?.split('@')[0] || settings.coachName;

  return (
    <header className="sticky top-0 z-30 h-12 bg-[#F7F4EE]/85 backdrop-blur-md border-b border-[#E8E3D8] px-4 lg:px-8 flex items-center justify-between">
      {/* Left: Mobile hamburger menu trigger */}
      <div className="flex items-center gap-3">
        {/* Mobile menu trigger */}
        <button
          onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          className="lg:hidden p-1.5 rounded-lg bg-[#FAF8F4] border border-[#E8E3D8] text-[#555555] hover:text-[#242424]"
        >
          {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </div>

      {/* Right Side: Coach Profile */}
      <div className="flex items-center gap-3 sm:gap-4">
        {/* Coach Profile Card & Dropdown */}
        <div className="relative">
          <button
            onClick={() => {
              setProfileDropdownOpen(!profileDropdownOpen);
            }}
            className="flex items-center gap-3 pl-2 sm:pl-3 border-l border-[#E8E3D8] cursor-pointer group focus:outline-none"
          >
            {/* Coach Avatar */}
            <div className="relative">
              <div className="w-7 h-7 rounded-lg bg-[#262626] flex items-center justify-center text-white font-bold text-[11px] group-hover:scale-105 transition-transform">
                {userInitial}
              </div>
              <span className="absolute -bottom-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-[#16A34A] border-2 border-[#F7F4EE]" />
            </div>

            <div className="text-left hidden sm:flex items-center gap-1 text-xs font-semibold text-[#242424]">
              <span className="max-w-[120px] truncate">{displayName}</span>
              <ChevronDown className="w-3 h-3 text-[#858585]" />
            </div>
          </button>

          {profileDropdownOpen && (
            <div className="absolute right-0 mt-2 w-64 bg-[#FAF8F4] border border-[#E8E3D8] rounded-2xl shadow-xl p-2 z-50 animate-in fade-in slide-in-from-top-2 duration-150">
              <div className="p-3 border-b border-[#E8E3D8]">
                <div className="flex items-center gap-2 text-xs font-bold text-[#242424]">
                  <ShieldCheck className="w-3.5 h-3.5 text-[#16A34A]" />
                  <span>Authenticated Coach</span>
                </div>
                <div className="text-[11px] text-[#858585] truncate font-mono mt-0.5">
                  {user?.email}
                </div>
              </div>

              <div className="p-1 space-y-1">
                <button
                  onClick={() => {
                    setActivePage('settings');
                    setProfileDropdownOpen(false);
                  }}
                  className="w-full text-left px-3 py-2 rounded-xl text-xs font-medium text-[#242424] hover:bg-[#EEEBE3] flex items-center gap-2 transition-colors"
                >
                  <UserIcon className="w-3.5 h-3.5 text-[#858585]" />
                  <span>Account & Settings</span>
                </button>

                <button
                  onClick={async () => {
                    setProfileDropdownOpen(false);
                    await signOut();
                  }}
                  className="w-full text-left px-3 py-2 rounded-xl text-xs font-semibold text-[#DC2626] hover:bg-[#FEF2F2] flex items-center gap-2 transition-colors"
                >
                  <LogOut className="w-3.5 h-3.5 text-[#DC2626]" />
                  <span>Sign Out</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
