'use client';

import React, { useEffect, useState } from 'react';
import { AlertCircle, BookOpen, RefreshCw, Search, Target } from 'lucide-react';
import {
  PlayerList,
  PlayerMetric,
  TrainingPlan,
  fetchPlayers,
  generateTrainingPlan,
} from '@/lib/playerPlansApi';

const CARD = 'rounded-2xl bg-white border border-[#E8E3D8] p-4 sm:p-5';

const message = (err: unknown) =>
  err instanceof TypeError
    ? 'Could not reach the analytics server. Is the backend running?'
    : err instanceof Error
      ? err.message
      : 'Something went wrong.';

function MetricRow({ metric }: { metric: PlayerMetric }) {
  const below = metric.status === 'below';
  return (
    <tr className="border-t border-[#EEEBE3]">
      <td className="py-2 pr-3 font-semibold">{metric.label}</td>
      <td className={`py-2 pr-3 font-bold ${below ? 'text-[#B91C1C]' : 'text-[#166534]'}`}>
        {metric.value}
        {metric.unit}
      </td>
      <td className="py-2 pr-3 text-[#858585]">
        {metric.higher_is_better ? 'at least ' : 'at most '}
        {metric.benchmark}
        {metric.unit}
      </td>
      <td className="py-2 pr-3 text-[#858585]">{metric.trend ?? '-'}</td>
      <td className="py-2">
        <span
          className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
            below ? 'bg-[#FEE2E2] text-[#991B1B]' : 'bg-[#DCFCE7] text-[#166534]'
          }`}
        >
          {below ? 'Needs work' : 'On track'}
        </span>
      </td>
    </tr>
  );
}

export const TrainingPlansView: React.FC = () => {
  const [list, setList] = useState<PlayerList | null>(null);
  const [name, setName] = useState('');
  const [result, setResult] = useState<TrainingPlan | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    fetchPlayers()
      .then((data) => alive && setList(data))
      .catch((err) => alive && setError(message(err)));
    return () => {
      alive = false;
    };
  }, []);

  const generate = async (playerName: string) => {
    if (!playerName.trim() || loading) return;
    setName(playerName);
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await generateTrainingPlan(playerName.trim()));
    } catch (err) {
      setError(message(err));
    } finally {
      setLoading(false);
    }
  };

  const warning = result?.warning ?? list?.warning;
  const analysis = result?.analysis;

  return (
    <div className="space-y-6 animate-in fade-in duration-200 text-[#242424]">
      <div>
        <h3 className="text-xl sm:text-2xl font-black tracking-tight flex items-center gap-2">
          <Target className="w-6 h-6 text-[#262626]" /> Training Plans
        </h3>
        <p className="text-xs sm:text-sm text-[#858585] mt-1">
          Enter a player name. Their match stats are analysed and a plan is written from the coaching
          knowledge set.
        </p>
      </div>

      {warning && (
        <div className="p-4 rounded-2xl bg-[#FFFBEB] border border-[#FDE68A] flex items-start gap-2 text-xs text-[#92400E]">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{warning}</span>
        </div>
      )}

      <div className={CARD}>
        <form
          className="flex flex-col sm:flex-row gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            generate(name);
          }}
        >
          <input
            list="player-names"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Player name"
            aria-label="Player name"
            maxLength={80}
            className="flex-1 px-3 py-2 rounded-xl border border-[#E8E3D8] bg-white text-sm"
          />
          <datalist id="player-names">
            {list?.players.map((p) => <option key={p.name} value={p.name} />)}
          </datalist>
          <button
            type="submit"
            disabled={loading || !name.trim()}
            className="px-4 py-2 rounded-xl text-xs font-bold flex items-center justify-center gap-1.5 bg-[#262626] hover:bg-[#171717] text-white cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed"
          >
            {loading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
            {loading ? 'Analysing...' : 'Analyse and plan'}
          </button>
        </form>
        {list && (
          <div className="flex flex-wrap gap-2 mt-3">
            {list.players.map((p) => (
              <button
                key={p.name}
                type="button"
                disabled={loading}
                onClick={() => generate(p.name)}
                className="px-2.5 py-1 rounded-lg border border-[#E8E3D8] bg-[#FAF8F4] hover:bg-[#EEEBE3] text-xs font-semibold cursor-pointer disabled:opacity-60"
              >
                {p.name} <span className="text-[#858585] font-normal">{p.position}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {error && (
        <div role="alert" className="p-4 rounded-2xl bg-[#FEF2F2] border border-[#FECACA] flex items-start gap-2 text-xs text-[#991B1B]">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {result && analysis && (
        <>
          <div className={CARD}>
            <h4 className="text-base font-bold">{result.player.name}</h4>
            <p className="text-xs text-[#858585] mt-0.5">
              {result.player.position} · {analysis.matches} matches, {analysis.minutes} minutes,{' '}
              {analysis.goals} goals
            </p>
            <p className="text-[11px] text-[#858585] mt-1">
              Benchmarks are project targets. A shortfall of 5% or less counts as on track.
            </p>
            <div className="overflow-x-auto mt-3">
              <table className="w-full text-xs text-left">
                <thead className="text-[#858585]">
                  <tr>
                    <th className="pb-2 pr-3">Metric</th>
                    <th className="pb-2 pr-3">Player</th>
                    <th className="pb-2 pr-3">Benchmark</th>
                    <th className="pb-2 pr-3">Trend</th>
                    <th className="pb-2">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {analysis.metrics.map((m) => <MetricRow key={m.key} metric={m} />)}
                </tbody>
              </table>
            </div>
          </div>

          {result.plan ? (
            <>
              <div className={CARD}>
                <h4 className="text-sm font-bold">Training plan</h4>
                <p className="text-sm mt-1">{result.plan.summary}</p>
                <p className="text-[11px] text-[#858585] mt-2">
                  {result.mode === 'llm' ? `Written by ${result.model}` : 'Source passages only'} in{' '}
                  {result.seconds}s. Check drills against the cited page before using them.
                </p>
              </div>
              {result.plan.sessions.map((session, i) => (
                <div key={session.area} className={CARD}>
                  <h4 className="text-sm font-bold">
                    Session {i + 1}: {session.title}
                  </h4>
                  <p className="text-xs mt-1">{session.objective}</p>
                  <p className="text-xs text-[#858585] mt-1">Why: {session.evidence}</p>
                  <p className="text-xs font-semibold text-[#242424] mt-1">Target: {session.target}</p>
                  <div className="grid gap-3 md:grid-cols-2 mt-3">
                    {session.drills.map((drill, j) => (
                      <div key={j} className="rounded-xl border border-[#E8E3D8] bg-[#FAF8F4] p-3 text-xs">
                        <h5 className="font-bold">{drill.name}</h5>
                        <p className="mt-1">{drill.how}</p>
                        {drill.coaching_points.length > 0 && (
                          <ul className="list-disc pl-4 mt-2 space-y-0.5">
                            {drill.coaching_points.map((point, k) => <li key={k}>{point}</li>)}
                          </ul>
                        )}
                        {!!drill.unverified_numbers?.length && (
                          <p className="mt-2 text-[#92400E]">
                            Not stated on the cited page: {drill.unverified_numbers.join(', ')}
                          </p>
                        )}
                        <p className="mt-2 flex items-start gap-1 text-[11px] text-[#858585] break-all">
                          <BookOpen className="w-3 h-3 shrink-0 mt-0.5" />
                          {drill.source}, p. {drill.page}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </>
          ) : (
            result.not_covered.length === 0 && (
              <div className={`${CARD} text-sm`}>Every judged metric meets its benchmark.</div>
            )
          )}

          {result.not_covered.length > 0 && (
            <div className={CARD}>
              <h4 className="text-sm font-bold">Weak areas without a plan</h4>
              {result.not_covered.map((item) => (
                <p key={item.area} className="text-xs mt-1">
                  <span className="font-semibold">{item.title}:</span> {item.evidence}. {item.reason}
                </p>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
};
