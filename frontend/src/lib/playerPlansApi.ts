import { YOLO_API_BASE } from '@/lib/yoloApi';

export interface PlayerListItem {
  name: string;
  position: string;
}

export interface PlayerList {
  data_source: 'supabase' | 'local_demo_seed';
  warning: string | null;
  players: PlayerListItem[];
}

export interface PlayerMetric {
  key: string;
  label: string;
  unit: string;
  value: number;
  benchmark: number;
  higher_is_better: boolean;
  status: 'below' | 'meets';
  trend: 'improving' | 'declining' | 'steady' | null;
}

export interface PlanDrill {
  name: string;
  how: string;
  coaching_points: string[];
  source: string;
  page: number;
  unverified_numbers?: string[];
}

export interface PlanSession {
  area: string;
  title: string;
  objective: string;
  evidence: string;
  target: string;
  drills: PlanDrill[];
}

export interface TrainingPlan {
  player: PlayerListItem;
  data_source: PlayerList['data_source'];
  warning: string | null;
  analysis: {
    matches: number;
    minutes: number;
    goals: number;
    metrics: PlayerMetric[];
    strengths: string[];
  };
  plan: { summary: string; sessions: PlanSession[] } | null;
  not_covered: { area: string; title: string; evidence: string; reason: string }[];
  mode: 'llm' | 'extractive' | 'none';
  model: string | null;
  seconds: number;
}

async function readJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = typeof body?.detail === 'string' ? body.detail : null;
    throw new Error(detail || `Request failed with status ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchPlayers(): Promise<PlayerList> {
  return readJson(await fetch(`${YOLO_API_BASE}/api/player-plans/players`));
}

export async function generateTrainingPlan(playerName: string): Promise<TrainingPlan> {
  return readJson(
    await fetch(`${YOLO_API_BASE}/api/player-plans/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ player_name: playerName }),
    }),
  );
}
