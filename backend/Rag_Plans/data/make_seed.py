"""Write the fictional demo squad to players_seed.json and ../supabase_players.sql."""
import json
import random
import uuid
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATCHES = 6
# Typical per-90 profile; each player is given deliberate weak spots.
FIELDS = ["passes_attempted", "pass_pct", "shots", "on_target_pct", "goal_pct", "dribbles_attempted",
          "dribble_pct", "tackles_attempted", "tackle_pct", "interceptions", "ball_losses"]
PLAYERS = [
    ("Ayaan Malik", "Forward",    [28, 78, 4.0, 28, 8, 5, 52, 1.0, 45, 0.5, 13]),
    ("Bilal Ahmed", "Winger",     [34, 71, 2.5, 44, 12, 9, 41, 1.5, 50, 0.7, 19]),
    ("Daniyal Khan", "Midfielder", [62, 77, 1.4, 38, 8, 4, 60, 3.5, 52, 1.0, 13]),
    ("Hassan Raza", "Midfielder",  [58, 88, 1.2, 40, 9, 3, 46, 3.0, 63, 1.8, 9]),
    ("Usman Tariq", "Defender",    [48, 74, 0.4, 30, 5, 1, 60, 4.0, 55, 1.2, 11]),
    ("Zain Abbas", "Defender",     [55, 86, 0.5, 35, 6, 1.2, 62, 3.8, 74, 2.4, 6]),
    ("Faris Iqbal", "Winger",      [31, 79, 2.8, 31, 6, 8, 58, 1.4, 48, 0.8, 13]),
    ("Saad Nadeem", "Forward",     [24, 70, 3.2, 52, 19, 4, 38, 0.8, 40, 0.4, 17]),
]


def match_row(profile: dict, rng: random.Random, day: date) -> dict:
    minutes = rng.choice([90, 90, 90, 78, 70, 62])
    share = minutes / 90

    def count(key):
        return max(0, round(profile[key] * share * rng.uniform(0.8, 1.2)))

    def part(total, pct):
        return min(total, max(0, round(total * pct / 100 * rng.uniform(0.9, 1.1))))

    passes, shots = count("passes_attempted"), count("shots")
    dribbles, tackles = count("dribbles_attempted"), count("tackles_attempted")
    goals = sum(rng.random() < profile["goal_pct"] / 100 for _ in range(shots))
    return {"match_date": day.isoformat(), "minutes": minutes,
            "passes_attempted": passes, "passes_completed": part(passes, profile["pass_pct"]),
            "shots": shots,
            "shots_on_target": max(part(shots, profile["on_target_pct"]), goals), "goals": goals,
            "dribbles_attempted": dribbles, "dribbles_successful": part(dribbles, profile["dribble_pct"]),
            "tackles_attempted": tackles, "tackles_won": part(tackles, profile["tackle_pct"]),
            "interceptions": count("interceptions"), "ball_losses": count("ball_losses")}


def sql_value(v):
    return "'" + v.replace("'", "''") + "'" if isinstance(v, str) else str(v)


def main():
    rng = random.Random(7)
    squad = []
    for name, position, values in PLAYERS:
        profile = dict(zip(FIELDS, values))
        matches = [match_row(profile, rng, date(2026, 10, 3) + timedelta(weeks=i))
                   for i in range(MATCHES)]
        squad.append({"id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"demo-player-{name}")),
                      "name": name, "position": position, "matches": matches})
    (HERE / "players_seed.json").write_text(json.dumps(squad, indent=1), encoding="utf-8")

    stat_cols = list(squad[0]["matches"][0])
    out = ["-- Player tables and FICTIONAL demo data for the training-plan RAG.",
           "-- Run once in the Supabase SQL Editor. Safe to run again.", "",
           "create table if not exists public.players (",
           "  id uuid primary key,",
           "  name text not null unique,",
           "  position text not null check (position in ('Forward','Winger','Midfielder','Defender'))",
           ");", "",
           "create table if not exists public.player_match_stats (",
           "  player_id uuid not null references public.players(id) on delete cascade,",
           "  match_date date not null,"]
    out += [f"  {c} int not null default 0 check ({c} >= 0)," for c in stat_cols if c != "match_date"]
    out += ["  primary key (player_id, match_date)", ");", "",
            "-- Read-only through the API; there is deliberately no insert/update/delete policy."]
    for t in ("players", "player_match_stats"):
        out += [f"alter table public.{t} enable row level security;",
                f"drop policy if exists \"Anyone can read\" on public.{t};",
                f"create policy \"Anyone can read\" on public.{t} for select to anon, authenticated using (true);",
                f"grant select on public.{t} to anon, authenticated;"]
    out += ["", "insert into public.players (id, name, position) values"]
    out.append(",\n".join(
        "  (" + ", ".join(sql_value(p[k]) for k in ("id", "name", "position")) + ")"
        for p in squad) + "\non conflict do nothing;\n")
    out.append(f"insert into public.player_match_stats (player_id, {', '.join(stat_cols)}) values")
    out.append(",\n".join(
        "  (" + ", ".join(sql_value(v) for v in [p["id"], *[m[c] for c in stat_cols]]) + ")"
        for p in squad for m in p["matches"]) + "\non conflict do nothing;\n")
    out.append("notify pgrst, 'reload schema';")
    (HERE.parent / "supabase_players.sql").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(squad)} players, {sum(len(p['matches']) for p in squad)} match rows")


if __name__ == "__main__":
    main()
