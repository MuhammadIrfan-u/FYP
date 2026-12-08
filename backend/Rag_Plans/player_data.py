"""Players and their match stats, read from Supabase (no bundled demo data)."""
import logging
import os


logger = logging.getLogger(__name__)


class PlayerNotFound(LookupError):
    pass


def _from_supabase() -> list[dict]:
    import httpx

    url = os.environ.get("NEXT_PUBLIC_SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("Supabase URL / publishable key not set in backend/.env.local")
    response = httpx.get(f"{url}/rest/v1/players",
                         params={"select": "*,player_match_stats(*)", "order": "name"},
                         headers={"apikey": key}, timeout=15)
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise RuntimeError("the players table is empty")
    for row in rows:
        row["matches"] = sorted(row.pop("player_match_stats"), key=lambda m: m["match_date"])
    return rows


def load_players() -> tuple[list[dict], str, str | None]:
    """Return ``(players, source, warning)``; source is "supabase" or "unavailable"."""
    try:
        return _from_supabase(), "supabase", None
    except Exception as exc:
        logger.warning("Supabase player data unavailable: %s", exc)
        return [], "unavailable", f"Player data could not be read from Supabase ({exc})."


def find_player(name: str, players: list[dict]) -> dict:
    """Exact (case-insensitive) name, else a unique partial match."""
    wanted = " ".join(name.split()).casefold()
    if not wanted:
        raise PlayerNotFound("Enter a player name.")
    exact = [p for p in players if p["name"].casefold() == wanted]
    if exact:
        return exact[0]
    partial = [p for p in players if wanted in p["name"].casefold()]
    if len(partial) == 1:
        return partial[0]
    if partial:
        raise PlayerNotFound("Several players match: " + ", ".join(p["name"] for p in partial))
    raise PlayerNotFound(f"No player named '{name.strip()}'.")
