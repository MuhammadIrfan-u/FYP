"""Reference match-event logs for specific, known camera pairs.

Some source videos have a hand-made event log (passes, goals, fouls in pitch metres,
made with the event-logger page). When BOTH camera files of a merge match a
registered pair by SHA-256 of their contents, the merged video gets a sidecar
``<merged>.reference.json``. Analysis of that merged video then:

* still runs detection/tracking for players and the ball, heatmaps, CSV logs;
* skips pass, goal and foul detection - those events come from the log;
* computes possession from the logged events (not from the ball carrier).

Any other video is analysed exactly as before.

The registered pair also remembers its homography and goal landmarks, so after the
first calibration the next merge of the same pair is pre-calibrated.

Teams: the log uses team 0 / team 1 (team 0 defends the RIGHT goal). They map to the
app's team ids 1 / 2.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path
from typing import Any

from app.services.match_analytics import pass_map

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "reference_logs"
REGISTRY_FILE = "registry.json"
SIDECAR_SUFFIX = ".reference.json"
LOG_TEAM_TO_APP = {0: 1, 1: 2}

_hash_cache: dict[tuple[str, int, int], str] = {}
_hash_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Hashing / registry
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes (cached per path + size + mtime)."""
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    with _hash_lock:
        if key in _hash_cache:
            return _hash_cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    with _hash_lock:
        _hash_cache[key] = digest
    return digest


def load_registry(ref_dir: Path = REFERENCE_DIR) -> list[dict[str, Any]]:
    path = ref_dir / REGISTRY_FILE
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return []
    return list(data.get("pairs", []))


def find_pair(
    path_a: Path, path_b: Path, ref_dir: Path = REFERENCE_DIR
) -> dict[str, Any] | None:
    """Registered pair whose two source hashes equal these files (any order)."""
    pairs = load_registry(ref_dir)
    if not pairs:
        return None
    # Cheap size check first, so unrelated videos are never hashed.
    sizes = {path_a.stat().st_size, path_b.stat().st_size}
    candidates = [p for p in pairs if {s["size_bytes"] for s in p["sources"]} == sizes]
    if not candidates:
        return None
    got = {file_sha256(path_a), file_sha256(path_b)}
    for p in candidates:
        if {s["sha256"] for s in p["sources"]} == got:
            return p
    return None


def pair_dir(pair: dict[str, Any], ref_dir: Path = REFERENCE_DIR) -> Path:
    return ref_dir / pair["id"]


# ---------------------------------------------------------------------------
# Sidecar on the merged video
# ---------------------------------------------------------------------------


def sidecar_path(video_path: Path) -> Path:
    return video_path.with_name(video_path.name + SIDECAR_SUFFIX)


def attach_to_merged(
    merged_path: Path,
    pair: dict[str, Any],
    calib_dir: Path,
    ref_dir: Path = REFERENCE_DIR,
) -> None:
    """Mark a merged video as the registered pair (links its event log).

    Landmarks and goals are NOT applied automatically: they are placed for every
    merge (earlier ones can be loaded by hand from the saved-landmarks picker).
    ``calib_dir`` is kept for call compatibility.
    """
    del calib_dir, ref_dir
    sidecar = {"pair_id": pair["id"], "sources": pair["sources"]}
    sidecar_path(merged_path).write_text(json.dumps(sidecar, indent=2), "utf-8")


def pair_for_video(
    video_name: str | None, search_dirs: list[Path], ref_dir: Path = REFERENCE_DIR
) -> dict[str, Any] | None:
    """The registered pair a (merged) video belongs to, via its sidecar."""
    if not video_name:
        return None
    name = Path(video_name).name
    for d in search_dirs:
        sc = d / (name + SIDECAR_SUFFIX)
        if sc.exists():
            try:
                pid = json.loads(sc.read_text(encoding="utf-8"))["pair_id"]
            except (OSError, json.JSONDecodeError, KeyError):
                return None
            return next((p for p in load_registry(ref_dir) if p["id"] == pid), None)
    return None


def inherit_on_upload(
    original_name: str | None,
    new_path: Path,
    uploads_dir: Path,
    calib_dir: Path,
    ref_dir: Path = REFERENCE_DIR,
) -> dict[str, Any] | None:
    """A re-uploaded copy of a linked merged video keeps the link.

    The app downloads the finished merge and uploads it again as a session (new
    name). If the upload's original name is a linked merged file in uploads and the
    bytes are identical, the copy gets the same pair link and saved setup.
    """
    if not original_name:
        return None
    name = Path(original_name).name
    src = uploads_dir / name
    if not src.exists() or src.resolve() == new_path.resolve():
        return None
    pair = pair_for_video(name, [uploads_dir], ref_dir)
    if pair is None or src.stat().st_size != new_path.stat().st_size:
        return None
    if file_sha256(src) != file_sha256(new_path):
        return None
    attach_to_merged(new_path, pair, calib_dir, ref_dir)
    return pair


def remember_setup(
    video_name: str,
    kind: str,
    calib_dir: Path,
    search_dirs: list[Path],
    ref_dir: Path = REFERENCE_DIR,
) -> bool:
    """Copy a just-saved homography/goals file of a pair's video into the pair store."""
    pair = pair_for_video(video_name, search_dirs, ref_dir)
    if pair is None:
        return False
    src = calib_dir / _calib_name(Path(video_name).name, kind)
    if not src.exists():
        return False
    pdir = pair_dir(pair, ref_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, pdir / f"{kind}.json")
    return True


def forget_setup(
    video_name: str, kind: str, search_dirs: list[Path], ref_dir: Path = REFERENCE_DIR
) -> None:
    pair = pair_for_video(video_name, search_dirs, ref_dir)
    if pair is not None:
        (pair_dir(pair, ref_dir) / f"{kind}.json").unlink(missing_ok=True)


def save_layout(
    pair: dict[str, Any], layout: dict[str, Any], ref_dir: Path = REFERENCE_DIR
) -> None:
    """Remember how the pair was merged (overlap / vertical offset).

    The saved homography and goal landmarks belong to that merged frame layout,
    so the Sync page pre-fills it on the next merge of the same files.
    """
    pdir = pair_dir(pair, ref_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "layout.json").write_text(json.dumps(layout, indent=2), "utf-8")


def load_layout(
    pair: dict[str, Any], ref_dir: Path = REFERENCE_DIR
) -> dict[str, Any] | None:
    path = pair_dir(pair, ref_dir) / "layout.json"
    try:
        return json.loads(path.read_text("utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def pair_summary(pair: dict[str, Any], ref_dir: Path = REFERENCE_DIR) -> dict[str, Any]:
    """What the UI needs to know about a recognised pair."""
    pdir = pair_dir(pair, ref_dir)
    return {
        "id": pair["id"],
        "layout": load_layout(pair, ref_dir),
        "has_homography": (pdir / "homography.json").exists(),
        "has_goals": (pdir / "goals.json").exists(),
    }


def _calib_name(video_name: str, kind: str) -> str:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in video_name)
    return f"{safe}.{'homography' if kind == 'homography' else 'goals'}.json"


def load_reference_log(
    pair: dict[str, Any], ref_dir: Path = REFERENCE_DIR
) -> ReferenceLog:
    raw = json.loads(
        (pair_dir(pair, ref_dir) / pair["log_file"]).read_text("utf-8-sig")
    )
    return ReferenceLog(raw, pair_id=pair["id"])


# ---------------------------------------------------------------------------
# The log itself
# ---------------------------------------------------------------------------


def _team(v: Any) -> int | None:
    return LOG_TEAM_TO_APP.get(v) if v is not None else None


def _other(team: int | None) -> int | None:
    return None if team is None else (2 if team == 1 else 1)


class ReferenceLog:
    """Hand-logged events, converted to the app's event format, plus possession."""

    def __init__(self, raw: dict[str, Any], pair_id: str = ""):
        self.pair_id = pair_id
        self.offset_sec = float(raw.get("offset_sec", 0.0))
        self.events: list[dict[str, Any]] = []
        logged = sorted(raw.get("events", []), key=lambda e: float(e["timestamp"]))
        for n, e in enumerate(logged, 1):
            self.events.append(self._convert(e, n))
        # Possession timeline: (time, team holding from then on).
        self._changes: list[tuple[float, int | None]] = []
        for e in self.events:
            holder = self._holder_after(e)
            if holder is not None and (
                not self._changes or self._changes[-1][1] != holder
            ):
                self._changes.append((e["timestamp"], holder))
        self.first_t = self.events[0]["timestamp"] if self.events else None
        self.last_t = self.events[-1]["timestamp"] if self.events else None

    def _convert(self, e: dict[str, Any], n: int) -> dict[str, Any]:
        t = round(float(e["timestamp"]) + self.offset_sec, 3)
        team = _team(e.get("team"))
        out: dict[str, Any] = {
            "id": f"ref-{n}",
            "type": e["type"],
            "timestamp": t,
            "team": team,
            "source": "reference_log",
        }
        if e.get("start") is not None:
            out["start"] = [float(v) for v in e["start"]]
        if e.get("end") is not None:
            out["end"] = [float(v) for v in e["end"]]
        if e["type"] == "pass":
            out.update(
                from_player=e.get("from_player"),
                to_player=e.get("to_player"),
                completed=bool(e.get("completed", True)),
                distance_m=e.get("distance_m"),
            )
            d = f" ({out['distance_m']:.1f} m)" if out["distance_m"] else ""
            ok = "" if out["completed"] else " - failed"
            out["description"] = f"Team {team} pass{d}{ok}"
        elif e["type"] == "goal":
            out.update(scorer=e.get("scorer"), goal_side=e.get("goal_side"))
            out["description"] = f"Team {team} scores"
        elif e["type"] == "foul":
            out.update(
                fouling_player=e.get("fouling_player"),
                victim_player=e.get("victim_player"),
                victim_team=_other(team),
                card=e.get("card", "none"),
                in_penalty_box=e.get("in_penalty_box"),
            )
            out["description"] = f"Foul by Team {team}"
        return out

    @staticmethod
    def _holder_after(e: dict[str, Any]) -> int | None:
        """Who has the ball right after a logged event."""
        team = e.get("team")
        if e["type"] == "pass":
            return team if e.get("completed", True) else _other(team)
        if e["type"] in ("foul", "goal"):
            return _other(team)  # free kick / kick-off to the other team
        return None

    # -- queries --------------------------------------------------------------

    def events_between(self, t0: float, t1: float) -> list[dict[str, Any]]:
        """Events with t0 < timestamp <= t1."""
        return [e for e in self.events if t0 < e["timestamp"] <= t1]

    def events_until(self, t: float) -> list[dict[str, Any]]:
        return [e for e in self.events if e["timestamp"] <= t]

    def holder_at(self, t: float) -> int | None:
        holder = None
        for ct, team in self._changes:
            if ct > t:
                break
            holder = team
        return holder

    def possession_sec(self, t: float) -> dict[int, float]:
        """Seconds each team held the ball between the first and last event (<= t)."""
        out = {1: 0.0, 2: 0.0}
        end = min(t, self.last_t) if self.last_t is not None else t
        for i, (ct, team) in enumerate(self._changes):
            if ct >= end:
                break
            nxt = self._changes[i + 1][0] if i + 1 < len(self._changes) else end
            if team in out:
                out[team] += max(0.0, min(nxt, end) - ct)
        return out

    def possession_percent(self, t: float) -> dict[str, float]:
        sec = self.possession_sec(t)
        total = sec[1] + sec[2]
        if total <= 0:
            return {"team_1": 0.0, "team_2": 0.0}
        return {
            "team_1": round(100.0 * sec[1] / total, 1),
            "team_2": round(100.0 * sec[2] / total, 1),
        }

    def counts(self, t: float) -> dict[str, dict[int, int]]:
        c = {
            k: {1: 0, 2: 0} for k in ("passes", "attempts", "failed", "goals", "fouls")
        }
        for e in self.events_until(t):
            team = e.get("team")
            if team not in (1, 2):
                continue
            if e["type"] == "pass":
                c["attempts"][team] += 1
                c["passes" if e["completed"] else "failed"][team] += 1
            elif e["type"] == "goal":
                c["goals"][team] += 1
            elif e["type"] == "foul":
                c["fouls"][team] += 1
        return c

    # -- applying to the analysis outputs ---------------------------------------

    def hud_state(self, state: dict[str, Any] | None, t: float) -> dict[str, Any]:
        """Analytics-style frame state with score/possession/passes/fouls from the log."""
        c = self.counts(t)
        out = dict(state or {})
        out["possession_percent"] = self.possession_percent(t)
        out["possession_team"] = self.holder_at(t)
        out["score"] = {"team_1": c["goals"][1], "team_2": c["goals"][2]}
        out["passes"] = {"team_1": c["passes"][1], "team_2": c["passes"][2]}
        out["fouls"] = {"team_1": c["fouls"][1], "team_2": c["fouls"][2]}
        return out

    def team_strip(self, latest_state: dict[str, Any], t: float) -> dict[str, Any]:
        """Possession-tracker HUD state with the log's possession and pass counts."""
        c = self.counts(t)
        out = dict(latest_state)
        out["possession_percent"] = self.possession_percent(t)
        out["teams"] = [
            {
                **tm,
                "passes": c["passes"].get(tm.get("team_id"), 0),
                "losses": c["failed"].get(tm.get("team_id"), 0),
            }
            for tm in latest_state.get("teams", [])
        ]
        return out

    def match_stats(self, base: dict[str, Any] | None, t: float) -> dict[str, Any]:
        """MatchAnalytics summary with every event-derived number from the log."""
        c = self.counts(t)
        pct = self.possession_percent(t)
        sec = self.possession_sec(t)
        evts = self.events_until(t)
        out = dict(base or {"calibrated": False, "teams": {}})
        out["events_source"] = "reference_log"
        out["reference_pair"] = self.pair_id
        # Detected passes are ignored here and the log has no player IDs,
        # so there is no player-to-player pass network.
        out["pass_network"] = []
        out["pass_network_nodes"] = []
        out["pass_map"] = pass_map(evts)
        out["score"] = {"team_1": c["goals"][1], "team_2": c["goals"][2]}
        out["possession_percent"] = pct
        teams = {k: dict(v) for k, v in (out.get("teams") or {}).items()}
        for tid in (1, 2):
            tm = teams.setdefault(f"team_{tid}", {"team_id": tid})
            att = c["attempts"][tid]
            tm.update(
                possession_percent=pct[f"team_{tid}"],
                possession_sec=round(sec[tid], 1),
                passes_completed=c["passes"][tid],
                passes_attempted=att,
                pass_accuracy=round(100.0 * c["passes"][tid] / att, 1) if att else None,
                turnovers=c["failed"][tid],
                goals=c["goals"][tid],
                fouls=c["fouls"][tid],
                interceptions=0,
                tackles=0,
            )
        out["teams"] = teams
        counts: dict[str, int] = {}
        for e in evts:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
        out["event_counts"] = counts
        out["goals"] = [e for e in evts if e["type"] == "goal"]
        fouls = [e for e in evts if e["type"] == "foul"]
        out["fouls"] = {
            "team_1": c["fouls"][1],
            "team_2": c["fouls"][2],
            "total": len(fouls),
            "unattributed": 0,
            "events": fouls,
        }
        out["events"] = evts
        out["total_passes"] = c["passes"][1] + c["passes"][2]
        return out

    def possession_summary(
        self, base: dict[str, Any] | None, t: float
    ) -> dict[str, Any] | None:
        """Possession-tracker summary with possession and pass counts from the log."""
        if base is None:
            return None
        c = self.counts(t)
        out = dict(base)
        out["possession_percent"] = self.possession_percent(t)
        out["passes"] = {"team_1": c["passes"][1], "team_2": c["passes"][2]}
        out["losses"] = {"team_1": c["failed"][1], "team_2": c["failed"][2]}
        out["total_passes"] = c["passes"][1] + c["passes"][2]
        out["total_losses"] = c["failed"][1] + c["failed"][2]
        out["events_source"] = "reference_log"
        return out

    def fouls_summary(self, t: float) -> dict[str, Any]:
        c = self.counts(t)
        evts = [e for e in self.events_until(t) if e["type"] == "foul"]
        return {
            "enabled": True,
            "source": "reference_log",
            "fouls": {"team_1": c["fouls"][1], "team_2": c["fouls"][2]},
            "total": len(evts),
            "events": evts,
        }
