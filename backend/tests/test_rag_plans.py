"""Player training-plan RAG (backend/Rag_Plans).

Offline tests always run. Live tests need the built index, backend/.env.local keys
and the real embedding model:

    RAG_LIVE=1 venv/Scripts/python -m pytest tests/test_rag_plans.py --noconftest -v
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "Rag_Plans"))

import plan_config as cfg
import planner
from player_analysis import analyse
from player_data import PlayerNotFound, find_player
from rag import Chunk

SQUAD = json.loads(
    (Path(__file__).parent / "fixtures" / "players_seed.json").read_text(
        encoding="utf-8"
    )
)
live = pytest.mark.skipif(os.environ.get("RAG_LIVE") != "1", reason="set RAG_LIVE=1")


def player(**stats):
    match = {"match_date": "2026-10-03", "opponent": "x", "minutes": 90, **stats}
    return {"name": "T", "position": "Defender", "matches": [match]}


def test_metrics_are_computed_from_match_rows():
    result = analyse(
        player(
            passes_attempted=50,
            passes_completed=30,
            tackles_attempted=4,
            tackles_won=4,
            interceptions=3,
            ball_losses=2,
        )
    )
    rows = {r["key"]: r for r in result["metrics"]}
    assert rows["pass_accuracy"]["value"] == 60.0
    assert [f["area"] for f in result["focus_areas"]] == ["passing"]
    assert result["focus_areas"][0]["target"] == "Pass accuracy: 60.0% -> 71.5%"
    assert "shot_accuracy" not in rows  # not judged for defenders


def test_small_shortfall_is_not_a_focus_area():
    result = analyse(
        player(passes_attempted=100, passes_completed=80, interceptions=3)
    )  # 80% vs 83% is within 5%
    assert result["focus_areas"] == []


def test_no_minutes_or_unknown_position_is_rejected():
    with pytest.raises(ValueError):
        analyse({"name": "T", "position": "Defender", "matches": []})
    with pytest.raises(ValueError):
        analyse({**player(), "position": "Goalkeeper"})


def test_find_player():
    assert find_player("  usman   TARIQ ", SQUAD)["name"] == "Usman Tariq"
    assert find_player("daniyal", SQUAD)["name"] == "Daniyal Khan"
    for bad in ("", "Nobody", "an"):
        with pytest.raises(PlayerNotFound):
            find_player(bad, SQUAD)


FOCUS = [{"area": "passing"}]
PASSAGES = [
    (1, "passing", Chunk("Use a 30x30m area.", "a.pdf", 2, 0.8)),
    (2, "finishing", Chunk("Shoot.", "b.pdf", 1, 0.8)),
]


def reply(**drill):
    base = {
        "name": "Pairs (Passage 1)",
        "how": "Pass in a 30x30m area for 12 minutes.",
        "coaching_points": [],
        "passage": "1",
    }
    return json.dumps(
        {
            "summary": "s",
            "sessions": [{"area": "passing", "drills": [{**base, **drill}]}],
        }
    )


def test_plan_takes_source_from_index_and_flags_unstated_numbers():
    drill = planner.parse_plan(reply(), FOCUS, PASSAGES)["sessions"][0]["drills"][0]
    assert (drill["name"], drill["source"], drill["page"]) == ("Pairs", "a.pdf", 2)
    assert drill["unverified_numbers"] == ["12"]


@pytest.mark.parametrize("passage", [2, 99, None])
def test_drill_citing_another_area_or_nothing_is_rejected(passage):
    with pytest.raises(ValueError):
        planner.parse_plan(reply(passage=passage), FOCUS, PASSAGES)


def test_every_mapped_document_exists():
    assert {p.name for p in cfg.KNOWLEDGE_DIR.glob("*.pdf")} == set(cfg.DOCUMENT_AREAS)


@live
@pytest.mark.parametrize("area", list(planner.AREA_QUERIES))
def test_live_retrieval_stays_in_area_and_clears_threshold(area):
    chunks = planner.retrieve(planner.AREA_QUERIES[area], area)
    assert chunks and max(c.score for c in chunks) >= cfg.MIN_SIMILARITY
    assert all(area in cfg.DOCUMENT_AREAS[c.source] for c in chunks)


@live
@pytest.mark.parametrize("name", [p["name"] for p in SQUAD])
def test_live_plan(name):
    result = planner.create_plan(name)
    focus = result["analysis"]["focus_areas"]
    if not focus:
        assert result["plan"] is None
        return
    assert result["mode"] == "llm"
    assert len(result["plan"]["sessions"]) == min(len(focus), cfg.MAX_FOCUS_AREAS)
    drills = [d for s in result["plan"]["sessions"] for d in s["drills"]]
    assert all(f"{d['source']}, p. {d['page']}" in result["sources"] for d in drills)
    flagged = {
        d["name"]: d["unverified_numbers"] for d in drills if d["unverified_numbers"]
    }
    print(
        name,
        result["model"],
        result["seconds"],
        "s",
        len(drills),
        "drills; unstated numbers:",
        flagged,
    )
