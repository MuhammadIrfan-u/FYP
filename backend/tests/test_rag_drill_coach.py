"""Unit tests for the passing-drill RAG coach (2-player, 3-player triangle, wall).

Like test_rag_drill_feedback.py, these never touch the vector index, the
embedding model or an LLM API: ``retrieve`` and ``_generate`` are patched.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

RAG_DIR = Path(__file__).resolve().parents[1] / "Rag_Passes_Drill"
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

import config
import drill_coach as dc
import rag


def _set(s, over):
    for path, value in over.items():
        node = s
        *keys, last = path.split("__")
        for k in keys:
            node = node[k]
        node[last] = value
    return s


def _parts(stability):
    return {
        "release": 10.0,
        "pass_speed": 10.0,
        "stability": stability,
        "involvement": 10.0,
    }


def make_summary(**over):
    """A healthy 2-player drill summary, shaped like process_drill_video's output."""
    s = {
        "players": 2,
        "total_passes": 20,
        "duration_sec": 40.0,
        # One pass every 2 s (30/min), alternating, quick release and firm passes.
        "passes": [
            {
                "number": i + 1,
                "src": "LEFT" if i % 2 == 0 else "RIGHT",
                "dst": "RIGHT" if i % 2 == 0 else "LEFT",
                "timestamp": 1.0 + 2 * i,
                "hold_sec": 0.7,
                "ball_travel_sec": 0.5,
            }
            for i in range(20)
        ],
        "report": {
            "players": {
                "LEFT": {
                    "passes_made": 10,
                    "passes_received": 10,
                    "share_pct": 50.0,
                    "avg_hold_sec": 0.7,
                    "avg_ball_travel_sec": 0.5,
                },
                "RIGHT": {
                    "passes_made": 10,
                    "passes_received": 10,
                    "share_pct": 50.0,
                    "avg_hold_sec": 0.8,
                    "avg_ball_travel_sec": 0.6,
                },
            },
            "tempo": {
                "passes_per_min": 30.0,
                "avg_gap_sec": 2.0,
                "consistency_score": 80,
            },
            "rallies": {"count": 1, "longest": 20, "breakdowns": 0},
            "timeline": {
                "first_half_passes": 10,
                "second_half_passes": 10,
                "trend_pct": 0.0,
            },
            "ball_travel": {"avg_sec": 0.55, "slowest_sec": 0.9},
            "positions": {"LEFT": {"stability": 80}, "RIGHT": {"stability": 85}},
            "ratings": {
                "LEFT": {"rating": 9.0, "parts": _parts(8.0)},
                "RIGHT": {"rating": 9.0, "parts": _parts(8.5)},
            },
        },
    }
    return _set(s, over)


def make_triangle(**over):
    """A healthy 3-player triangle: L -> R -> FAR -> L, one pass every 2 s."""
    order = ["LEFT", "RIGHT", "FAR"]
    s = make_summary()
    s["players"] = 3
    s["total_passes"] = 18
    s["duration_sec"] = 36.0
    s["passes"] = [
        {
            "number": i + 1,
            "src": order[i % 3],
            "dst": order[(i + 1) % 3],
            "timestamp": 1.0 + 2 * i,
            "hold_sec": 0.7,
            "ball_travel_sec": 0.5,
        }
        for i in range(18)
    ]
    r = s["report"]
    r["players"] = {
        z: {
            "passes_made": 6,
            "passes_received": 6,
            "share_pct": 33.3,
            "avg_hold_sec": 0.7,
            "avg_ball_travel_sec": 0.5,
        }
        for z in order
    }
    r["positions"] = {z: {"stability": 80} for z in order}
    r["ratings"] = {z: {"rating": 9.0, "parts": _parts(8.0)} for z in order}
    r["triangle"] = {"full_rotations": 6, "far_involvement_pct": 66.7}
    return _set(s, over)


def make_wall(**over):
    """A healthy wall drill, shaped like process_wall_video's output."""
    s = {
        "drill": "wall",
        "players": 1,
        "total_passes": 20,
        "duration_sec": 40.0,
        "passes": [
            {
                "number": i + 1,
                "kick_time": 1.0 + 2 * i,
                "return_time": 2.0 + 2 * i,
                "return_sec": 1.0,
                "hold_sec": 0.5,
                "max_reach": 1.5,
                "wall_side": "right",
            }
            for i in range(20)
        ],
        "wall_report": {
            "reps": 20,
            "misses": 0,
            "miss_times": [],
            "success_pct": 100.0,
            "reps_per_min": 30.0,
            "best_streak": 20,
            "return": {"avg_sec": 1.0, "fastest_sec": 0.9, "slowest_sec": 1.2},
            "touch": {"avg_hold_sec": 0.5},
            "tempo": {"avg_gap_sec": 2.0, "consistency_score": 85},
            "rating": {"rating": 9.5, "parts": {}, "verdict": "excellent"},
        },
    }
    return _set(s, over)


@pytest.fixture
def patched(monkeypatch):
    calls = {"retrieve": [], "generate": []}

    def fake_retrieve(query, k=config.TOP_K, mode=None):
        calls["retrieve"].append(query)
        return [
            rag.Chunk(
                text="Pass firmly along the ground.",
                source="FIFA.pdf",
                page=i + 1,
                score=0.8,
            )
            for i in range(k)
        ]

    def fake_generate(prompt, system_prompt):
        calls["generate"].append((prompt, system_prompt))
        return (
            "Pass firmly along the ground and open your body to receive",
            "test-model",
        )

    monkeypatch.setattr(dc, "retrieve", fake_retrieve)
    monkeypatch.setattr(dc, "_generate", fake_generate)
    monkeypatch.setattr(dc, "_load_retrieval", lambda: None)  # no model / index load
    return calls


def test_spec_is_picked_from_the_summary():
    assert dc.spec_for(make_summary()) is dc.TWO_PLAYER
    assert dc.spec_for(make_triangle()) is dc.TRIANGLE
    assert dc.spec_for(make_wall()) is dc.WALL


# ---------------------------------------------------------------------------
# 2-player: weakness detection
# ---------------------------------------------------------------------------
def test_healthy_drill_is_ready_to_progress():
    assert dc.drill_weaknesses(make_summary()) == ["progress"]
    assert dc.player_weakness("LEFT", make_summary()["report"]) == "progress"


@pytest.mark.parametrize(
    ("override", "code"),
    [
        ({"report__rallies__breakdowns": 5}, "control"),
        ({"report__ball_travel__avg_sec": 1.8}, "weight"),
        ({"report__tempo__passes_per_min": 12.0}, "tempo"),
        ({"report__tempo__consistency_score": 40}, "rhythm"),
        ({"report__timeline__trend_pct": -35.0}, "fatigue"),
    ],
)
def test_team_weakness_detected(override, code):
    assert code in dc.drill_weaknesses(make_summary(**override))


def test_slow_release_by_one_player_is_a_team_weakness():
    s = make_summary()
    s["report"]["players"]["RIGHT"]["avg_hold_sec"] = 2.4
    assert dc.drill_weaknesses(s)[0] == "release"


def test_breakdowns_outrank_everything_else():
    s = make_summary(report__rallies__breakdowns=5, report__tempo__passes_per_min=10.0)
    assert dc.drill_weaknesses(s)[0] == "control"


def test_fatigue_needs_enough_passes():
    s = make_summary(total_passes=6, report__timeline__trend_pct=-50.0)
    assert "fatigue" not in dc.drill_weaknesses(s)


def test_player_weakness_is_lowest_rating_part():
    s = make_summary()
    s["report"]["ratings"]["LEFT"]["parts"].update(pass_speed=4.0, stability=6.0)
    assert dc.player_weakness("LEFT", s["report"]) == "weight"
    assert dc.player_weakness("RIGHT", s["report"]) == "progress"


def test_player_without_passes_needs_involvement():
    s = make_summary()
    s["report"]["players"]["LEFT"]["passes_made"] = 0
    assert dc.player_weakness("LEFT", s["report"]) == "involvement"


# ---------------------------------------------------------------------------
# timeline windows
# ---------------------------------------------------------------------------
def test_windows_cover_the_video_and_count_each_pass_once():
    w = dc.windows(make_summary())
    assert len(w) == 8 and w[0]["start_sec"] == 0.0 and w[-1]["end_sec"] == 40.0
    assert sum(x["passes"] for x in w) == 20
    assert {x["weakness"] for x in w} == {"progress"}


def test_window_without_passes_is_idle():
    s = make_summary()
    s["passes"] = [p for p in s["passes"] if not 10 <= p["timestamp"] < 30]
    codes = [x["weakness"] for x in dc.windows(s)]
    assert codes[5] == "idle"  # 25-30 s, trailing span 20-30 s has no passes


def test_window_with_breakdown_is_control():
    s = make_summary(report__rallies__breakdown_times=[22.0])
    codes = [x["weakness"] for x in dc.windows(s)]
    assert codes[4] == "control" and codes[5] == "control"  # spans 15-25, 20-30
    assert codes[7] == "progress"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [("ball_travel_sec", 2.0, "weight"), ("hold_sec", 2.5, "release")],
)
def test_window_pass_quality(field, value, code):
    s = make_summary()
    for p in s["passes"]:
        if p["timestamp"] >= 30:
            p[field] = value
    assert dc.windows(s)[-1]["weakness"] == code


def test_timeline_reuses_one_cue_per_weakness(patched):
    s = make_summary(report__rallies__breakdown_times=[22.0])
    out = dc.drill_coach_feedback(s, use_llm=True)
    tl = out["timeline"]
    assert len(tl) == 8 and out["window_sec"] == config.FEEDBACK_WINDOW_SEC
    assert {e["weakness"] for e in tl} == {"progress", "control"}
    # team + 2 players + 2 distinct timeline weaknesses
    assert len(patched["generate"]) == 5 and out["llm_calls"] == 5
    timeline_prompts = patched["generate"][3:]
    assert all(
        "<stats>" not in p and "Do NOT include any numbers" in sp
        for p, sp in timeline_prompts
    )
    assert {"start_sec", "end_sec", "passes", "feedback", "grounded"} <= set(tl[0])


def test_idle_windows_never_call_the_llm(patched):
    s = make_summary()
    s["passes"] = [p for p in s["passes"] if p["timestamp"] < 10]
    out = dc.drill_coach_feedback(s, use_llm=True)
    idle = [e for e in out["timeline"] if e["weakness"] == "idle"]
    assert idle and all(not e["grounded"] for e in idle)
    assert not any("No passes" in p for p, _ in patched["generate"])


# ---------------------------------------------------------------------------
# full feedback
# ---------------------------------------------------------------------------
def test_feedback_shape_and_grounding(patched):
    s = make_summary(report__ball_travel__avg_sec=1.8)
    out = dc.drill_coach_feedback(s, use_llm=True)
    assert out["drill"] == "two_player"
    assert out["focus"] == "weight" and out["grounded"] is True
    assert set(out["players"]) == {"LEFT", "RIGHT"}
    assert all(c["grounded"] for c in out["players"].values())
    # team + LEFT + RIGHT + one timeline cue (every window is "progress").
    assert out["llm_calls"] == 4 and out["model"] == "test-model"
    assert out["sources"] and all(s.startswith("FIFA.pdf, p.") for s in out["sources"])
    assert len(out["feedback"].split()) <= dc.MAX_WORDS
    # The player prompts are aimed at that player and carry only their stats.
    left_prompt, left_system = patched["generate"][1]
    assert "LEFT player" in left_system and '"player": "LEFT player"' in left_prompt


def test_offline_uses_fixed_lines(patched):
    out = dc.drill_coach_feedback(make_summary(), use_llm=False)
    assert out["grounded"] is False and out["llm_calls"] == 0
    assert out["feedback"] == dc.FOCI["progress"].fallback
    assert patched["retrieve"] == [] and patched["generate"] == []


def test_low_similarity_is_not_grounded(monkeypatch, patched):
    monkeypatch.setattr(
        dc,
        "retrieve",
        lambda q, k=5, mode=None: [
            rag.Chunk(text="x", source="a.pdf", page=1, score=0.1)
        ],
    )
    out = dc.drill_coach_feedback(make_summary(), use_llm=True)
    assert out["grounded"] is False and patched["generate"] == []


def test_provider_outage_degrades_each_cue(monkeypatch, patched):
    def down(prompt, system_prompt):
        raise RuntimeError("All LLM providers failed")

    monkeypatch.setattr(dc, "_generate", down)
    out = dc.drill_coach_feedback(make_summary(), use_llm=True)
    assert out["grounded"] is False and out["llm_calls"] == 0
    assert all(c["feedback"] for c in out["players"].values())


def test_missing_index_falls_back_without_retrying(monkeypatch, patched):
    def no_index():
        raise RuntimeError("Vector index not found")

    monkeypatch.setattr(dc, "_load_retrieval", no_index)
    out = dc.drill_coach_feedback(make_summary(), use_llm=True)
    assert out["grounded"] is False and out["llm_calls"] == 0
    assert patched["retrieve"] == [] and patched["generate"] == []


def test_too_few_passes_skips_the_llm(patched):
    out = dc.drill_coach_feedback(make_summary(total_passes=2), use_llm=True)
    assert out["feedback"] == dc.TWO_PLAYER.not_enough and out["players"] == {}
    assert out["timeline"] == []
    assert patched["generate"] == []


def test_does_not_mutate_summary(patched):
    for s in (make_summary(), make_triangle(), make_wall()):
        before = copy.deepcopy(s)
        dc.drill_coach_feedback(s, use_llm=True)
        assert s == before


# ---------------------------------------------------------------------------
# STRICT RULE: no extra players, no equipment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", [dc.TWO_PLAYER, dc.TRIANGLE, dc.WALL])
def test_system_prompt_has_the_strict_rule(spec):
    for audience in ("team", "LEFT"):
        for with_stats in (True, False):
            prompt = dc._system_prompt(spec, audience, with_stats)
            assert "STRICT RULE" in prompt and "NEVER add players" in prompt
            assert "NEVER add equipment" in prompt and spec.only in prompt


def test_cue_that_adds_players_or_equipment_is_rejected(monkeypatch, patched):
    monkeypatch.setattr(
        dc,
        "_generate",
        lambda p, sp: ("Add two passive defenders and cones to press the passer", "m"),
    )
    out = dc.drill_coach_feedback(make_summary(), use_llm=True)
    assert out["grounded"] is False and out["llm_calls"] == 0
    assert out["feedback"] == dc.FOCI["progress"].fallback


@pytest.mark.parametrize("spec", [dc.TWO_PLAYER, dc.TRIANGLE, dc.WALL])
def test_fixed_lines_follow_the_strict_rule(spec):
    for f in dc.FOCI.values():
        assert not dc.adds_people_or_equipment(f.fallback, spec), f.code


@pytest.mark.parametrize(
    ("text", "two", "tri", "wall"),
    [
        ("Pass back to your team-mate firmly.", False, False, True),
        ("Find the third player with a firm pass.", True, False, True),
        ("Strike the wall at the same spot every time.", True, True, False),
        ("Ask a partner to feed you the ball.", False, False, True),
        ("Add a defender between you.", True, True, True),
        ("Set up two cones as a gate.", True, True, True),
    ],
)
def test_forbidden_words_depend_on_the_drill(text, two, tri, wall):
    assert dc.adds_people_or_equipment(text, dc.TWO_PLAYER) is two
    assert dc.adds_people_or_equipment(text, dc.TRIANGLE) is tri
    assert dc.adds_people_or_equipment(text, dc.WALL) is wall


# ---------------------------------------------------------------------------
# 3-player triangle
# ---------------------------------------------------------------------------
def test_healthy_triangle_is_ready_to_progress():
    assert dc.drill_weaknesses(make_triangle()) == ["progress"]


def test_far_player_left_out_is_a_distribution_weakness():
    s = make_triangle(report__triangle__far_involvement_pct=30.0)
    assert dc.drill_weaknesses(s) == ["distribution"]


def test_involvement_counts_only_in_the_triangle():
    tri = make_triangle()
    tri["report"]["ratings"]["FAR"]["parts"]["involvement"] = 4.0
    assert dc.player_weakness("FAR", tri["report"], dc.TRIANGLE) == "involvement"
    pair = make_summary()
    pair["report"]["ratings"]["LEFT"]["parts"]["involvement"] = 4.0
    assert dc.player_weakness("LEFT", pair["report"], dc.TWO_PLAYER) == "progress"


def test_triangle_feedback_has_a_cue_per_player(patched):
    out = dc.drill_coach_feedback(make_triangle(), use_llm=True)
    assert out["drill"] == "triangle"
    assert set(out["players"]) == {"LEFT", "RIGHT", "FAR"}
    assert out["stats"]["far_player_involvement_pct"] == 66.7
    # main + LEFT + RIGHT + FAR + one timeline cue
    assert out["llm_calls"] == 5
    system = patched["generate"][0][1]
    assert "three players" in system and "a fourth player" in system


# ---------------------------------------------------------------------------
# wall drill (single player)
# ---------------------------------------------------------------------------
def test_healthy_wall_drill_is_ready_to_progress():
    assert dc.drill_weaknesses(make_wall()) == ["progress"]


@pytest.mark.parametrize(
    ("override", "code"),
    [
        ({"wall_report__success_pct": 60.0}, "accuracy"),
        ({"wall_report__return__avg_sec": 2.6}, "weight"),
        ({"wall_report__touch__avg_hold_sec": 1.8}, "release"),
        ({"wall_report__reps_per_min": 8.0}, "tempo"),
        ({"wall_report__tempo__consistency_score": 30}, "rhythm"),
    ],
)
def test_wall_weakness_detected(override, code):
    assert code in dc.drill_weaknesses(make_wall(**override))


def test_wall_misses_mark_the_timeline():
    s = make_wall(wall_report__miss_times=[22.0])
    codes = [x["weakness"] for x in dc.windows(s)]
    assert codes[4] == "accuracy" and codes[5] == "accuracy"
    assert codes[0] == "progress"
    assert sum(x["passes"] for x in dc.windows(s)) == 20


def test_slow_wall_return_marks_the_timeline():
    s = make_wall()
    for r in s["passes"]:
        if r["kick_time"] >= 30:
            r["return_sec"] = 2.8
    assert dc.windows(s)[-1]["weakness"] == "weight"


def test_wall_feedback_speaks_to_the_one_player(patched):
    out = dc.drill_coach_feedback(
        make_wall(wall_report__success_pct=60.0), use_llm=True
    )
    assert out["drill"] == "wall" and out["focus"] == "accuracy"
    assert out["players"] == {}  # one player: the main sentence is theirs
    assert out["stats"]["misses"] == 0 and out["stats"]["success_pct"] == 60.0
    assert len(out["timeline"]) == 8
    # main + one timeline cue; no per-player calls
    assert out["llm_calls"] == 2
    system = patched["generate"][0][1]
    assert "one player, one ball and the wall" in system
    assert "speak to them directly as 'you'" in system


def test_wall_too_few_reps(patched):
    out = dc.drill_coach_feedback(make_wall(total_passes=1), use_llm=True)
    assert out["feedback"] == dc.WALL.not_enough and patched["generate"] == []


# ---------------------------------------------------------------------------
# wiring into the drill job
# ---------------------------------------------------------------------------
def test_drill_job_attaches_coach_feedback(tmp_path):
    from app.services.drill_jobs import start_drill_job
    from drills.passing_drill import DrillConfig

    video = tmp_path / "d.mp4"
    video.write_bytes(b"video")
    root = tmp_path / "drills"
    seen = []

    def fake_process(path, out_dir, cfg, model, *a):
        out_dir.mkdir(parents=True)
        summary = {"players": 2, "total_passes": 0, "passes": []}
        (out_dir / "drill_summary.json").write_text(json.dumps(summary))
        (out_dir / "drill_annotated.mp4").write_bytes(b"v")
        return summary

    def feedback(summary):
        seen.append(summary)
        return {"feedback": "Keep it moving.", "players": {}}

    def run(fn):
        return start_drill_job(
            video,
            root,
            "/x",
            DrillConfig(),
            model_loader=lambda p: None,
            run_async=False,
            process_fn=fake_process,
            feedback_fn=fn,
        )

    job = run(feedback)
    assert job["status"] == "completed" and job["stage"] is None
    assert job["summary"]["coach_feedback"]["feedback"] == "Keep it moving."
    saved = json.loads((root / job["job_id"] / "drill_summary.json").read_text())
    assert saved["coach_feedback"]["feedback"] == "Keep it moving."

    # A cache hit reuses the stored feedback instead of generating it again.
    again = run(feedback)
    assert again["from_cache"] and len(seen) == 1
    assert again["summary"]["coach_feedback"]["feedback"] == "Keep it moving."


def test_failing_feedback_never_fails_the_drill(tmp_path):
    from app.services.drill_jobs import start_drill_job
    from drills.passing_drill import DrillConfig

    video = tmp_path / "d.mp4"
    video.write_bytes(b"video")

    def fake_process(path, out_dir, cfg, model, *a):
        out_dir.mkdir(parents=True)
        return {"players": 2, "total_passes": 0, "passes": []}

    def boom(summary):
        raise ValueError("index missing")

    job = start_drill_job(
        video,
        tmp_path / "drills",
        "/x",
        DrillConfig(),
        model_loader=lambda p: None,
        run_async=False,
        use_cache=False,
        process_fn=fake_process,
        feedback_fn=boom,
    )
    assert job["status"] == "completed"
    assert "coach_feedback" not in job["summary"]
