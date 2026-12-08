"""Unit tests for the passing-drill RAG feedback (backend/Rag_Passes_Drill).

These tests deliberately touch neither the vector index, the embedding model nor
the Gemini API: ``retrieve`` and ``_generate`` are patched, so the suite runs in
CI with only requirements-test.txt installed.
"""

import os
import sys
import time
from pathlib import Path

import pytest

RAG_DIR = Path(__file__).resolve().parents[1] / "Rag_Passes_Drill"
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

import config
import drill_feedback as df
import rag


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def event(from_player, to_player, start, end, **kw):
    e = {
        "from_player": from_player,
        "to_player": to_player,
        "start_time": start,
        "end_time": end,
    }
    e.update(kw)
    return e


def chunk(text="Play firm passes along the ground.", page=1, score=0.80):
    return rag.Chunk(text=text, source="FIFA.pdf", page=page, score=score)


@pytest.fixture
def patched(monkeypatch):
    """Patch retrieval + generation; return a dict recording the calls made."""
    calls = {"retrieve": [], "generate": []}

    def fake_retrieve(query, k=config.TOP_K, mode=None):
        calls["retrieve"].append(query)
        return [chunk(page=i + 1) for i in range(k)]

    def fake_generate(prompt, system_prompt=df.SYSTEM_PROMPT):
        calls["generate"].append(prompt)
        return (
            "Move the ball quicker and offer a wider supporting angle now",
            "gemini-test",
        )

    monkeypatch.setattr(df, "retrieve", fake_retrieve)
    monkeypatch.setattr(df, "_generate", fake_generate)
    return calls


# ---------------------------------------------------------------------------
# drill_stats
# ---------------------------------------------------------------------------
def test_drill_stats_empty():
    s = df.drill_stats([], 30.0)
    assert s["total_passes"] == 0
    assert s["passes_per_minute"] == 0.0
    assert "avg_ball_travel_sec" not in s


def test_drill_stats_basic_arithmetic():
    events = [event(1, 2, 0.0, 1.0), event(2, 3, 3.0, 4.0), event(3, 1, 6.0, 8.0)]
    s = df.drill_stats(events, 60.0)
    assert s["total_passes"] == 3
    assert s["passes_per_minute"] == 3.0
    # travel times 1.0, 1.0, 2.0
    assert s["avg_ball_travel_sec"] == pytest.approx(1.33, abs=0.01)
    assert s["slowest_ball_travel_sec"] == 2.0
    # gaps between consecutive passes: 3-1=2, 6-4=2
    assert s["avg_time_between_passes_sec"] == 2.0
    assert s["players_involved"] == 3
    assert s["share_of_most_used_connection_pct"] == pytest.approx(33.3, abs=0.1)


def test_drill_stats_pass_length_prefers_pitch_metres():
    events = [
        event(
            1,
            2,
            0.0,
            1.0,
            from_pitch=[0.0, 0.0],
            to_pitch=[3.0, 4.0],
            from_xy=[0.0, 0.0],
            to_xy=[0.1, 0.0],
        )
    ]
    s = df.drill_stats(events, 60.0)
    assert s["avg_pass_length_m"] == 5.0
    assert "avg_pass_length_frame_fraction" not in s


def test_drill_stats_pass_length_falls_back_to_frame_fraction():
    events = [event(1, 2, 0.0, 1.0, from_xy=[0.0, 0.0], to_xy=[0.3, 0.4])]
    s = df.drill_stats(events, 60.0)
    assert s["avg_pass_length_frame_fraction"] == 0.5
    assert "avg_pass_length_m" not in s


# ---------------------------------------------------------------------------
# weakness detection
# ---------------------------------------------------------------------------
def test_slow_tempo_detected():
    codes = [w.code for w in df.detect_weaknesses({"passes_per_minute": 4.0})]
    assert "tempo" in codes


def test_heavy_pass_weight_detected():
    stats = {
        "passes_per_minute": 20.0,
        "avg_ball_travel_sec": 2.5,
        "players_involved": 6,
        "share_of_most_used_connection_pct": 15.0,
    }
    assert [w.code for w in df.detect_weaknesses(stats)] == ["weight"]


def test_slow_first_touch_detected():
    stats = {
        "passes_per_minute": 20.0,
        "avg_time_between_passes_sec": 3.0,
        "players_involved": 6,
        "share_of_most_used_connection_pct": 15.0,
    }
    assert [w.code for w in df.detect_weaknesses(stats)] == ["first_touch"]


def test_narrow_distribution_detected_by_share_or_player_count():
    dominated = {
        "passes_per_minute": 20.0,
        "share_of_most_used_connection_pct": 80.0,
        "players_involved": 4,
    }
    two_players = {
        "passes_per_minute": 20.0,
        "players_involved": 2,
        "share_of_most_used_connection_pct": 10.0,
    }
    assert [w.code for w in df.detect_weaknesses(dominated)] == ["distribution"]
    assert [w.code for w in df.detect_weaknesses(two_players)] == ["distribution"]


def test_healthy_drill_is_ready_to_progress():
    stats = {
        "passes_per_minute": 25.0,
        "avg_ball_travel_sec": 0.6,
        "avg_time_between_passes_sec": 0.8,
        "players_involved": 6,
        "share_of_most_used_connection_pct": 20.0,
    }
    assert [w.code for w in df.detect_weaknesses(stats)] == ["progress"]


def test_build_query_lists_every_weakness():
    stats = {"passes_per_minute": 2.0, "avg_ball_travel_sec": 3.0}
    q = df.build_query(stats)
    assert q.startswith("Passing and receiving drill coaching points: ")
    assert "increase passing tempo" in q
    assert "pass weight" in q


# ---------------------------------------------------------------------------
# windowing
# ---------------------------------------------------------------------------
def test_windows_zero_duration_is_empty():
    assert df.windows([event(1, 2, 0.0, 1.0)], 0.0) == []


def test_windows_cover_the_whole_video():
    w = df.windows([], 12.0, window_sec=5.0, span_sec=10.0)
    assert [(x["start_sec"], x["end_sec"]) for x in w] == [
        (0.0, 5.0),
        (5.0, 10.0),
        (10.0, 12.0),
    ]


def test_window_counts_only_passes_inside_it():
    events = [event(1, 2, 0.5, 1.0), event(2, 3, 6.0, 6.5), event(3, 1, 7.0, 7.5)]
    w = df.windows(events, 10.0, window_sec=5.0, span_sec=10.0)
    assert [x["passes"] for x in w] == [1, 2]
    # the second window is scored on the trailing 10 s, so it sees all three
    assert w[1]["passes_in_span"] == 3


def test_window_without_passes_is_idle():
    events = [event(1, 2, 0.5, 1.0)]
    w = df.windows(events, 30.0, window_sec=5.0, span_sec=10.0)
    assert w[0]["weakness"] != df.IDLE.code
    # by 20-25 s the trailing 10 s span holds no passes at all
    assert w[-1]["weakness"] == df.IDLE.code


def test_span_is_never_shorter_than_the_window():
    w = df.windows([], 10.0, window_sec=5.0, span_sec=2.0)
    assert w[0]["span_start_sec"] == 0.0
    assert (
        w[1]["span_start_sec"] == 0.0 or w[1]["end_sec"] - w[1]["span_start_sec"] >= 5.0
    )


# ---------------------------------------------------------------------------
# output cleaning
# ---------------------------------------------------------------------------
def test_clean_caps_word_count():
    long = " ".join(["word"] * 40)
    out = df._clean(long)
    assert len(out.split()) == df.MAX_WORDS
    assert out.endswith(".")


def test_clean_strips_markdown_and_extra_lines():
    assert df._clean("**Play quicker** now\nsecond line") == "Play quicker now"


def test_clean_handles_empty():
    assert df._clean("   ") == ""


# ---------------------------------------------------------------------------
# similarity gate
# ---------------------------------------------------------------------------
def test_grounded_chunks_refuses_below_threshold(monkeypatch):
    monkeypatch.setattr(
        df,
        "retrieve",
        lambda q, k=5, mode=None: [chunk(score=config.SIMILARITY_THRESHOLD - 0.1)],
    )
    assert df.grounded_chunks("anything", 5) == []


def test_grounded_chunks_accepts_best_score_anywhere_in_the_set(monkeypatch):
    # a lexical hit can rank first with a lower cosine than a later chunk
    monkeypatch.setattr(
        df,
        "retrieve",
        lambda q, k=5, mode=None: [
            chunk(score=0.30),
            chunk(score=config.SIMILARITY_THRESHOLD + 0.1),
        ],
    )
    assert len(df.grounded_chunks("anything", 5)) == 2


# ---------------------------------------------------------------------------
# drill_feedback end to end (retrieval + generation patched)
# ---------------------------------------------------------------------------
def test_no_passes_short_circuits(patched):
    out = df.drill_feedback([], 30.0)
    assert out["feedback"] == df.NO_PASSES_FEEDBACK
    assert out["timeline"] == []
    assert out["llm_calls"] == 0
    assert patched["generate"] == []


def test_timeline_has_one_entry_per_window(patched):
    events = [event(1, 2, 0.5, 1.0), event(2, 3, 6.0, 6.5)]
    out = df.drill_feedback(events, 20.0, use_llm=True)
    assert out["window_sec"] == config.FEEDBACK_WINDOW_SEC
    assert len(out["timeline"]) == 4  # 20 s / 5 s
    assert [e["start_sec"] for e in out["timeline"]] == [0.0, 5.0, 10.0, 15.0]
    for entry in out["timeline"]:
        assert entry["feedback"]
        assert entry["label"]
        assert entry["weakness"] in df.BY_CODE


def test_cues_are_generated_once_per_weakness_not_once_per_window(patched):
    """The cost claim: 5 s windows must not mean one Gemini call per window."""
    events = [event(1, 2, t, t + 0.4) for t in range(0, 120, 3)]
    out = df.drill_feedback(events, 120.0, use_llm=True)
    assert len(out["timeline"]) == 24  # 120 s / 5 s windows
    distinct = {e["weakness"] for e in out["timeline"] if e["weakness"] != df.IDLE.code}
    # one call for the whole-drill sentence + one per distinct weakness class
    assert len(patched["generate"]) == 1 + len(distinct)
    assert out["llm_calls"] == len(patched["generate"])
    assert len(patched["generate"]) < len(out["timeline"])


def test_idle_windows_cost_no_llm_call(patched):
    events = [event(1, 2, 0.5, 1.0)]
    out = df.drill_feedback(events, 60.0, use_llm=True)
    idle = [e for e in out["timeline"] if e["weakness"] == df.IDLE.code]
    assert idle, "a 60 s video with one early pass must contain idle windows"
    assert all(e["feedback"] == df.IDLE_FEEDBACK for e in idle)
    assert all(e["grounded"] is False for e in idle)
    assert all(df.IDLE_FEEDBACK not in p for p in patched["generate"])


def test_offline_mode_makes_no_llm_call_and_is_flagged_ungrounded(patched):
    events = [event(1, 2, 0.5, 1.0), event(2, 3, 6.0, 6.5)]
    out = df.drill_feedback(events, 20.0, use_llm=False)
    assert patched["generate"] == []
    assert out["llm_calls"] == 0
    assert out["grounded"] is False
    assert out["sources"] == []
    assert all(e["grounded"] is False for e in out["timeline"])
    fallbacks = {w.fallback for w in df.BY_CODE.values()}
    assert all(e["feedback"] in fallbacks for e in out["timeline"])


def test_weak_retrieval_falls_back_without_calling_the_llm(monkeypatch):
    generated = []
    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.10)])
    monkeypatch.setattr(
        df,
        "_generate",
        lambda p, s=df.SYSTEM_PROMPT: (generated.append(p), ("x", "m"))[1],
    )
    out = df.drill_feedback([event(1, 2, 0.5, 1.0)], 10.0, use_llm=True)
    assert generated == []
    assert out["grounded"] is False
    assert out["llm_calls"] == 0


def test_legacy_keys_are_preserved(patched):
    """app/services/drill_feedback.py and the frontend rely on these four keys."""
    out = df.drill_feedback([event(1, 2, 0.5, 1.0)], 10.0, use_llm=True)
    for key in ("feedback", "stats", "sources", "model"):
        assert key in out
    assert isinstance(out["sources"], list)
    assert out["model"] == "gemini-test"


def test_timeline_can_be_disabled(patched):
    out = df.drill_feedback([event(1, 2, 0.5, 1.0)], 10.0, use_llm=True, timeline=False)
    assert out["timeline"] == []
    assert len(patched["generate"]) == 1


# ---------------------------------------------------------------------------
# rag helpers that need no index
# ---------------------------------------------------------------------------
def test_bm25_ranks_the_lexically_matching_chunk_first():
    docs = [
        "players should open up their bodies and play on the half-turn",
        "friction on the ground is greater than air resistance",
        "mark out a thirty metre square area",
    ]
    bm = rag.BM25([rag._tokenize(d) for d in docs])
    scores = bm.scores("play on the half-turn with an open body")
    assert scores[0] == max(scores)
    assert scores[0] > 0


def test_bm25_unknown_terms_score_zero():
    bm = rag.BM25([rag._tokenize("passing and receiving")])
    assert bm.scores("quantum chromodynamics") == [0.0]


def test_citation_parsing():
    text = (
        "Scan before receiving (Source: FIFA_plan.pdf, p. 1). "
        "Pass firmly (Source: physics_notes.pdf, p. 14)."
    )
    assert rag.citations(text) == [("FIFA_plan.pdf", 1), ("physics_notes.pdf", 14)]


def test_citation_parsing_ignores_prose_without_citations():
    assert rag.citations("Just advice with no reference at all.") == []


def test_chunk_text_respects_size_and_overlap():
    pytest.importorskip("fitz")
    import ingest

    text = ". ".join(
        f"sentence number {i} about passing and receiving drills" for i in range(200)
    )
    chunks = ingest.chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    assert all(len(c) >= config.MIN_CHUNK_CHARS for c in chunks)


def test_detect_section_finds_headings():
    pytest.importorskip("fitz")
    import ingest

    assert (
        ingest.detect_section("PART 2: POSSESSION GAME (4V4+3) This game")
        == "PART 2: POSSESSION GAME (4V4+3)"
    )
    assert (
        ingest.detect_section("SESSION FOUR WHAT MAKES A GOOD PASS? Resources")
        == "SESSION FOUR WHAT MAKES A GOOD PASS?"
    )
    assert ingest.detect_section("contents introduction 2 overview") == ""


# ---------------------------------------------------------------------------
# resilience: the timeline makes several calls, so one outage must not lose all
# ---------------------------------------------------------------------------
def test_transient_gemini_outage_degrades_to_fallback_cues(monkeypatch):
    """A 503/504 on every model is observed in practice; it must not fail the job."""

    def boom(prompt, system_prompt=df.SYSTEM_PROMPT, max_tokens=config.CUE_MAX_TOKENS):
        raise RuntimeError(
            "All Gemini models failed; last error: 504 DEADLINE_EXCEEDED"
        )

    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.85)])
    monkeypatch.setattr(df, "_generate", boom)

    events = [event(1, 2, 0.5, 1.0), event(2, 3, 6.0, 6.5)]
    out = df.drill_feedback(events, 20.0, use_llm=True)

    assert out["grounded"] is False
    assert out["llm_calls"] == 0
    assert out["feedback"]  # a fixed coaching line, not an exception
    assert len(out["timeline"]) == 4
    assert all(e["grounded"] is False for e in out["timeline"])
    assert all(e["feedback"] for e in out["timeline"])


def test_configuration_errors_still_propagate(monkeypatch):
    """A bad key is a bug to surface, not a transient outage to paper over."""

    def denied(
        prompt, system_prompt=df.SYSTEM_PROMPT, max_tokens=config.CUE_MAX_TOKENS
    ):
        raise PermissionError("403 PERMISSION_DENIED")

    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.85)])
    monkeypatch.setattr(df, "_generate", denied)
    with pytest.raises(PermissionError):
        df.drill_feedback([event(1, 2, 0.5, 1.0)], 10.0, use_llm=True)


def test_generation_budget_stops_calling_the_api(monkeypatch):
    """Once the wall-clock budget is spent, remaining cues must not call Gemini."""
    monkeypatch.setattr(config, "FEEDBACK_BUDGET_S", 0.0)
    calls = []
    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.85)])
    monkeypatch.setattr(
        df,
        "_generate",
        lambda p, s=df.SYSTEM_PROMPT, max_tokens=config.CUE_MAX_TOKENS: (
            calls.append(p),
            ("Play quicker and offer a better angle to receive the ball now", "m"),
        )[1],
    )
    events = [event(1, 2, 0.5, 1.0), event(2, 3, 6.0, 6.5)]
    out = df.drill_feedback(events, 20.0, use_llm=True)
    # the whole-drill sentence is attempted, the per-window cues are not
    assert len(calls) == 1
    assert all(e["grounded"] is False for e in out["timeline"])


# ---------------------------------------------------------------------------
# provider chain: Gemini models, then Groq models
# ---------------------------------------------------------------------------
# Provider-chain tests need the local LLM setup (google-genai and the keys in
# backend/.env.local), which the GitHub CI runner does not have.
local_only = pytest.mark.skipif(
    os.environ.get("CI") == "true", reason="needs local LLM setup; skipped in CI"
)


@pytest.fixture
def both_providers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-test")
    monkeypatch.setattr(config, "LLM_FALLBACK_MODELS", [])
    monkeypatch.setattr(config, "GROQ_MODELS", ["groq-a", "groq-b"])


def _http_error(status):
    import httpx

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.HTTPStatusError(
        f"HTTP {status}",
        request=request,
        response=httpx.Response(status, request=request),
    )


def _timeout():
    import httpx

    return httpx.TimeoutException("deadline exceeded")


@local_only
def test_groq_takes_over_when_gemini_is_overloaded(both_providers, monkeypatch):
    """The observed failure: Gemini 503s on every model, Groq answers instead."""

    def gemini_down(model, prompt, system, tokens):
        raise _timeout()

    monkeypatch.setattr(rag, "_gemini_once", gemini_down)
    monkeypatch.setattr(rag, "_groq_once", lambda m, p, s, t: "from groq")
    text, label = rag.generate_text("p", "s", 64)
    assert text == "from groq"
    assert (
        label == "groq:groq-a"
    )  # prefixed so the caller knows which provider answered


@local_only
def test_groq_model_list_is_walked_in_order(both_providers, monkeypatch):
    tried = []

    def gemini_down(model, prompt, system, tokens):
        raise _timeout()

    def groq(model, prompt, system, tokens):
        tried.append(model)
        if model == "groq-a":
            raise _http_error(503)
        return "second groq model"

    monkeypatch.setattr(rag, "_gemini_once", gemini_down)
    monkeypatch.setattr(rag, "_groq_once", groq)
    text, label = rag.generate_text("p", "s", 64)
    assert tried == ["groq-a", "groq-b"]
    assert (text, label) == ("second groq model", "groq:groq-b")


@local_only
def test_bad_groq_key_is_raised_not_swallowed(both_providers, monkeypatch):
    def gemini_down(model, prompt, system, tokens):
        raise _timeout()

    def groq_unauthorised(model, prompt, system, tokens):
        raise _http_error(401)

    monkeypatch.setattr(rag, "_gemini_once", gemini_down)
    monkeypatch.setattr(rag, "_groq_once", groq_unauthorised)
    import httpx

    with pytest.raises(httpx.HTTPStatusError):
        rag.generate_text("p", "s", 64)


@local_only
def test_every_provider_down_raises_runtime_error(both_providers, monkeypatch):
    def down(model, prompt, system, tokens):
        raise _timeout()

    monkeypatch.setattr(rag, "_gemini_once", down)
    monkeypatch.setattr(rag, "_groq_once", down)
    with pytest.raises(RuntimeError, match="All LLM providers failed"):
        rag.generate_text("p", "s", 64)


@local_only
def test_groq_only_setup_skips_gemini_entirely(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setattr(config, "GROQ_MODELS", ["groq-a"])
    monkeypatch.setattr(
        rag, "_gemini_once", lambda m, p, s, t: pytest.fail("Gemini has no key")
    )
    monkeypatch.setattr(rag, "_groq_once", lambda m, p, s, t: "groq only")
    assert rag.generate_text("p", "s", 64) == ("groq only", "groq:groq-a")
    assert rag.has_llm_credentials() is True
    assert rag.has_gemini_credentials() is False


def test_empty_generation_is_not_reported_as_grounded(monkeypatch):
    """Observed with gpt-oss: reasoning consumed max_tokens, content came back ''."""
    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.85)])
    monkeypatch.setattr(
        df,
        "_generate",
        lambda p, s=df.SYSTEM_PROMPT, max_tokens=config.CUE_MAX_TOKENS: ("", "m"),
    )
    out = df.drill_feedback([event(1, 2, 0.5, 1.0)], 10.0, use_llm=True)
    assert out["grounded"] is False
    assert out["model"] is None
    assert out["sources"] == []
    assert out["llm_calls"] == 0
    assert all(e["grounded"] is False for e in out["timeline"])


@local_only
def test_empty_provider_response_fails_over_to_the_next_model(
    both_providers, monkeypatch
):
    monkeypatch.setattr(rag, "_gemini_once", lambda m, p, s, t: "")
    monkeypatch.setattr(rag, "_groq_once", lambda m, p, s, t: "groq answered")
    assert rag.generate_text("p", "s", 64) == ("groq answered", "groq:groq-a")


@local_only
def test_all_providers_empty_raises(both_providers, monkeypatch):
    monkeypatch.setattr(rag, "_gemini_once", lambda m, p, s, t: "")
    monkeypatch.setattr(rag, "_groq_once", lambda m, p, s, t: "   ")
    with pytest.raises(RuntimeError, match="empty response"):
        rag.generate_text("p", "s", 64)


# ---------------------------------------------------------------------------
# FeedbackSession: progressive per-window feedback during processing
# ---------------------------------------------------------------------------
def _busy_events(n=15, step=4.0, travel=1.8):
    return [
        event(1 + i % 3, 1 + (i + 1) % 3, i * step, i * step + travel) for i in range(n)
    ]


def test_session_update_does_not_block_on_generation(monkeypatch):
    """The point of the session: chunk playback must not wait for the LLM."""
    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.85)])

    def slow(prompt, system_prompt):
        time.sleep(2.0)
        return "move the ball on quicker and support from a wider angle", "m"

    monkeypatch.setattr(df, "_try_generate", slow)
    session = df.FeedbackSession(use_llm=True)
    try:
        started = time.monotonic()
        payload = session.update(_busy_events(6), 20.0)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, f"update() blocked for {elapsed:.1f}s"
        assert payload["partial"] is True
        assert len(payload["timeline"]) == 4
        # every window is usable straight away, carrying its fixed line for now
        assert all(e["feedback"] for e in payload["timeline"])
        assert all(e["grounded"] is False for e in payload["timeline"])
    finally:
        session._pool.shutdown(wait=True)


def test_session_backpatches_cues_once_generation_lands(patched):
    session = df.FeedbackSession(use_llm=True)
    events = _busy_events(6)
    session.update(events, 20.0)  # queues generation, does not wait

    session._pool.shutdown(wait=True)  # let the worker finish
    second = session.update(events, 20.0)

    assert any(e["grounded"] for e in second["timeline"]), "cue never arrived"
    grounded = [e for e in second["timeline"] if e["grounded"]]
    assert all(e["sources"] for e in grounded)
    assert second["llm_calls"] >= 1


def test_session_generates_each_weakness_once_across_many_updates(patched):
    session = df.FeedbackSession(use_llm=True)
    events = _busy_events(15)
    try:
        for upto in (5.0, 10.0, 20.0, 40.0, 60.0):  # five chunk completions
            session.update(events, upto)
        session._pool.shutdown(wait=True)
        payload = session.update(events, 60.0)
    finally:
        pass
    distinct = {
        e["weakness"] for e in payload["timeline"] if e["weakness"] != df.IDLE.code
    }
    # one call per distinct weakness, no matter how many polls happened
    assert len(patched["generate"]) == len(distinct)
    assert len(patched["generate"]) < len(payload["timeline"])


def test_session_finish_adds_the_whole_drill_sentence(patched):
    session = df.FeedbackSession(use_llm=True)
    events = _busy_events(15)
    session.update(events, 30.0)
    final = session.finish(events, 60.0)
    assert final["partial"] is False
    assert final["grounded"] is True
    assert final["model"]
    assert final["sources"]
    assert len(final["timeline"]) == 12  # 60 s / 5 s


def test_session_finish_does_not_submit_to_the_closed_pool(monkeypatch):
    """Regression: finish() rebuilds the timeline after shutting the pool down."""
    monkeypatch.setattr(
        df, "retrieve", lambda q, k=5, mode=None: []
    )  # no cue ever caches
    session = df.FeedbackSession(use_llm=True)
    events = _busy_events(6)
    session.update(events, 20.0)
    final = session.finish(events, 20.0)  # must not raise RuntimeError
    assert final["partial"] is False
    assert all(e["grounded"] is False for e in final["timeline"])


def test_session_with_no_passes_reports_it_and_makes_no_calls(patched):
    session = df.FeedbackSession(use_llm=True)
    payload = session.update([], 10.0)
    final = session.finish([], 10.0)
    assert payload["feedback"] == df.NO_PASSES_FEEDBACK
    assert final["feedback"] == df.NO_PASSES_FEEDBACK
    assert final["llm_calls"] == 0
    assert patched["generate"] == []


def test_session_offline_uses_fixed_lines_only(patched):
    session = df.FeedbackSession(use_llm=False)
    events = _busy_events(6)
    final = session.finish(events, 20.0)
    assert patched["generate"] == []
    assert final["grounded"] is False
    assert final["llm_calls"] == 0
    fallbacks = {w.fallback for w in df.BY_CODE.values()}
    assert all(e["feedback"] in fallbacks for e in final["timeline"])


def test_session_cue_failure_is_contained_to_the_worker_thread(monkeypatch):
    """A crash while generating a cue must not escape into the video job.

    ``finish()`` runs the whole-drill call on the caller's thread, where a
    non-transient error is meant to propagate - the video worker logs it - so
    the containment property is tested on the background path only.
    """
    monkeypatch.setattr(df, "retrieve", lambda q, k=5, mode=None: [chunk(score=0.85)])

    def boom(prompt, system_prompt):
        raise ValueError("kaboom")

    monkeypatch.setattr(df, "_try_generate", boom)
    session = df.FeedbackSession(use_llm=True)
    events = _busy_events(6)
    session.update(events, 20.0)  # schedules the cue that will crash
    session._pool.shutdown(wait=True)
    payload = session.update(events, 20.0)  # must still serve a timeline
    assert len(payload["timeline"]) == 4
    assert all(e["feedback"] for e in payload["timeline"])
    assert all(e["grounded"] is False for e in payload["timeline"])
    assert payload["llm_calls"] == 0
