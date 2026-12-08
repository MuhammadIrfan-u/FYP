r"""Live answer-quality and latency tests for the passing-drill RAG.

Unlike test_rag_drill_feedback.py (everything patched), these use the real vector
index, embedding model and LLM providers. They are skipped unless asked for:

    cd backend
    RAG_LIVE=1 venv/Scripts/python -m pytest tests/test_rag_quality.py --noconftest -v        (bash)
    $env:RAG_LIVE=1; venv\Scripts\python -m pytest tests/test_rag_quality.py --noconftest -v  (PowerShell)

--noconftest is required: conftest.py replaces torch with a mock, which breaks
the real embedding model.

Keys are read from backend/.env.local. Measured values are written to
RAG_REPORT (default: rag_quality_report.json in the system temp folder).

The pass events are synthetic, one drill per weakness class, so the results
measure the RAG step only, not the pass detector. Whether the advice is useful
to a player or coach cannot be tested here; the sentences are saved for review.
"""

import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import pytest

if os.environ.get("RAG_LIVE") != "1":
    pytest.skip("live RAG tests: set RAG_LIVE=1", allow_module_level=True)

RAG_DIR = Path(__file__).resolve().parents[1] / "Rag_Passes_Drill"
sys.path.insert(0, str(RAG_DIR))

import config
import drill_feedback as df
import evaluate
import rag

REPORT = Path(
    os.environ.get(
        "RAG_REPORT", Path(tempfile.gettempdir()) / "rag_quality_report.json"
    )
)
RUNS = int(os.environ.get("RAG_RUNS", "3"))
# Pause between LLM-backed cases so provider rate limits do not dominate; not timed.
PAUSE_S = float(os.environ.get("RAG_PAUSE_S", "20"))


@pytest.fixture(autouse=True)
def save_progress():
    """Write the report after every test, so an interrupted run keeps its numbers."""
    yield
    REPORT.write_text(json.dumps(METRICS, indent=2), encoding="utf-8")


def _drill(n, every, travel, players):
    """n passes, one starting every `every` seconds, cycling through `players`."""
    return [
        {
            "from_player": players[i % len(players)],
            "to_player": players[(i + 1) % len(players)],
            "start_time": i * every,
            "end_time": i * every + travel,
        }
        for i in range(n)
    ]


# name -> (events, duration_sec, expected first weakness)
SCENARIOS = {
    "slow_tempo": (_drill(5, 12.0, 1.0, [1, 2, 3]), 60.0, "tempo"),
    "weak_pass": (_drill(20, 3.0, 2.2, [1, 2, 3]), 60.0, "weight"),
    "slow_first_touch": (_drill(14, 4.2, 1.0, [1, 2, 3]), 60.0, "first_touch"),
    "two_players": (_drill(30, 2.0, 0.8, [1, 2]), 60.0, "distribution"),
    "good_drill": (_drill(30, 2.0, 0.8, [1, 2, 3, 4]), 60.0, "progress"),
}

METRICS: dict = {}


def _summary(values):
    if not values:
        return None
    v = sorted(values)
    return {
        "n": len(v),
        "median_s": round(statistics.median(v), 2),
        "mean_s": round(statistics.fmean(v), 2),
        "p95_s": round(v[min(len(v) - 1, round(0.95 * (len(v) - 1)))], 2),
        "min_s": round(v[0], 2),
        "max_s": round(v[-1], 2),
    }


@pytest.fixture(scope="module", autouse=True)
def environment():
    """Use a throw-away copy of the index, warm up, and write the report at the end."""
    tmp = Path(tempfile.mkdtemp(prefix="rag_idx_"))
    shutil.copytree(config.CHROMA_DIR, tmp / "chroma_db")
    original, config.CHROMA_DIR = config.CHROMA_DIR, tmp / "chroma_db"
    t = time.perf_counter()
    rag.retrieve("warm up")
    METRICS["cold_start_s"] = round(time.perf_counter() - t, 2)
    METRICS["index_chunks"] = rag._collection().count()
    yield
    config.CHROMA_DIR = original
    REPORT.write_text(json.dumps(METRICS, indent=2), encoding="utf-8")
    print(f"\nRAG report written to {REPORT}")


@pytest.fixture(scope="module")
def drills():
    """Run every scenario RUNS times against the live pipeline, timing each LLM call."""
    if not rag.has_llm_credentials():
        pytest.skip("no GEMINI_API_KEY / GROQ_API_KEY")
    calls = []
    real = df._generate

    def timed(prompt, system_prompt=df.SYSTEM_PROMPT, max_tokens=config.CUE_MAX_TOKENS):
        t = time.perf_counter()
        try:
            text, model = real(prompt, system_prompt, max_tokens)
        except Exception as exc:
            calls.append(
                {
                    "ok": False,
                    "seconds": time.perf_counter() - t,
                    "error": type(exc).__name__,
                }
            )
            raise
        calls.append(
            {
                "ok": True,
                "seconds": time.perf_counter() - t,
                "model": model,
                "raw": text,
            }
        )
        return text, model

    df._generate = timed
    results = []
    try:
        for run in range(RUNS):
            for name, (events, duration, _) in SCENARIOS.items():
                first = len(calls)
                t = time.perf_counter()
                out = df.drill_feedback(events, duration)
                results.append(
                    {
                        "scenario": name,
                        "run": run + 1,
                        "seconds": time.perf_counter() - t,
                        "out": out,
                        "calls": calls[first:],
                    }
                )
                time.sleep(PAUSE_S)
    finally:
        df._generate = real

    raw = [c["raw"].strip() for c in calls if c["ok"]]
    sentences = [r["out"]["feedback"] for r in results]
    cues = [e for r in results for e in r["out"]["timeline"]]
    models: dict = {}
    for c in calls:
        if c["ok"]:
            models[c["model"]] = models.get(c["model"], 0) + 1
    METRICS["drill_quality"] = {
        "drill_runs": len(results),
        "llm_calls": len(calls),
        "llm_calls_failed": len(calls) - len(raw),
        "models": models,
        "raw_outputs_within_10_to_15_words": f"{sum(df.MIN_WORDS <= len(x.split()) <= df.MAX_WORDS for x in raw)}/{len(raw)}",
        "raw_outputs_over_15_words_truncated": f"{sum(len(x.split()) > df.MAX_WORDS for x in raw)}/{len(raw)}",
        "whole_drill_sentences_grounded": f"{sum(r['out']['grounded'] for r in results)}/{len(results)}",
        "timeline_cues_grounded": f"{sum(c['grounded'] for c in cues)}/{len(cues)}",
        "whole_drill_sentences_without_invented_numbers": f"{sum(not _invented(r) for r in results)}/{len(results)}",
        "timeline_cues_without_digits": f"{sum(not re.search(r'[0-9]', c['feedback']) for c in cues)}/{len(cues)}",
        "sample_sentences": [
            {"scenario": r["scenario"], "run": r["run"], "feedback": s}
            for r, s in zip(results, sentences)
        ],
    }
    METRICS["drill_latency"] = {
        "single_llm_call": _summary([c["seconds"] for c in calls if c["ok"]]),
        "whole_drill_with_timeline": _summary([r["seconds"] for r in results]),
    }
    return results


def _invented(result):
    # Compare as numbers: a sentence saying "11" matches a statistic of 11.0.
    allowed = {
        float(x)
        for x in re.findall(r"\d+(?:\.\d+)?", json.dumps(result["out"]["stats"]))
    }
    return {
        x
        for x in re.findall(r"\d+(?:\.\d+)?", result["out"]["feedback"])
        if float(x) not in allowed
    }


# ---- retrieval ------------------------------------------------------------
def test_rq01_retrieval_quality():
    queries = evaluate.load()["in_scope"]
    out = {m: evaluate.measure(queries, [1, 3, 5], m) for m in ("dense", "hybrid")}
    METRICS["retrieval"] = {
        "queries": len(queries),
        **{
            m: {
                **{
                    f"{name}@{k}": round(r[k][key], 3)
                    for k in (1, 3, 5)
                    for key, name in (
                        ("p", "precision"),
                        ("r", "recall"),
                        ("hit", "hit"),
                    )
                },
                "mrr": round(r["mrr"], 3),
            }
            for m, r in out.items()
        },
    }
    assert out["hybrid"][5]["hit"] >= 0.90
    assert out["hybrid"]["mrr"] >= 0.80


def test_rq02_similarity_threshold():
    data = evaluate.load()
    ins = [max(c.score for c in rag.retrieve(q["question"])) for q in data["in_scope"]]
    outs = {q: max(c.score for c in rag.retrieve(q)) for q in data["out_of_scope"]}
    t = config.SIMILARITY_THRESHOLD
    passed = sorted(q for q, s in outs.items() if s >= t)
    METRICS["threshold"] = {
        "threshold": t,
        "in_scope_above": f"{sum(s >= t for s in ins)}/{len(ins)}",
        "out_of_scope_blocked_by_threshold": f"{len(outs) - len(passed)}/{len(outs)}",
        "out_of_scope_passing_threshold": passed,
    }
    assert all(s >= t for s in ins)


def test_rq03_retrieval_latency():
    times = []
    for q in evaluate.load()["in_scope"]:
        t = time.perf_counter()
        rag.retrieve(q["question"])
        times.append(time.perf_counter() - t)
    METRICS["retrieval_latency"] = _summary(times)
    assert statistics.median(times) < 1.0


# ---- drill feedback -------------------------------------------------------
@pytest.mark.parametrize("name", SCENARIOS)
def test_rq04_expected_weakness(name):
    events, duration, expected = SCENARIOS[name]
    assert df.detect_weaknesses(df.drill_stats(events, duration))[0].code == expected


def test_rq05_feedback_is_grounded_with_sources(drills):
    bad = [
        (r["scenario"], r["run"])
        for r in drills
        if not (r["out"]["grounded"] and r["out"]["sources"])
    ]
    assert not bad


def test_rq06_model_respects_word_limit(drills):
    bad = [
        c["raw"]
        for r in drills
        for c in r["calls"]
        if c["ok"] and not df.MIN_WORDS <= len(c["raw"].split()) <= df.MAX_WORDS
    ]
    assert not bad


def test_rq07_shown_text_is_plain_and_short(drills):
    texts = [r["out"]["feedback"] for r in drills] + [
        e["feedback"] for r in drills for e in r["out"]["timeline"]
    ]
    assert not [
        t for t in texts if len(t.split()) > df.MAX_WORDS or re.search(r"[*_`#\n]", t)
    ]


def test_rq08_no_invented_numbers(drills):
    assert not [(r["out"]["feedback"], _invented(r)) for r in drills if _invented(r)]


def test_rq09_timeline_cues_have_no_digits(drills):
    assert not [
        e["feedback"]
        for r in drills
        for e in r["out"]["timeline"]
        if re.search(r"[0-9]", e["feedback"])
    ]


def test_rq10_no_passes_needs_no_llm():
    out = df.drill_feedback([], 30.0)
    assert (
        out["feedback"] == df.NO_PASSES_FEEDBACK
        and out["llm_calls"] == 0
        and not out["grounded"]
    )


def test_rq11_offline_fallback():
    events, duration, _ = SCENARIOS["slow_tempo"]
    out = df.drill_feedback(events, duration, use_llm=False)
    assert out["feedback"] and not out["grounded"] and out["sources"] == []


# ---- question answering ---------------------------------------------------
def test_rq12_answers_cite_retrieved_pages_and_refuse_out_of_scope():
    if not rag.has_llm_credentials():
        pytest.skip("no GEMINI_API_KEY / GROQ_API_KEY")
    data = evaluate.load()
    times, errors, invalid = [], [], []
    answered = cited = valid = labelled = refused = asked_in = asked_out = 0
    for item in data["in_scope"] + data["out_of_scope"]:
        question = item["question"] if isinstance(item, dict) else item
        t = time.perf_counter()
        try:
            ans = rag.answer(question)
        except Exception as exc:  # noqa: BLE001  # provider outage or rate limit
            errors.append(type(exc).__name__)
            time.sleep(PAUSE_S)
            continue
        seconds = time.perf_counter() - t
        was_refused = not ans.grounded or ans.text.strip() == config.NO_INFO
        if ans.mode == "llm":
            times.append(seconds)
        if isinstance(item, dict):
            asked_in += 1
            if not was_refused:
                answered += 1
                pages = {(c.source, c.page) for c in ans.chunks}
                for ref in rag.citations(ans.text):
                    cited += 1
                    if ref in pages:
                        valid += 1
                        labelled += any(
                            ref[0] == r["source"] and ref[1] in r["pages"]
                            for r in item["relevant"]
                        )
                    else:
                        invalid.append([question, list(ref)])
        else:
            asked_out += 1
            refused += was_refused
        if ans.mode == "llm":
            time.sleep(PAUSE_S)
    METRICS["question_answering"] = {
        "in_scope_answered": f"{answered}/{asked_in}",
        "out_of_scope_refused": f"{refused}/{asked_out}",
        "citations_pointing_to_a_retrieved_page": f"{valid}/{cited}",
        "citations_pointing_to_a_labelled_page": f"{labelled}/{cited}",
        "unresolved_citations": invalid,
        "failed_requests": errors,
    }
    METRICS["question_answering_latency"] = _summary(times)
    assert not errors
    assert valid == cited and cited > 0
    assert refused == asked_out
