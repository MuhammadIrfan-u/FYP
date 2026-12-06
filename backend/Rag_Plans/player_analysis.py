"""Turn a player's match rows into metrics, strengths and ranked focus areas.

Every number is computed here, not by the language model. The benchmarks are
coaching conventions chosen for this project, not measured league norms.
"""

FORWARD, WINGER, MIDFIELDER, DEFENDER = "Forward", "Winger", "Midfielder", "Defender"
ALL = (FORWARD, WINGER, MIDFIELDER, DEFENDER)
TOLERANCE_PCT = 5.0   # a shortfall this small is match-to-match noise, not a focus area

# key, label, unit, focus area, positions judged, benchmarks per position, higher is better
METRICS = [
    ("pass_accuracy", "Pass accuracy", "%", "passing", ALL,
     {FORWARD: 75, WINGER: 76, MIDFIELDER: 84, DEFENDER: 83}, True),
    ("shot_accuracy", "Shots on target", "%", "finishing", (FORWARD, WINGER, MIDFIELDER),
     {FORWARD: 45, WINGER: 40, MIDFIELDER: 35}, True),
    ("conversion", "Shot conversion", "%", "finishing", (FORWARD, WINGER),
     {FORWARD: 15, WINGER: 10}, True),
    ("dribble_success", "Dribble success", "%", "dribbling", (FORWARD, WINGER, MIDFIELDER),
     {FORWARD: 48, WINGER: 55, MIDFIELDER: 55}, True),
    ("ball_losses_p90", "Ball losses per 90", "", "retention", ALL,
     {FORWARD: 14, WINGER: 15, MIDFIELDER: 11, DEFENDER: 8}, False),
    ("tackle_success", "Tackle success", "%", "defending", (MIDFIELDER, DEFENDER),
     {MIDFIELDER: 60, DEFENDER: 68}, True),
    ("interceptions_p90", "Interceptions per 90", "", "defending", (MIDFIELDER, DEFENDER),
     {MIDFIELDER: 1.5, DEFENDER: 2.0}, True),
]

AREA_TITLES = {
    "passing": "Passing accuracy", "finishing": "Finishing",
    "dribbling": "1v1 dribbling", "retention": "Keeping possession", "defending": "Defending",
}


def _ratio(num: float, den: float):
    return round(100.0 * num / den, 1) if den else None


def totals(matches: list[dict]) -> dict:
    keys = {k for m in matches for k, v in m.items()
            if isinstance(v, (int, float)) and k not in ("id", "player_id")}
    return {k: sum(float(m.get(k) or 0) for m in matches) for k in keys}


def metrics_for(matches: list[dict]) -> dict:
    t = totals(matches)
    minutes = t.get("minutes", 0)
    if not minutes:
        return {}

    def p90(key):
        return round(t.get(key, 0) * 90.0 / minutes, 2)

    return {
        "pass_accuracy": _ratio(t.get("passes_completed", 0), t.get("passes_attempted", 0)),
        "shot_accuracy": _ratio(t.get("shots_on_target", 0), t.get("shots", 0)),
        "conversion": _ratio(t.get("goals", 0), t.get("shots", 0)),
        "dribble_success": _ratio(t.get("dribbles_successful", 0), t.get("dribbles_attempted", 0)),
        "ball_losses_p90": p90("ball_losses"),
        "tackle_success": _ratio(t.get("tackles_won", 0), t.get("tackles_attempted", 0)),
        "interceptions_p90": p90("interceptions"),
    }


def analyse(player: dict) -> dict:
    position = player["position"]
    if position not in ALL:
        raise ValueError(f"Unsupported position '{position}'; expected one of {', '.join(ALL)}.")
    matches = player.get("matches") or []
    overall = metrics_for(matches)
    if not overall:
        raise ValueError(f"{player['name']} has no recorded minutes yet.")

    half = len(matches) // 2
    earlier = metrics_for(matches[:half]) if half else {}
    recent = metrics_for(matches[-half:]) if half else {}

    rows = []
    for key, label, unit, area, positions, bench, higher in METRICS:
        value = overall.get(key)
        if position not in positions or value is None:
            continue
        target = bench[position]
        gap = (target - value) if higher else (value - target)
        trend = None
        a, b = earlier.get(key), recent.get(key)
        if a is not None and b is not None:
            change = (b - a) if higher else (a - b)
            trend = "steady" if abs(change) <= 0.05 * target else ("improving" if change > 0 else "declining")
        rows.append({"key": key, "label": label, "unit": unit, "area": area, "value": value,
                     "benchmark": target, "higher_is_better": higher,
                     "status": "below" if 100.0 * gap / target > TOLERANCE_PCT else "meets",
                     "gap_pct": round(100.0 * gap / target, 1), "trend": trend,
                     "earlier": a, "recent": b})

    areas: dict[str, list[dict]] = {}
    for row in rows:
        if row["status"] == "below":
            areas.setdefault(row["area"], []).append(row)
    focus = []
    for area, weak in areas.items():
        weak.sort(key=lambda r: -r["gap_pct"])
        worst = weak[0]
        # Close half of the gap over the block: reachable, and computed rather than invented.
        target = round((worst["value"] + worst["benchmark"]) / 2.0, 1)
        evidence = "; ".join(
            f"{r['label']} {r['value']}{r['unit']} vs benchmark {r['benchmark']}{r['unit']}"
            + (f" ({r['trend']})" if r["trend"] else "") for r in weak)
        focus.append({"area": area, "title": AREA_TITLES[area], "severity": worst["gap_pct"],
                      "evidence": evidence,
                      "target": f"{worst['label']}: {worst['value']}{worst['unit']} -> {target}{worst['unit']}"})
    focus.sort(key=lambda f: -f["severity"])

    t = totals(matches)
    return {
        "matches": len(matches), "minutes": int(t["minutes"]),
        "goals": int(t.get("goals", 0)),
        "metrics": rows,
        "strengths": [f"{r['label']} {r['value']}{r['unit']}"
                      for r in sorted(rows, key=lambda r: r["gap_pct"]) if r["status"] == "meets"][:3],
        "focus_areas": focus,
    }
