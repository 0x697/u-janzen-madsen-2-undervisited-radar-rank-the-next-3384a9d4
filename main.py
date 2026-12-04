"""Rank the next Roblox breakout from a 14-day snapshot.

The harness drops one snapshot per file into $MAKEFUN_INPUT_DIR
(default /input) as <id>.in and expects {"ranked": [...]} in
$MAKEFUN_OUTPUT_DIR/<id>.out (default /output).

A game breaks out when an eligible game (under 25,000 total visits
at the snapshot) reaches 100,000 total visits within 30 days.
The forecaster is a logistic model on 14 per-game features: growth
slopes over the 14 daily counts, a spike penalty for single-day
spikes versus sustained growth, favorites and session quality
signals, age and scale. A platform-wide week check sits on top:
when the whole platform's daily visits are flat or falling (OLS
slope of log total daily visits below 0.010) the week is a dead
week and the answer is the empty list, which is what catches the
no-breakout weeks, where any pick scores zero.
"""

import json
import math
import os
import statistics
import sys

PICK_CUTOFF = 0.18          # minimum predicted probability to list a game
                            # (0.20 in v1; measured on the 12 practice
                            # snapshots, 0.18 lifts p02 0.61->0.70, p05
                            # 0.25->0.34, p06 0.48->0.61, nothing worse)
MAX_VISITS = 25000          # eligibility ceiling
TARGET_VISITS = 100000      # breakout threshold
FLAT_WEEK_SLOPE = 0.010     # platform log-slope below this => dead week
MAX_PICKS = 10

# Fitted logistic model: means, scales and weights, one entry per
# feature in the order _features() returns them. Feature 0 is the
# intercept. Fitted on the 12 public practice snapshots.
FEATURE_MEANS = [
    0.0, 2.046495, 0.005575, 0.017477, 0.669815, 0.799605, 0.523256,
    0.536423, 1.551636, 3.50054, 1.164747, 0.852258, 1.987413, 0.295133,
]
FEATURE_SCALES = [
    1.0, 0.671468, 0.090649, 0.080249, 0.833296, 0.198687, 0.293156,
    0.266068, 0.686942, 0.571093, 0.010347, 0.287697, 0.638019, 0.052362,
]
FEATURE_WEIGHTS = [
    -3.5483, 0.365884, 0.295725, 0.571076, -0.454154, -0.229509,
    0.223421, 0.207236, -0.03809, 0.213106, 0.111796, 0.187574,
    0.27592, -0.124455,
]


def _clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def _trend(values):
    """OLS slope of values against their index; 0 for < 2 points."""
    count = len(values)
    if count < 2:
        return 0.0
    sum_x = count * (count - 1) / 2.0
    sum_xx = (count - 1) * count * (2 * count - 1) / 6.0
    sum_y = sum(values)
    sum_xy = sum(i * v for i, v in enumerate(values))
    denom = count * sum_xx - sum_x * sum_x
    if denom == 0.0:
        return 0.0
    return (count * sum_xy - sum_x * sum_y) / denom


def _features(game):
    """Fourteen model inputs for one game record, intercept first."""
    daily = game.get("daily_visits") or []
    if not daily:
        return None
    total = game.get("visits") or 0
    age = game.get("days_since_release") or 1
    if age < 1:
        age = 1

    # Only days since release carry signal; pre-release zeros do not.
    first_active = max(0, len(daily) - age)
    active = daily[first_active:] or daily

    # Day-to-day log growth and how steady it is.
    log_steps = [
        math.log(later / earlier)
        for earlier, later in zip(active, active[1:])
        if earlier > 0 and later > 0
    ]
    if log_steps:
        typical_step = statistics.median(log_steps)
        steady_share = sum(
            1 for step in log_steps if -0.35 <= step <= 0.41
        ) / len(log_steps)
    else:
        typical_step = 0.0
        steady_share = 0.0

    # Largest single-day jump: a spike that fades is not sustained growth.
    biggest_jump = 1.0
    for earlier, later in zip(active, active[1:]):
        if earlier > 0:
            biggest_jump = max(biggest_jump, later / earlier)

    recent = daily[-3:] if len(daily) >= 3 else daily
    recent_mean = sum(recent) / len(recent) if recent else 0.0
    median_daily = statistics.median(active)
    favorites_share = (game.get("favorites") or 0) / total if total > 0 else 0.0
    session = game.get("avg_session_min") or 0.0
    log_daily = [math.log(v + 1.0) for v in active]
    trend = _trend(log_daily) if len(active) >= 3 else 0.0
    needed_per_day = (TARGET_VISITS - total) / 30.0

    return [
        1.0,
        math.log10(recent_mean + 1.0),
        _clamp(typical_step, -0.1, 0.3),
        _clamp(trend, -0.1, 0.3),
        math.log(biggest_jump),
        steady_share,
        min(favorites_share, 0.15) * 10.0,
        min(session, 25.0) / 25.0,
        math.log10(age),
        math.log10(total + 1.0),
        math.log10(max(1.0, needed_per_day)) / 3.0,
        len(active) / 14.0,
        math.log10(median_daily + 1.0),
        _clamp(recent_mean / max(1.0, median_daily + 1.0), 0.0, 1.0) / 3.0,
    ]


def _probability(game):
    """Predicted breakout probability for one game record."""
    feats = _features(game)
    if feats is None:
        return 0.0
    logit = 0.0
    for value, mean, scale, weight in zip(
        feats, FEATURE_MEANS, FEATURE_SCALES, FEATURE_WEIGHTS
    ):
        logit += weight * (value - mean) / scale
    logit = _clamp(logit, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-logit))


def _platform_is_dead(games):
    """True when platform-wide daily visits are flat or falling.

    Sums every game's daily visits per day, takes the OLS slope of
    the log totals, and compares it with the flat-week cutoff.
    """
    longest = 0
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) > longest:
            longest = len(daily)
    if longest < 2:
        return False
    totals = [0.0] * longest
    for game in games:
        for i, v in enumerate(game.get("daily_visits") or []):
            totals[i] += v
    log_totals = [math.log(t + 1.0) for t in totals]
    return _trend(log_totals) < FLAT_WEEK_SLOPE


def rank(snapshot):
    """Ranked list of at most 10 eligible game ids, likeliest first."""
    games = snapshot.get("games") or []
    if not games:
        return []
    if _platform_is_dead(games):
        return []

    picks = []
    for game in games:
        total = game.get("visits")
        if total is None or total >= MAX_VISITS:
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str):
            continue
        prob = _probability(game)
        if prob >= PICK_CUTOFF:
            picks.append((prob, game_id))
    # Highest probability first; id breaks ties deterministically.
    picks.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in picks[:MAX_PICKS]]


def _handle_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        if not isinstance(snapshot, dict):
            raise ValueError("snapshot is not a JSON object")
        ranked = rank(snapshot)
    except Exception:
        # A bad snapshot must never crash the run: answer empty.
        ranked = []
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if name.endswith(".in"):
            _handle_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
