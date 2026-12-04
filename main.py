"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON per file from $MAKEFUN_INPUT_DIR (default /input),
writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (default /output).

Forecaster: a small fitted logistic model over per-game growth features
(log-level, median log-ratio slope, OLS trend, spike size, consistency,
favorites share, session length, age, scale, and the daily visits needed
to reach 100k), plus a platform-wide week rule: when the whole platform's
daily visits are flat or falling (OLS slope of log total < 0.010), the
week is a no-breakout week and the answer is the empty list.
"""
import json
import math
import os
import statistics
import sys

THR = 0.20
ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
WEEK_SLOPE_MIN = 0.010

MU = [0.0, 2.046495, 0.005575, 0.017477, 0.669815, 0.799605, 0.523256,
      0.536423, 1.551636, 3.50054, 1.164747, 0.852258, 1.987413, 0.295133]
SD = [1.0, 0.671468, 0.090649, 0.080249, 0.833296, 0.198687, 0.293156,
      0.266068, 0.686942, 0.571093, 0.010347, 0.287697, 0.638019, 0.052362]
W = [-3.5483, 0.365884, 0.295725, 0.571076, -0.454154, -0.229509,
     0.223421, 0.207236, -0.03809, 0.213106, 0.111796, 0.187574,
     0.27592, -0.124455]


def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def ols_slope(y):
    """Slope of OLS fit of y on index 0..len(y)-1; 0 if too short."""
    n = len(y)
    if n < 2:
        return 0.0
    sx = n * (n - 1) / 2.0
    sxx = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(y)
    sxy = 0.0
    for i, v in enumerate(y):
        sxy += i * v
    den = n * sxx - sx * sx
    if den == 0.0:
        return 0.0
    return (n * sxy - sx * sy) / den


def game_probability(g):
    """Breakout probability for one eligible game record."""
    d = g.get("daily_visits") or []
    n = len(d)
    if n == 0:
        return 0.0
    age = g.get("days_since_release") or 1
    if age < 1:
        age = 1
    start = n - age if n - age > 0 else 0
    act = d[start:]
    if not act:
        act = d

    ratios = []
    for a, b in zip(act, act[1:]):
        if a > 0 and b > 0:
            ratios.append(math.log(b / a))
    if ratios:
        med_slope = statistics.median(ratios)
        cons = sum(1 for r in ratios if -0.35 <= r <= 0.41) / len(ratios)
    else:
        med_slope = 0.0
        cons = 0.0

    maxjump = 1.0
    for a, b in zip(act, act[1:]):
        if a > 0:
            r = b / a
            if r > maxjump:
                maxjump = r

    tail = d[-3:] if n >= 3 else d[:]
    last3 = sum(tail) / len(tail) if tail else 0.0
    med = statistics.median(act)
    visits = g.get("visits") or 0
    fav = 0.0
    if visits > 0:
        fav = (g.get("favorites") or 0) / visits
    sess = g.get("avg_session_min") or 0.0
    logs = [math.log(v + 1.0) for v in act]
    ols = ols_slope(logs) if len(act) >= 3 else 0.0
    need = (BREAKOUT_TARGET - visits) / 30.0

    x = [
        1.0,
        math.log10(last3 + 1.0),
        clip(med_slope, -0.1, 0.3),
        clip(ols, -0.1, 0.3),
        math.log(maxjump),
        cons,
        min(fav, 0.15) * 10.0,
        min(sess, 25.0) / 25.0,
        math.log10(age),
        math.log10(visits + 1.0),
        math.log10(max(1.0, need)) / 3.0,
        len(act) / 14.0,
        math.log10(med + 1.0),
        clip(last3 / max(1.0, med + 1.0), 0.0, 1.0) / 3.0,
    ]
    logit = 0.0
    for xi, mu, sd, w in zip(x, MU, SD, W):
        logit += w * (xi - mu) / sd
    logit = clip(logit, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-logit))


def rank_snapshot(snap):
    games = snap.get("games") or []
    if not games:
        return []

    # Platform week rule: total daily visits across all games.
    n_days = 0
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) > n_days:
            n_days = len(d)
    if n_days >= 2:
        totals = [0.0] * n_days
        for g in games:
            d = g.get("daily_visits") or []
            for i, v in enumerate(d):
                totals[i] += v
        log_totals = [math.log(t + 1.0) for t in totals]
        if ols_slope(log_totals) < WEEK_SLOPE_MIN:
            return []

    scored = []
    for g in games:
        visits = g.get("visits")
        if visits is None or visits >= ELIGIBLE_MAX:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        p = game_probability(g)
        if p >= THR:
            scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:10]]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            snap = json.load(f)
        if not isinstance(snap, dict):
            raise ValueError("snapshot is not an object")
        ranked = rank_snapshot(snap)
    except Exception:
        ranked = []
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        base = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, base + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
