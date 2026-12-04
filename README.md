# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON per file from
`$MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"ranked": [...]}` to
`$MAKEFUN_OUTPUT_DIR` (default `/output`): at most 10 eligible game ids
(visits under 25,000), likeliest breakout first. A breakout is an eligible
game reaching 100,000 visits within 30 days after the snapshot.

## How it works

Per eligible game it fits a small logistic model over growth features
computed from the 14 days of daily visits since release: median log-ratio
slope, OLS trend of log visits, biggest single-day jump, consistency of
day-to-day growth, favorites share, session length, age, scale, and the
daily visits still needed to reach 100,000. Weights were fitted on the
kit's 12 practice snapshots.

A platform-wide week rule guards the no-breakout weeks: when the OLS
slope of log platform-total daily visits is below 0.010, the whole
platform is flat or falling and the answer is the empty list.

Games are ranked by breakout probability (ties by id), keeping those at
or above 0.20, at most 10. The program is deterministic, reads no
network, and writes `{"ranked": []}` for any file it cannot process.

## Local grade

`node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process`
scores **84/100** on the dev pack (11 of 13 cases: ex1 plus p02-p04,
p06-p12; p01 and p05 fail, as in the offline fit).
