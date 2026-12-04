"""Undervisited Radar: rank the next Roblox breakout.

Approach (fitted on the 12 public practice snapshots, 2,325 eligible
games, 68 breakouts; leave-one-week-out CV breakout-week DCG 0.59):

- Week kind from platform drift: the median, over established games
  (visits >= 25,000), of last-7-days / first-7-days daily visits
  separates the practice weeks cleanly (no-breakout 0.84-0.86, quiet
  0.92-0.97, normal 1.00-1.03, viral 1.20-1.25).  Below 0.89 the week
  is a no-breakout week and the answer is an empty list.
- No game older than 60 days ever broke out in the practice data
  (0 of 868), so older games are never picked.
- Each remaining game is scored by an ensemble of a gradient-boosted
  tree model (80 depth-3 trees) and a ridge regression, both fitted on
  log(final visits) and shipped as fitted weights in model.json.  The
  two scores are z-normalised within the snapshot and added.
  Features: recent level (last 1/3/7 days), log-linear growth slopes
  (last 4, 7 and all non-zero days), exponential 30-day projections at
  the recent slope (caps 0.22 and 0.12/day), favorites ratio and
  session length (staying power), age, total visits, a last-day jump
  (spike) measure, the week drift, level relative to the visits still
  needed, active days, overall 7v7 growth, spike share and volatility.
- List length follows the week kind: quiet weeks hold only 2-4
  breakouts, so 3 picks protect the score; normal 5; viral 10.
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
    MODEL = json.load(fh)


def log_slope(daily, last_k=None):
    """Least-squares slope of log(daily) over the non-zero days."""
    pts = [(i, math.log(x)) for i, x in enumerate(daily) if x > 0]
    if last_k:
        pts = pts[-last_k:]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((p[0] - mx) * (p[1] - my) for p in pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return num / den if den > 0 else 0.0


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 1.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def week_drift(games):
    ratios = []
    for g in games:
        dv = g.get("daily_visits") or []
        if g.get("visits", 0) >= 25000 and len(dv) >= 14:
            ratios.append(sum(dv[7:14]) / (sum(dv[0:7]) + 1.0))
    return median(ratios) if ratios else 1.0


def project(last3, slope, cap):
    s = min(max(slope, 0.0), cap)
    total = 0.0
    cur = last3
    for _ in range(30):
        total += cur
        cur = min(cur * math.exp(s), 25000.0)
    return total


def features(g, wk):
    dv = g.get("daily_visits") or [0]
    v = g.get("visits", 0)
    age = g.get("days_since_release", 30)
    fav_r = (g.get("favorites", 0) / v) if v > 0 else 0.0
    sess = g.get("avg_session_min", 0.0)
    n = len(dv)
    last1 = dv[-1]
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0 if n >= 7 else sum(dv) / n
    first7 = sum(dv[:7]) / 7.0 if n >= 7 else last7
    s7 = log_slope(dv, 7)
    s4 = log_slope(dv, 4)
    s14 = log_slope(dv)
    proj22 = project(last3, s7, 0.22)
    proj12 = project(last3, s7, 0.12)
    prev = sorted(dv[:-1])
    prev_med = prev[len(prev) // 2] if prev else 0.0
    jump = last1 / (prev_med + 30.0)
    nz = sum(1 for x in dv if x > 0)
    total = sum(dv)
    mean = total / n if n else 0.0
    var = sum((x - mean) ** 2 for x in dv) / n if n else 0.0
    return [
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(last1),
        s7,
        s4,
        s14,
        fav_r,
        sess,
        float(age),
        1.0 if age <= 3 else 0.0,
        math.log1p(proj22),
        math.log1p(proj12),
        math.log1p(v),
        min(jump, 8.0),
        wk,
        proj22 / max(1.0, 100000.0 - v),
        float(nz),
        math.log((last7 + 25.0) / (first7 + 25.0)),
        (max(dv) / (total + 1.0)) if dv else 0.0,
        math.sqrt(var) / (mean + 1.0),
    ]


def tree_predict(node, x):
    while len(node) > 1:
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node[0]


def ensemble_scores(feat_list):
    base = MODEL["base"]
    lr = MODEL["lr"]
    trees = MODEL["trees"]
    w = MODEL["ridge_w"]
    mu = MODEL["ridge_mu"]
    sd = MODEL["ridge_sd"]
    gbm = []
    ridge = []
    for x in feat_list:
        gbm.append(base + lr * sum(tree_predict(t, x) for t in trees))
        s = w[0]
        for i, xi in enumerate(x):
            s += w[i + 1] * (xi - mu[i]) / sd[i]
        ridge.append(s)

    def z(vals):
        m = sum(vals) / len(vals)
        var = sum((t - m) ** 2 for t in vals) / len(vals)
        d = math.sqrt(var) or 1.0
        return [(t - m) / d for t in vals]

    zg = z(gbm)
    zr = z(ridge)
    return [a + b for a, b in zip(zg, zr)]


def rank_games(games):
    wk = week_drift(games)
    if wk < 0.89:
        return []
    cand = []
    for g in games:
        if not isinstance(g, dict) or not isinstance(g.get("id"), str):
            continue
        if g.get("visits", 0) >= 25000:
            continue
        if g.get("days_since_release", 30) > 60:
            continue
        cand.append(g)
    if not cand:
        return []
    scores = ensemble_scores([features(g, wk) for g in cand])
    order = sorted(range(len(cand)), key=lambda i: (-scores[i], cand[i]["id"]))
    if wk < 0.98:
        keep = 3
    elif wk < 1.10:
        keep = 5
    else:
        keep = 10
    return [cand[i]["id"] for i in order[:keep]]


def main():
    in_dir = "/input"
    out_dir = "/output"
    if not os.path.isdir(in_dir):
        in_dir = "input"
        out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        games = snap.get("games", []) if isinstance(snap, dict) else []
        ranked = rank_games(games)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
