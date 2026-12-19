"""One-player breakdown for the upcoming week: every input the model sees, the projection, boom and
bust chances, what drove them, and what-if checks for the weather.

    python breakout/player.py "D'Andre Swift"
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from model import FEATURES, LABELS
from weekly import RELEVANT_MIN, boom_lines, fit

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "output"

GROUPS = {
    "Recent production": ["pts_r1", "pts_r3", "pts_r6", "pts_max3", "luck_r3"],
    "Usage": ["snap_pct_r1", "snap_pct_r3", "snap_pct_trend", "target_share_r3", "target_share_trend",
              "air_yards_share_r3", "wopr_r3", "carry_share_r3", "carry_share_trend", "touches_r3",
              "targets_r3", "carries_r3", "xfp_r1", "xfp_r3", "xfp_r6", "xfp_trend"],
    "Teammates out": ["vac_target_share", "vac_carry_share", "vac_xfp", "vac_xfp_same_pos"],
    "Vegas and matchup": ["implied_total", "spread", "opp_allowed_vs_avg"],
    "Venue, rest, travel": ["home", "indoor", "retractable", "grass", "primetime", "div_game", "rest_days",
                            "opp_rest_days", "rest_diff", "travel_miles"],
    "Kickoff weather": ["temp_f", "wind_mph", "gust_mph", "precip_in", "snow_in"],
    "Status and profile": ["questionable", "dnp_practice", "limited_practice", "age", "years_exp",
                           "draft_number", "games_season", "weeks_since_played"],
}


def fmt(name: str, v) -> str:
    if pd.isna(v):
        return "n/a"
    if "share" in name or "snap_pct" in name:
        return f"{v:+.0%}" if name.endswith("trend") else f"{v:.0%}"
    if name in {"home", "indoor", "retractable", "grass", "primetime", "div_game", "questionable",
                "dnp_practice", "limited_practice"}:
        return "yes" if v == 1 else "no"
    return f"{v:+.1f}" if name.endswith(("trend", "diff")) or name == "luck_r3" else f"{v:.1f}"


def main(name: str) -> None:
    df = pd.read_parquet(DATA / "features.parquet")
    lines = boom_lines(df)
    df["boom_line"] = df.position.map(lines)
    df["bust_line"] = df.threshold / 2
    df["big"] = np.where(df.pts_w.isna(), np.nan, (df.pts_w >= df.boom_line).astype(float))
    df["dud"] = np.where(df.pts_w.isna(), np.nan, (df.pts_w < df.bust_line).astype(float))

    up = df[df.upcoming & df.full_name.str.lower().eq(name.lower())]
    if up.empty:
        hits = df[df.upcoming & df.full_name.str.contains(name, case=False, regex=False)].full_name.unique()
        sys.exit(f"No upcoming row for {name!r}. Close matches: {list(hits)[:10]}")
    p = up.iloc[[0]]
    r = p.iloc[0]

    relevant = (df.pts_r6.fillna(0) >= RELEVANT_MIN) | (df.xfp_r6.fillna(0) >= RELEVANT_MIN)
    hist = df[~df.unavailable & relevant & ~df.upcoming]
    m_pts, m_big, m_dud = fit(hist, "pts_w", "regression"), fit(hist, "big", "binary"), fit(hist, "dud", "binary")
    X = p[FEATURES]
    exp_pts, p_big, p_dud = m_pts.predict(X)[0], m_big.predict(X)[0], m_dud.predict(X)[0]

    out = []
    w = out.append
    w(f"{r.full_name} ({r.position}, {r.team}) vs {r.opp}: {int(r.season)} week {int(r.week)}")
    w(f"Status: {'UNAVAILABLE' if r.unavailable else 'available'}" + (" (questionable)" if r.questionable == 1 else ""))
    w("")
    w("PREDICTION (full PPR)")
    w(f"  Projected points  {exp_pts:5.1f}")
    w(f"  Boom chance       {p_big:5.0%}   (scores {r.boom_line:.1f}+, a top-{12 if r.position in ('RB', 'WR') else 6} {r.position} week)")
    w(f"  Bust chance       {p_dud:5.0%}   (scores under {r.bust_line:.1f}, half a starter's week)")
    w("")

    w("WHY: how each input moved the projection (in points, from the league-average start)")
    c = pd.Series(m_pts.predict(X, pred_contrib=True)[0], index=FEATURES + ["_base"])
    w(f"  League-average starting point             {c['_base']:+6.2f}")
    for f_ in c.drop("_base").abs().sort_values(ascending=False).index[:12]:
        w(f"  {LABELS[f_]:<38} {fmt(f_, r[f_]):>8}  {c[f_]:+6.2f}")
    rest = c.drop("_base").drop(c.drop("_base").abs().sort_values(ascending=False).index[:12]).sum()
    w(f"  {'All other inputs':<47} {rest:+6.2f}")
    w(f"  {'= projection':<47} {c.sum():6.2f}")
    w("")
    for label, model in [("boom", m_big), ("bust", m_dud)]:
        cc = pd.Series(model.predict(X, pred_contrib=True)[0][:-1], index=FEATURES).drop("pos_code")
        up_, down = cc.sort_values(ascending=False).head(4), cc.sort_values().head(4)
        w(f"  Raising {label} chance: " + "; ".join(f"{LABELS[k]} {fmt(k, r[k])}" for k in up_.index if up_[k] > 0))
        w(f"  Lowering {label} chance: " + "; ".join(f"{LABELS[k]} {fmt(k, r[k])}" for k in down.index if down[k] < 0))
    w("")

    w("WHAT-IF: same player, only the game conditions changed")
    scen = {
        "As forecast": {},
        "Indoors (dome, calm, 70F)": dict(indoor=1, temp_f=70.0, wind_mph=0.0, gust_mph=0.0, precip_in=0.0, snow_in=0.0),
        "Calm outdoors (5 mph, 60F, dry)": dict(indoor=0, temp_f=60.0, wind_mph=5.0, gust_mph=10.0, precip_in=0.0, snow_in=0.0),
        "Windy (22 mph, gusts 35)": dict(indoor=0, wind_mph=22.0, gust_mph=35.0),
        "Cold and snowy (25F, 0.5in snow)": dict(indoor=0, temp_f=25.0, wind_mph=12.0, gust_mph=22.0, snow_in=0.5, precip_in=0.05),
        "Short week (4 days rest)": dict(rest_days=4.0, rest_diff=4.0 - r.opp_rest_days),
    }
    w(f"  {'Scenario':<34} {'Proj':>5} {'Boom':>6} {'Bust':>6}")
    for k, ch in scen.items():
        Xs = X.copy()
        for col, v in ch.items():
            Xs[col] = v
        w(f"  {k:<34} {m_pts.predict(Xs)[0]:5.1f} {m_big.predict(Xs)[0]:6.0%} {m_dud.predict(Xs)[0]:6.0%}")
    w("")

    w("EVERY INPUT THE MODEL SEES")
    for g, cols in GROUPS.items():
        w(f"  {g}")
        for col in cols:
            w(f"    {LABELS[col]:<38} {fmt(col, r[col])}")
    w("")

    log = df[(df.gsis_id == r.gsis_id) & ~df.upcoming & df.played].sort_values(["season", "week"]).tail(6)
    w("LAST 6 GAMES PLAYED (what the rolling averages are built from)")
    w(f"  {'Wk':>7} {'Opp':>4} {'PPR':>5} {'xFP':>5} {'Snap%':>6} {'Tgts':>5} {'Car':>4}")
    for g_ in log.itertuples():
        w(f"  {g_.season}-{g_.week:02d} {g_.opp:>4} {g_.pts_w:5.1f} {g_.xfp if not pd.isna(g_.xfp) else float('nan'):5.1f} "
          f"{g_.snap_pct:6.0%} {g_.targets:5.0f} {g_.carries:4.0f}")

    text = "\n".join(out)
    print(text)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"player_{r.full_name.replace(' ', '_').replace(chr(39), '')}_wk{int(r.week):02d}.txt"
    path.write_text(text, encoding="utf-8")
    print(f"\nSaved -> {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D'Andre Swift")
