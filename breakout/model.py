"""Train the breakout model, backtest it season by season, and print this week's board.

Backtest: for each test season S (2020 on), train on every earlier season, score S week by
week, and compare the top-N picks each week against two baselines:
- recent points (3-game average), which is roughly what a fantasy manager eyeballs
- expected fantasy points (3-game average of nflverse xFP), a strong usage baseline

Board: the final model trains on every labeled week and scores the upcoming week's
available candidates, with % rostered from ESPN and the top reasons for each pick.

Run:  python breakout/model.py
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "output"
TOP_N = 20
FIRST_TEST = 2020

FEATURES = [
    "pos_code", "age", "years_exp", "draft_number", "games_season", "weeks_since_played",
    "new_season_carryover",
    "pts_r1", "pts_r3", "pts_r6", "pts_max3", "luck_r3",
    "snap_pct_r1", "snap_pct_r3", "snap_pct_r6", "snap_pct_trend",
    "target_share_r1", "target_share_r3", "target_share_trend", "air_yards_share_r3", "wopr_r3",
    "carry_share_r1", "carry_share_r3", "carry_share_trend",
    "touches_r1", "touches_r3", "touches_trend", "targets_r3", "carries_r3",
    "xfp_r1", "xfp_r3", "xfp_r6", "xfp_trend",
    "vac_target_share", "vac_carry_share", "vac_xfp", "vac_xfp_same_pos",
    "implied_total", "spread", "home", "opp_allowed_vs_avg",
    "indoor", "retractable", "grass", "primetime", "div_game", "rest_days", "opp_rest_days", "rest_diff",
    "travel_miles", "temp_f", "wind_mph", "gust_mph", "precip_in", "snow_in",
    "questionable", "dnp_practice", "limited_practice",
]

LABELS = {
    "pos_code": "position", "age": "age", "years_exp": "years in league", "draft_number": "draft pick",
    "games_season": "games this season", "weeks_since_played": "weeks since last game",
    "new_season_carryover": "first game of season",
    "pts_r1": "points last game", "pts_r3": "points, 3-game avg", "pts_r6": "points, 6-game avg",
    "pts_max3": "best game of last 3", "luck_r3": "points vs expected (3g)",
    "snap_pct_r1": "snap % last game", "snap_pct_r3": "snap %, 3-game avg", "snap_pct_r6": "snap %, 6-game avg",
    "snap_pct_trend": "snap % rising", "target_share_r1": "target share last game",
    "target_share_r3": "target share, 3g", "target_share_trend": "target share rising",
    "air_yards_share_r3": "air yards share, 3g", "wopr_r3": "WOPR, 3g",
    "carry_share_r1": "carry share last game", "carry_share_r3": "carry share, 3g",
    "carry_share_trend": "carry share rising", "touches_r1": "touches last game", "touches_r3": "touches, 3g",
    "touches_trend": "touches rising", "targets_r3": "targets, 3g", "carries_r3": "carries, 3g",
    "xfp_r1": "expected pts last game", "xfp_r3": "expected pts, 3g", "xfp_r6": "expected pts, 6g",
    "xfp_trend": "expected pts rising", "vac_target_share": "targets vacated by injuries",
    "vac_carry_share": "carries vacated by injuries", "vac_xfp": "team usage vacated",
    "vac_xfp_same_pos": "same-position usage vacated", "implied_total": "Vegas implied team total",
    "spread": "point spread", "home": "home game", "opp_allowed_vs_avg": "soft opponent defense",
    "indoor": "indoor game", "retractable": "retractable roof", "grass": "grass field",
    "primetime": "primetime game", "div_game": "division game", "rest_days": "days of rest",
    "opp_rest_days": "opponent days of rest", "rest_diff": "rest edge (days)", "travel_miles": "travel miles",
    "temp_f": "kickoff temp F", "wind_mph": "wind mph", "gust_mph": "gusts mph", "precip_in": "rain in.",
    "snow_in": "snow in.",
    "questionable": "questionable tag", "dnp_practice": "missed practice", "limited_practice": "limited practice",
}

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
ROUNDS = 600
# Worse weather can only lower points/boom chances and only raise bust chances (sign flips for bust).
BAD_WEATHER = ["wind_mph", "gust_mph", "precip_in", "snow_in"]


def monotone(direction: int) -> dict:
    return {"monotone_constraints": [direction if f in BAD_WEATHER else 0 for f in FEATURES],
            "monotone_constraints_method": "advanced"}


def train(df: pd.DataFrame, target: str) -> lgb.Booster:
    d = df.dropna(subset=[target])
    ds = lgb.Dataset(d[FEATURES], d[target], categorical_feature=["pos_code"], free_raw_data=False)
    return lgb.train({**PARAMS, **monotone(-1)}, ds, num_boost_round=ROUNDS)


def topn_hit_rate(test: pd.DataFrame, score: str, target: str) -> float:
    picks = (test.dropna(subset=[target]).sort_values(score, ascending=False)
             .groupby(["season", "week"]).head(TOP_N))
    return picks[target].mean()


def backtest(pool: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for s in sorted(pool.season.unique()):
        if s < FIRST_TEST:
            continue
        tr = pool[pool.season < s]
        te = pool[(pool.season == s)].dropna(subset=[target]).copy()
        if te.empty:
            continue
        te["p"] = train(tr, target).predict(te[FEATURES])
        rows.append({
            "season": s, "weeks": te.week.nunique(), "base_rate": te[target].mean(),
            "model_top20": topn_hit_rate(te, "p", target),
            "recent_pts_top20": topn_hit_rate(te, "pts_r3", target),
            "xfp_top20": topn_hit_rate(te, "xfp_r3", target),
            "auc": roc_auc_score(te[target], te.p),
        })
    return pd.DataFrame(rows)


def reasons(model: lgb.Booster, X: pd.DataFrame, k: int = 3) -> list[str]:
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    vals = X.to_numpy()
    out = []
    for row, v in zip(contrib, vals):
        top = [i for i in np.argsort(row)[::-1][:k + 1] if row[i] > 0 and FEATURES[i] != "pos_code"][:k]
        out.append("; ".join(f"{LABELS[FEATURES[i]]} {_fmt(FEATURES[i], v[i])}" for i in top))
    return out


def _fmt(name: str, v: float) -> str:
    if pd.isna(v):
        return "n/a"
    if "share" in name or "snap_pct" in name:
        return f"{v:+.0%}" if name.endswith("trend") else f"{v:.0%}"
    return f"{v:+.1f}" if name.endswith("trend") or name == "luck_r3" else f"{v:.1f}"


def board(df: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    up = df[df.upcoming & df.in_pool].copy()
    m_boom, m_brk = train(pool, "boom"), train(pool, "brk3")
    up["p_boom"] = m_boom.predict(up[FEATURES])
    up["p_breakout3"] = m_brk.predict(up[FEATURES])
    up["why"] = reasons(m_brk, up[FEATURES])
    es = pd.read_parquet(DATA / "espn_ownership.parquet")
    es["espn_id"] = es.espn_id.astype(str)
    up["espn_id"] = up.espn_id.astype("string").str.replace(r"\.0$", "", regex=True)
    up = up.merge(es[["espn_id", "pct_rostered", "pct_rostered_change"]], on="espn_id", how="left")
    cols = ["full_name", "position", "team", "opp", "pct_rostered", "pct_rostered_change", "p_breakout3",
            "p_boom", "pts_r3", "snap_pct_r1", "snap_pct_trend", "target_share_r3", "carry_share_r3",
            "vac_xfp_same_pos", "implied_total", "why"]
    return up.sort_values("p_breakout3", ascending=False)[cols]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "features.parquet")
    pool = df[df.in_pool & ~df.upcoming]
    season, week = int(df[df.upcoming].season.iloc[0]), int(df[df.upcoming].week.iloc[0])

    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 200
    for target, name in [("brk3", "3-week breakout"), ("boom", "single-week boom")]:
        bt = backtest(pool, target)
        bt.to_csv(OUT / f"backtest_{target}.csv", index=False)
        print(f"\nBacktest: {name} (top {TOP_N} picks per week, hit rate)")
        print(bt.to_string(index=False))
        w = bt.weeks
        print("  weighted avg: model {:.3f} | recent pts {:.3f} | xFP {:.3f} | base {:.3f}".format(
            *(np.average(bt[c], weights=w) for c in ["model_top20", "recent_pts_top20", "xfp_top20", "base_rate"])))

    b = board(df, pool)
    path = OUT / f"board_{season}_wk{week:02d}.csv"
    b.to_csv(path, index=False)
    print(f"\nWeek {week} board -> {path}")
    show = b[b.pct_rostered < 50].head(25)
    print(show.drop(columns=["why"]).to_string(index=False))
    print()
    for _, r in show.head(12).iterrows():
        print(f"  {r.full_name:<24} {r.why}")


if __name__ == "__main__":
    main()
