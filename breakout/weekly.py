"""This week's boom/bust board for start/sit: every available fantasy-relevant player.

For each available QB/RB/WR/TE (not IR/Out, on a current roster) it predicts:
- exp_pts: expected PPR points (LightGBM regression)
- p_boom:  chance of a big game (>= the position's weekly top-12 line; top-6 for QB/TE)
- p_bust:  chance of a dud (< half the position's starter line: RB24, WR24, QB12, TE12)

Backtest: train on earlier seasons, score each season from 2020, and compare the
model's ranking against the 3-game expected-fantasy-points baseline (AUC, and MAE for points).

Run after build.py:  python breakout/weekly.py
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

from model import FEATURES, PARAMS, ROUNDS, monotone, reasons

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "output"
BOOM_RANK = {"QB": 6, "RB": 12, "WR": 12, "TE": 6}
RELEVANT_MIN = 6.0  # PPR points or expected points per game over the last 6 games
FIRST_TEST = 2020


def boom_lines(df: pd.DataFrame) -> dict[str, float]:
    p = df[df.played & df.pts.notna()]
    out = {}
    for pos, n in BOOM_RANK.items():
        wk = p[p.position == pos].groupby(["season", "week"]).pts.apply(
            lambda s: s.nlargest(n).iloc[-1] if len(s) >= n else np.nan)
        out[pos] = round(float(wk.median()), 1)
    return out


def fit(d: pd.DataFrame, target: str, objective: str) -> lgb.Booster:
    d = d.dropna(subset=[target])
    params = {**PARAMS, "objective": objective, **monotone(+1 if target == "dud" else -1)}
    ds = lgb.Dataset(d[FEATURES], d[target], categorical_feature=["pos_code"])
    return lgb.train(params, ds, num_boost_round=ROUNDS)


FLEX = ["RB", "WR", "TE"]
FLEX_N = 200


def profile(r: pd.Series) -> str:
    """Plain-language label from the boom and bust chances (cutoffs are a design choice)."""
    if r.p_boom >= 0.35 and r.p_bust < 0.15:
        return "Smash"
    if r.p_boom >= 0.25 and r.p_bust >= 0.25:
        return "Volatile"
    if r.p_boom >= 0.25:
        return "Upside"
    if r.p_bust >= 0.35:
        return "Bust risk"
    if r.p_bust < 0.20:
        return "Safe floor"
    return "Middling"


def flex_board(up: pd.DataFrame, season: int, week: int) -> None:
    """Top FLEX_N RB/WR/TE by projected PPR points, with boom/bust chances."""
    f = up[up.position.isin(FLEX)].sort_values("exp_pts", ascending=False).head(FLEX_N).copy()
    f["flex_rank"] = np.arange(1, len(f) + 1)
    f["pos_rank"] = f.groupby("position").exp_pts.rank(ascending=False, method="first").astype(int)
    f["pos_rank"] = f.position + f.pos_rank.astype(str)
    f["boom_at"], f["bust_under"] = f.boom_line, f.bust_line
    f["profile"] = f.apply(profile, axis=1)
    f["venue"] = np.where(f.home == 1, "home", "away") + np.where(f.indoor == 1, ", indoor", ", outdoor")
    cols = ["flex_rank", "full_name", "pos_rank", "team", "opp", "venue", "implied_total", "injury", "pct_rostered",
            "exp_pts", "p_boom", "p_bust", "profile", "boom_at", "bust_under", "pts_r3", "xfp_r3",
            "rest_days", "opp_rest_days", "travel_miles", "temp_f", "wind_mph", "gust_mph", "precip_in", "snow_in",
            "boom_why"]
    path = OUT / f"flex_top{FLEX_N}_{season}_wk{week:02d}.csv"
    f[cols].to_csv(path, index=False)
    print(f"\nTop {len(f)} RB/WR/TE -> {path}")
    print(f.profile.value_counts().to_string())


def main() -> None:
    df = pd.read_parquet(DATA / "features.parquet")
    lines = boom_lines(df)
    df["boom_line"] = df.position.map(lines)
    df["bust_line"] = df.threshold / 2
    df["big"] = np.where(df.pts_w.isna(), np.nan, (df.pts_w >= df.boom_line).astype(float))
    df["dud"] = np.where(df.pts_w.isna(), np.nan, (df.pts_w < df.bust_line).astype(float))
    relevant = (df.pts_r6.fillna(0) >= RELEVANT_MIN) | (df.xfp_r6.fillna(0) >= RELEVANT_MIN)
    pool = df[~df.unavailable & relevant]
    hist = pool[~pool.upcoming]
    print("Boom lines (PPR):", lines, "| bust lines:", {k: round(v / 2, 1) for k, v in
                                                       df.groupby("position").threshold.first().items()})

    rows = []
    for s in sorted(hist.season.unique()):
        if s < FIRST_TEST:
            continue
        tr, te = hist[hist.season < s], hist[hist.season == s].dropna(subset=["pts_w"])
        rows.append({
            "season": s,
            "mae_model": mean_absolute_error(te.pts_w, fit(tr, "pts_w", "regression").predict(te[FEATURES])),
            "mae_xfp": mean_absolute_error(te.pts_w, te.xfp_r3.fillna(0)),
            "boom_auc_model": roc_auc_score(te.big, fit(tr, "big", "binary").predict(te[FEATURES])),
            "boom_auc_xfp": roc_auc_score(te.big, te.xfp_r3.fillna(0)),
            "bust_auc_model": roc_auc_score(te.dud, fit(tr, "dud", "binary").predict(te[FEATURES])),
            "bust_auc_xfp": roc_auc_score(te.dud, -te.xfp_r3.fillna(0)),
        })
    bt = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    bt.to_csv(OUT / "backtest_boom_bust.csv", index=False)
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 220
    print("\nBacktest (higher AUC / lower MAE is better):")
    print(bt.to_string(index=False))

    # Score every available player this week; the board keeps the relevant ones, the flex list the top N.
    up = df[df.upcoming & ~df.unavailable].copy()
    m_pts, m_big, m_dud = fit(hist, "pts_w", "regression"), fit(hist, "big", "binary"), fit(hist, "dud", "binary")
    up["exp_pts"] = m_pts.predict(up[FEATURES])
    up["p_boom"] = m_big.predict(up[FEATURES])
    up["p_bust"] = m_dud.predict(up[FEATURES])
    up["boom_why"] = reasons(m_big, up[FEATURES])
    es = pd.read_parquet(DATA / "espn_ownership.parquet")
    up["espn_id"] = up.espn_id.astype("string").str.replace(r"\.0$", "", regex=True)
    up = up.merge(es[["espn_id", "pct_rostered"]].astype({"espn_id": "string"}), on="espn_id", how="left")
    up["pos_rank"] = up.groupby("position").exp_pts.rank(ascending=False).astype(int)
    up["injury"] = up.report_status.fillna(up.sleeper_injury).fillna("")  # official report, else Sleeper
    season, week = int(df[df.upcoming].season.iloc[0]), int(df[df.upcoming].week.iloc[0])
    flex_board(up, season, week)
    up = up[(up.pts_r6.fillna(0) >= RELEVANT_MIN) | (up.xfp_r6.fillna(0) >= RELEVANT_MIN)].copy()
    up["pos_rank"] = up.groupby("position").exp_pts.rank(ascending=False).astype(int)
    cols = ["full_name", "position", "pos_rank", "team", "opp", "implied_total", "injury", "pct_rostered",
            "exp_pts", "p_boom", "p_bust", "pts_r3", "xfp_r3", "boom_why"]
    up = up.sort_values(["position", "exp_pts"], ascending=[True, False])[cols]
    path = OUT / f"boom_bust_{season}_wk{week:02d}.csv"
    up.to_csv(path, index=False)
    print(f"\nWeek {week} boom/bust board -> {path} ({len(up)} players)")
    for pos, n in [("QB", 15), ("RB", 30), ("WR", 36), ("TE", 15)]:
        print(f"\n{pos}")
        print(up[up.position == pos].head(n).drop(columns=["position", "boom_why"]).to_string(index=False))


if __name__ == "__main__":
    main()
