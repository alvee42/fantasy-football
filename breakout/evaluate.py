"""Evaluate a list of your own players (starters, bench, free agents) for the upcoming week.

Reads breakout/my_players.txt ("Name | app projection" per line, grouped by [section]) and prints
projected PPR points, boom and bust chances, a profile, and the top reasons for each player.
Players marked unavailable (IR, practice squad, etc.) are still shown, with their status.

    python breakout/evaluate.py [path/to/list.txt]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from model import FEATURES, LABELS, _fmt
from weekly import RELEVANT_MIN, boom_lines, fit, profile

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "output"


def norm(name: str) -> str:
    n = re.sub(r"[^a-z ]", "", name.lower().replace("-", " "))
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n).split().__str__()


def read_list(path: Path) -> pd.DataFrame:
    rows, section = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        name, _, proj = line.partition("|")
        rows.append(dict(section=section, name=name.strip(),
                         app_proj=float(proj) if proj.strip() else np.nan))
    return pd.DataFrame(rows)


def why(model, X: pd.DataFrame, sign: int, k: int = 3) -> list[str]:
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    out = []
    for row, v in zip(contrib, X.to_numpy()):
        idx = [i for i in np.argsort(sign * row)[::-1] if sign * row[i] > 0 and FEATURES[i] != "pos_code"][:k]
        out.append("; ".join(f"{LABELS[FEATURES[i]]} {_fmt(FEATURES[i], v[i])}" for i in idx))
    return out


def main(path: Path) -> None:
    want = read_list(path)
    df = pd.read_parquet(DATA / "features.parquet")
    lines = boom_lines(df)
    df["boom_line"] = df.position.map(lines)
    df["bust_line"] = df.threshold / 2
    df["big"] = np.where(df.pts_w.isna(), np.nan, (df.pts_w >= df.boom_line).astype(float))
    df["dud"] = np.where(df.pts_w.isna(), np.nan, (df.pts_w < df.bust_line).astype(float))
    relevant = (df.pts_r6.fillna(0) >= RELEVANT_MIN) | (df.xfp_r6.fillna(0) >= RELEVANT_MIN)
    hist = df[~df.unavailable & relevant & ~df.upcoming]
    m_pts, m_big, m_dud = fit(hist, "pts_w", "regression"), fit(hist, "big", "binary"), fit(hist, "dud", "binary")

    up = df[df.upcoming].copy()
    up["key"] = up.full_name.map(norm)
    want["key"] = want.name.map(norm)
    m = want.merge(up, on="key", how="left")
    missing = m[m.gsis_id.isna()].name.tolist()
    m = m[m.gsis_id.notna()].copy()
    X = m[FEATURES]
    m["exp_pts"], m["p_boom"], m["p_bust"] = m_pts.predict(X), m_big.predict(X), m_dud.predict(X)
    m["profile"] = m.apply(profile, axis=1)
    m["upside_from"] = why(m_big, X, +1)
    m["risk_from"] = why(m_dud, X, +1)
    m["status"] = np.where(m.unavailable, m.status.replace({"OUT_LIVE": "IR/out", "DEV": "practice squad",
                                                            "RES": "reserve"}),
                           m.report_status.fillna(m.sleeper_injury).fillna(""))
    m["vs_app"] = m.exp_pts - m.app_proj
    # Flex rank among every available RB/WR/TE this week, for context
    allp = up[up.position.isin(["RB", "WR", "TE"]) & ~up.unavailable].copy()
    allp["exp_pts"] = m_pts.predict(allp[FEATURES])
    pos_rank = allp.groupby("position").exp_pts.rank(ascending=False, method="first")
    rank = dict(zip(allp.gsis_id, allp.position + pos_rank.astype(int).astype(str)))
    m["pos_rank"] = m.gsis_id.map(rank).fillna("-")

    cols = ["section", "full_name", "pos_rank", "team", "opp", "status", "app_proj", "exp_pts", "vs_app",
            "p_boom", "p_bust", "profile", "pts_r3", "xfp_r3", "snap_pct_r3", "target_share_r3",
            "implied_total", "wind_mph", "upside_from", "risk_from"]
    res = m.sort_values(["section", "exp_pts"], ascending=[False, False])[cols]
    OUT.mkdir(exist_ok=True)
    out_path = OUT / f"my_players_{int(up.season.iloc[0])}_wk{int(up.week.iloc[0]):02d}.csv"
    res.to_csv(out_path, index=False)
    pd.options.display.width = 250
    pd.options.display.max_colwidth = 80
    for sec, g in res.groupby("section", sort=False):
        print(f"\n== {sec} ==")
        print(g.drop(columns=["section", "upside_from", "risk_from"]).round(2).to_string(index=False))
    if missing:
        print("\nNot found on a current roster:", missing)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "my_players.txt")
