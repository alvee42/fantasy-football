"""Pull every free data source the breakout model uses and cache it under breakout/data/.

Sources
- nflverse (via nflreadpy): weekly player stats, weekly rosters, snap counts, injury
  reports, schedules with Vegas lines, expected fantasy points (ff_opportunity), players.
- Sleeper public API: current team and injury status for every player (live filter).
- ESPN fantasy API: % rostered, % started and weekly change (live "price" signal).

Run:  python breakout/fetch.py            (re-pulls the current season, keeps history cached)
      python breakout/fetch.py --all      (re-pulls everything)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nflreadpy as nfl
import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
FIRST_SEASON = 2016
HEADERS = {"User-Agent": "Mozilla/5.0 (fantasy-breakout-model)"}

NFLVERSE = {
    "player_stats": nfl.load_player_stats,
    "rosters_weekly": nfl.load_rosters_weekly,
    "snap_counts": nfl.load_snap_counts,
    "injuries": nfl.load_injuries,
    "schedules": nfl.load_schedules,
    "ff_opportunity": nfl.load_ff_opportunity,
}


def _pull_seasonal(name: str, loader, seasons: list[int], current: int, refresh_all: bool) -> pd.DataFrame:
    """Cache one parquet per season; past seasons are only downloaded once."""
    out = []
    for s in seasons:
        path = DATA / name / f"{s}.parquet"
        if path.exists() and not refresh_all and s != current:
            out.append(pd.read_parquet(path))
            continue
        try:
            df = loader([s]).to_pandas()
        except Exception as e:  # a season a dataset does not cover yet
            print(f"  skip {name} {s}: {str(e)[:90]}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fetch_sleeper() -> pd.DataFrame:
    r = requests.get("https://api.sleeper.app/v1/players/nfl", headers=HEADERS, timeout=90)
    r.raise_for_status()
    rows = []
    for pid, p in r.json().items():
        if p.get("position") not in ("QB", "RB", "WR", "TE"):
            continue
        rows.append({
            "sleeper_id": pid,
            "full_name": p.get("full_name"),
            "team": p.get("team"),
            "position": p.get("position"),
            "status": p.get("status"),
            "injury_status": p.get("injury_status"),
            "injury_body_part": p.get("injury_body_part"),
            "depth_chart_order": p.get("depth_chart_order"),
            "espn_id": str(p["espn_id"]) if p.get("espn_id") else None,
            "gsis_id": (p.get("gsis_id") or "").strip() or None,
        })
    return pd.DataFrame(rows)


def fetch_espn_ownership(season: int) -> pd.DataFrame:
    url = (f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}"
           "/segments/0/leaguedefaults/3?view=kona_player_info")
    flt = {"players": {"limit": 2000, "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
                       "filterSlotIds": {"value": [0, 2, 4, 6]}}}
    r = requests.get(url, headers={**HEADERS, "X-Fantasy-Filter": json.dumps(flt)}, timeout=60)
    r.raise_for_status()
    rows = []
    for p in r.json().get("players", []):
        pl = p.get("player", {})
        own = pl.get("ownership", {}) or {}
        rows.append({
            "espn_id": str(pl.get("id")),
            "espn_name": pl.get("fullName"),
            "pct_rostered": own.get("percentOwned"),
            "pct_rostered_change": own.get("percentChange"),
            "pct_started": own.get("percentStarted"),
            "espn_injury_status": pl.get("injuryStatus"),
        })
    return pd.DataFrame(rows)


def main(refresh_all: bool = False) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    current = nfl.get_current_season()
    seasons = list(range(FIRST_SEASON, current + 1))
    print(f"Season {current}, week {nfl.get_current_week()}")
    for name, loader in NFLVERSE.items():
        df = _pull_seasonal(name, loader, seasons, current, refresh_all)
        df.to_parquet(DATA / f"{name}.parquet")
        print(f"  {name}: {len(df):,} rows")
    sl = fetch_sleeper()
    sl.to_parquet(DATA / "sleeper_players.parquet")
    print(f"  sleeper_players: {len(sl):,} rows")
    es = fetch_espn_ownership(current)
    es.to_parquet(DATA / "espn_ownership.parquet")
    print(f"  espn_ownership: {len(es):,} rows")


if __name__ == "__main__":
    main(refresh_all="--all" in sys.argv)
