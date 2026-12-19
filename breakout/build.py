"""Build the player-week feature table for the breakout model.

One row per skill player (QB/RB/WR/TE) on an active roster per regular-season week,
2016 to now, plus one row per currently rostered player for the upcoming week.
Every feature uses only information available before that week's kickoff:
- usage trend (snap %, target share, carry share, WOPR, expected fantasy points)
- vacated opportunity (recent team usage of teammates who are out this week)
- game environment (Vegas implied team total, spread, home)
- opponent defense (fantasy points allowed to the position so far this season)
- profile (age, years in league, draft pick)

Labels (full PPR):
- boom:  scores >= the position's weekly starter line (top-24 RB/WR, top-12 QB/TE)
- brk3:  averages that line over this week and the next two
The candidate pool is players NOT already producing at that line (3-game average
below 75% of it), so the model looks for breakouts, not established starters.

Run:  python breakout/build.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
SKILL = ["QB", "RB", "WR", "TE"]
STARTER_RANK = {"QB": 12, "RB": 24, "WR": 24, "TE": 12}
UNAVAILABLE_REPORT = {"Out", "Doubtful"}
# Roster statuses known before kickoff that mean "not playing". INA (game-day inactive) is deliberately
# NOT here: it is announced ~90 minutes before kickoff, so it is not known when the board is made.
AVAILABLE_ROSTER = {"ACT", "INA"}
# Sleeper statuses that mean out long-term. Sleeper's "Out"/"Doubtful" tags are NOT used: before the
# week's injury report they still carry last game's inactive list. The official report decides those.
UNAVAILABLE_SLEEPER = {"IR", "PUP", "Sus", "NA", "COV", "DNR"}
SLEEPER_TEAM = {"LAR": "LA"}  # Sleeper team codes that differ from nflverse
POOL_FRACTION = 0.75


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


# ---------------------------------------------------------------- base table
def base_rows() -> tuple[pd.DataFrame, int, int]:
    ros = load("rosters_weekly")
    ros = ros[(ros.game_type == "REG") & ros.position.isin(SKILL) & ros.gsis_id.notna()]
    ros = ros.sort_values("status").drop_duplicates(["season", "week", "gsis_id"])  # ACT sorts first
    keep = ["season", "week", "team", "position", "gsis_id", "full_name", "status", "birth_date",
            "years_exp", "draft_number", "espn_id", "sleeper_id"]
    ros = ros[keep].copy()

    # Upcoming week: every player's latest roster row this season (so teams on bye last week are kept),
    # with current team and long-term availability from Sleeper. Roster status carries forward, so
    # practice-squad (DEV) and reserve players stay unavailable exactly as they are in history.
    season = int(ros.season.max())
    last_week = int(ros[ros.season == season].week.max())
    nxt = ros[ros.season == season].sort_values("week").drop_duplicates("gsis_id", keep="last").copy()
    nxt = nxt[nxt.week >= last_week - 1]  # on a roster in one of the last two weeks
    nxt["week"] = last_week + 1
    nxt["status"] = nxt.status.replace("INA", "ACT")  # last game's inactive list says nothing about this week
    sl = load("sleeper_players").dropna(subset=["sleeper_id"])
    sl = sl.drop_duplicates("sleeper_id").set_index("sleeper_id")
    nxt["sleeper_team"] = nxt.sleeper_id.map(sl.team).replace(SLEEPER_TEAM)
    nxt["sleeper_injury"] = nxt.sleeper_id.map(sl.injury_status)
    nxt["sleeper_status"] = nxt.sleeper_id.map(sl.status)
    has_sleeper = nxt.sleeper_id.isin(sl.index)
    nxt = nxt[~has_sleeper | nxt.sleeper_team.notna()]  # Sleeper says released / unsigned: drop
    nxt["team"] = nxt.sleeper_team.fillna(nxt.team)
    long_out = nxt.sleeper_injury.isin(UNAVAILABLE_SLEEPER) | nxt.sleeper_status.isin(
        ["Injured Reserve", "Physically Unable to Perform"])
    nxt.loc[long_out, "status"] = "OUT_LIVE"
    nxt = nxt.drop(columns=["sleeper_team", "sleeper_status"])
    base = pd.concat([ros, nxt], ignore_index=True)
    return base, season, last_week + 1


# ---------------------------------------------------------------- weekly production
def weekly_production() -> pd.DataFrame:
    ps = load("player_stats")
    ps = ps[(ps.season_type == "REG") & ps.position.isin(SKILL)].copy()
    ps["pts"] = ps.fantasy_points_ppr  # full PPR
    team_carries = ps.groupby(["season", "week", "team"]).carries.transform("sum")
    ps["carry_share"] = ps.carries / team_carries.replace(0, np.nan)
    ps["touches"] = ps.carries.fillna(0) + ps.targets.fillna(0)
    cols = ["season", "week", "player_id", "opponent_team", "pts", "targets", "carries", "touches",
            "target_share", "air_yards_share", "wopr", "carry_share", "receiving_air_yards"]
    ps = ps[cols].rename(columns={"player_id": "gsis_id"})

    ros = load("rosters_weekly")[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    sn = load("snap_counts")
    sn = sn[sn.game_type == "REG"].merge(ros, left_on="pfr_player_id", right_on="pfr_id")
    sn = sn.groupby(["season", "week", "gsis_id"], as_index=False).offense_pct.max()
    sn = sn.rename(columns={"offense_pct": "snap_pct"})

    ff = load("ff_opportunity")
    ff["season"] = ff.season.astype(int)
    ff["week"] = ff.week.astype(int)
    ff = ff.groupby(["season", "week", "player_id"], as_index=False).total_fantasy_points_exp.sum()
    ff = ff.rename(columns={"player_id": "gsis_id", "total_fantasy_points_exp": "xfp"})

    prod = ps.merge(sn, on=["season", "week", "gsis_id"], how="outer")
    prod = prod.merge(ff, on=["season", "week", "gsis_id"], how="left")
    return prod


# ---------------------------------------------------------------- game environment
def team_games() -> pd.DataFrame:
    """One row per team per game: Vegas, venue, rest, travel and kickoff weather."""
    from weather import venues
    sc = venues()  # corrected stadium, roof and surface
    sc = sc[sc.game_type == "REG"].copy()
    sc["indoor"] = sc.roof.isin(["dome", "closed"]).astype(int)
    sc["grass"] = sc.surface.fillna("").str.strip().eq("grass").astype(int)
    sc["kick_hour"] = pd.to_numeric(sc.gametime.str[:2], errors="coerce")
    sc["primetime"] = (sc.kick_hour >= 19).astype(int)  # Eastern time
    sc["neutral"] = sc.location.eq("Neutral").astype(int)

    wx_path = DATA / "game_weather.parquet"
    wx = pd.read_parquet(wx_path) if wx_path.exists() else pd.DataFrame(columns=["game_id"])
    sc = sc.merge(wx[[c for c in ["game_id", "temp_f", "wind_mph", "gust_mph", "precip_in", "snow_in"]
                      if c in wx.columns]], on="game_id", how="left")
    indoor = sc.indoor == 1
    for col, val in {"temp_f": 70.0, "wind_mph": 0.0, "gust_mph": 0.0, "precip_in": 0.0, "snow_in": 0.0}.items():
        if col not in sc:
            sc[col] = np.nan
        sc.loc[indoor, col] = val

    # Travel: distance from each team's usual home stadium (most common that season) to the game.
    from weather import STADIUMS
    home_sid = (sc[sc.location != "Neutral"].groupby(["season", "home_team"]).stadium_id
                .agg(lambda x: x.mode().iloc[0]).rename("home_sid").reset_index())

    common = ["season", "week", "game_id", "stadium_id", "indoor", "retractable", "grass", "primetime",
              "div_game", "temp_f", "wind_mph", "gust_mph", "precip_in", "snow_in"]
    home = sc[common].assign(team=sc.home_team, opp=sc.away_team, home=1 - sc.neutral, spread=sc.spread_line,
                             total=sc.total_line, rest_days=sc.home_rest, opp_rest_days=sc.away_rest)
    away = sc[common].assign(team=sc.away_team, opp=sc.home_team, home=0, spread=-sc.spread_line,
                             total=sc.total_line, rest_days=sc.away_rest, opp_rest_days=sc.home_rest)
    tg = pd.concat([home, away], ignore_index=True)
    tg["implied_total"] = tg.total / 2 + tg.spread / 2  # spread > 0 = this team favored
    tg["rest_diff"] = tg.rest_days - tg.opp_rest_days
    tg = tg.merge(home_sid.rename(columns={"home_team": "team"}), on=["season", "team"], how="left")

    def _miles(a, b):
        if a not in STADIUMS or b not in STADIUMS:
            return np.nan
        (la1, lo1), (la2, lo2) = np.radians(STADIUMS[a]), np.radians(STADIUMS[b])
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        return 3958.8 * 2 * np.arcsin(np.sqrt(h))
    pairs = tg[["home_sid", "stadium_id"]].drop_duplicates()
    pairs["travel_miles"] = [_miles(a, b) for a, b in zip(pairs.home_sid, pairs.stadium_id)]
    tg = tg.merge(pairs, on=["home_sid", "stadium_id"], how="left")
    return tg.drop(columns=["game_id", "stadium_id", "home_sid"])


def defense_allowed(prod: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date fantasy points each defense allowed to each position, before the week."""
    pos = base[["season", "week", "gsis_id", "position"]].drop_duplicates(["season", "week", "gsis_id"])
    p = prod.dropna(subset=["opponent_team", "pts"]).merge(pos, on=["season", "week", "gsis_id"])
    d = p.groupby(["season", "week", "opponent_team", "position"], as_index=False).pts.sum()
    d = d.sort_values(["season", "week"])
    g = d.groupby(["season", "opponent_team", "position"]).pts
    d["allowed_std"] = g.transform(lambda s: s.shift(1).expanding().mean())
    league = d.groupby(["season", "week", "position"]).allowed_std.transform("mean")
    d["opp_allowed_vs_avg"] = d.allowed_std / league
    d = d.rename(columns={"opponent_team": "opp"})[["season", "week", "opp", "position", "opp_allowed_vs_avg"]]
    # carry the latest value forward to weeks a defense has not played yet (byes, upcoming week)
    return d


def defense_through_now(prod: pd.DataFrame, base: pd.DataFrame, season: int) -> pd.DataFrame:
    """For the upcoming week: points each defense allowed per position per game this season, including
    its most recent game, divided by the league average of the same."""
    pos = base[["season", "week", "gsis_id", "position"]].drop_duplicates(["season", "week", "gsis_id"])
    p = prod[prod.season == season].dropna(subset=["opponent_team", "pts"]).merge(pos, on=["season", "week", "gsis_id"])
    d = p.groupby(["week", "opponent_team", "position"], as_index=False).pts.sum()
    m = d.groupby(["opponent_team", "position"], as_index=False).pts.mean()
    m["opp_allowed_vs_avg"] = m.pts / m.groupby("position").pts.transform("mean")
    return m.rename(columns={"opponent_team": "opp"})[["opp", "position", "opp_allowed_vs_avg"]]


# ---------------------------------------------------------------- features
ROLL_COLS = ["pts", "snap_pct", "target_share", "air_yards_share", "wopr", "carry_share", "touches", "xfp",
             "targets", "carries"]


def build() -> pd.DataFrame:
    base, cur_season, cur_week = base_rows()
    prod = weekly_production()
    df = base.merge(prod.drop(columns=["opponent_team"]), on=["season", "week", "gsis_id"], how="left")
    df["played"] = df.snap_pct.fillna(0).gt(0) | df.pts.notna()
    df = df.sort_values(["gsis_id", "season", "week"]).reset_index(drop=True)
    df["t"] = df.season * 100 + df.week

    # Rolling usage over played games, then shifted so week w only sees games before w.
    played = df[df.played].copy()
    gp = played.groupby("gsis_id")
    for c in ROLL_COLS:
        if c != "snap_pct":  # a missing snap row is unknown, not 0% (rolling means skip NaN)
            played[c] = played[c].fillna(0)
        played[f"{c}_r1"] = played[c]
        played[f"{c}_r3"] = gp[c].transform(lambda s: s.rolling(3, min_periods=1).mean())
        played[f"{c}_r6"] = gp[c].transform(lambda s: s.rolling(6, min_periods=1).mean())
    played["pts_max3"] = gp.pts.transform(lambda s: s.rolling(3, min_periods=1).max())
    played["last_t"] = played.t
    roll = [c for c in played.columns if c.endswith(("_r1", "_r3", "_r6"))] + ["pts_max3", "last_t"]
    df = df.join(played[roll])
    df[roll] = df.groupby("gsis_id")[roll].shift(1)
    df[roll] = df.groupby("gsis_id")[roll].ffill()
    df["games_season"] = df.groupby(["gsis_id", "season"]).played.transform(
        lambda s: s.astype(int).shift(1).fillna(0).cumsum())
    last_season = (df.last_t // 100)
    df["weeks_since_played"] = np.where(last_season == df.season, df.week - df.last_t % 100,
                                        np.where(df.last_t.isna(), np.nan, 30))
    df["new_season_carryover"] = (last_season < df.season).astype(int)

    # Trend: last game vs 6-game baseline.
    for c in ["snap_pct", "target_share", "carry_share", "touches", "xfp"]:
        df[f"{c}_trend"] = df[f"{c}_r1"] - df[f"{c}_r6"]
    df["luck_r3"] = df.pts_r3 - df.xfp_r3  # negative = unlucky, due for positive regression

    # Availability this week.
    inj = load("injuries")
    inj = inj[inj.game_type == "REG"].drop_duplicates(["season", "week", "gsis_id"], keep="last")
    inj = inj[["season", "week", "gsis_id", "report_status", "practice_status"]]
    df = df.merge(inj, on=["season", "week", "gsis_id"], how="left")
    # Only what is known before kickoff: the injury report (Out/Doubtful) and pre-game roster status.
    df["unavailable"] = df.report_status.isin(UNAVAILABLE_REPORT) | ~df.status.isin(AVAILABLE_ROSTER)
    upc_rows = (df.season == cur_season) & (df.week == cur_week)
    no_report = upc_rows & df.report_status.isna()
    # Before the week's report is out, Sleeper's Questionable tag stands in for it.
    df.loc[no_report, "report_status"] = df.loc[no_report, "sleeper_injury"].where(
        df.loc[no_report, "sleeper_injury"] == "Questionable")
    df["questionable"] = (df.report_status == "Questionable").astype(int)
    df["dnp_practice"] = df.practice_status.fillna("").str.startswith("Did Not").astype(int)
    df["limited_practice"] = df.practice_status.fillna("").str.startswith("Limited").astype(int)

    # Vacated opportunity: recent usage of teammates who are out this week.
    recent = df.weeks_since_played.le(3)
    out = df[df.unavailable & recent]
    vac = out.groupby(["season", "week", "team"]).agg(
        vac_target_share=("target_share_r3", "sum"), vac_carry_share=("carry_share_r3", "sum"),
        vac_xfp=("xfp_r3", "sum"))
    vac_pos = out.groupby(["season", "week", "team", "position"]).agg(vac_xfp_same_pos=("xfp_r3", "sum"))
    df = df.merge(vac, on=["season", "week", "team"], how="left").merge(
        vac_pos, on=["season", "week", "team", "position"], how="left")
    for c in ["vac_target_share", "vac_carry_share", "vac_xfp", "vac_xfp_same_pos"]:
        df[c] = df[c].fillna(0)

    # Game environment and opponent.
    df = df.merge(team_games(), on=["season", "week", "team"], how="left")
    dfa = defense_allowed(prod, base)
    df = df.merge(dfa, on=["season", "week", "opp", "position"], how="left")
    # Upcoming week: each defense's season average through its most recent game, vs the league.
    upc = (df.season == cur_season) & (df.week == cur_week)
    latest = defense_through_now(prod, base, cur_season)
    fill = df[upc].merge(latest, on=["opp", "position"], how="left", suffixes=("", "_l")).opp_allowed_vs_avg_l.values
    df.loc[upc, "opp_allowed_vs_avg"] = fill

    # Profile.
    bd = pd.to_datetime(df.birth_date, errors="coerce")
    df["age"] = df.season - bd.dt.year
    df["draft_number"] = pd.to_numeric(df.draft_number, errors="coerce").fillna(300)
    df["years_exp"] = pd.to_numeric(df.years_exp, errors="coerce")
    df["pos_code"] = df.position.map({p: i for i, p in enumerate(SKILL)})

    # Labels.
    df = df[df.opp.notna()]  # drop bye weeks
    thr = starter_lines(df)
    df["threshold"] = df.position.map(thr)
    df["pts_w"] = np.where(df.played, df.pts.fillna(0), 0.0)
    df.loc[(df.season == cur_season) & (df.week == cur_week), "pts_w"] = np.nan  # not played yet
    df["boom"] = (df.pts_w >= df.threshold).astype(float)
    df = df.sort_values(["gsis_id", "season", "week"])
    g = df.groupby(["gsis_id", "season"]).pts_w
    nxt3 = (df.pts_w + g.shift(-1) + g.shift(-2)) / 3
    df["brk3"] = (nxt3 >= df.threshold).astype(float)
    df.loc[nxt3.isna(), "brk3"] = np.nan
    upcoming = (df.season == cur_season) & (df.week == cur_week)
    df.loc[upcoming, ["boom", "brk3", "pts_w"]] = np.nan
    df["upcoming"] = upcoming

    # Candidate pool: available, and not already producing at the starter line.
    df["in_pool"] = ~df.unavailable & (df.pts_r3.isna() | (df.pts_r3 < POOL_FRACTION * df.threshold))
    print("Starter lines (PPR):", thr)
    return df


def starter_lines(df: pd.DataFrame) -> dict[str, float]:
    """Median over weeks of the Nth-best PPR score at each position."""
    p = df[df.played & df.pts.notna()]
    out = {}
    for pos, n in STARTER_RANK.items():
        wk = p[p.position == pos].groupby(["season", "week"]).pts.apply(
            lambda s: s.nlargest(n).iloc[-1] if len(s) >= n else np.nan)
        out[pos] = round(float(wk.median()), 1)
    return out


if __name__ == "__main__":
    t = build()
    up = t[t.upcoming]
    sc = load("schedules")
    wk = sc[(sc.season == up.season.iloc[0]) & (sc.week == up.week.iloc[0]) & (sc.game_type == "REG")]
    missing = sorted((set(wk.home_team) | set(wk.away_team)) - set(up.team))
    assert not missing, f"teams playing this week with no player rows: {missing}"
    t.to_parquet(DATA / "features.parquet")
    print(f"{len(t):,} player-weeks; pool {int(t.in_pool.sum()):,}; "
          f"upcoming week rows {int(t.upcoming.sum())} ({int((t.upcoming & t.in_pool).sum())} in pool)")
    lab = t[t.in_pool & t.boom.notna()]
    print(f"pool boom rate {lab.boom.mean():.3f}, 3-week breakout rate {lab.brk3.mean():.3f}")
