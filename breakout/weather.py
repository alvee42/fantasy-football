"""Game-day weather for every regular-season game since 2016, from Open-Meteo (free, no key).

- Past games: Open-Meteo historical archive (ERA5 reanalysis), hourly at the stadium.
- Recent and upcoming games: Open-Meteo forecast API (best-match model blend, up to 16 days ahead;
  for the last few weeks it returns what the models analysed, since the archive lags ~5 days).
- Each game takes the average temperature and the strongest wind/gust over the 4 hours from kickoff,
  and the total rain/snow in that window. Kickoff (nflverse gametime) is US Eastern time.
- Indoor games (dome, or retractable roof closed) are not fetched: build.py treats them as calm, 70F, dry.

Past games are cached in data/game_weather.parquet and fetched once; recent and upcoming games are
re-fetched every run, so the forecast firms up as kickoff approaches. Run after fetch.py:
    python breakout/weather.py
"""
from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
CACHE = DATA / "game_weather.parquet"
FIRST_SEASON = 2016
ARCHIVE_LAG_DAYS = 10  # games newer than this use the forecast API; older ones the archive
HOURLY = "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation,snowfall"
UNITS = dict(temperature_unit="fahrenheit", wind_speed_unit="mph", precipitation_unit="inch",
             timezone="America/New_York")
GAME_HOURS = 4

# nflverse stadium_id -> (lat, lon)
STADIUMS = {
    "ATL00": (33.758, -84.401), "ATL97": (33.755, -84.401), "BAL00": (39.278, -76.623),
    "BOS00": (42.091, -71.264), "BUF00": (42.774, -78.787), "BUF01": (42.774, -78.787),
    "CAR00": (35.226, -80.853), "CHI98": (41.862, -87.617), "CIN00": (39.095, -84.516),
    "CLE00": (41.506, -81.700), "DAL00": (32.748, -97.093), "DEN00": (39.744, -105.020),
    "DET00": (42.340, -83.046), "GNB00": (44.501, -88.062), "HOU00": (29.685, -95.411),
    "IND00": (39.760, -86.164), "JAX00": (30.324, -81.637), "KAN00": (39.049, -94.484),
    "LAX01": (33.953, -118.339), "LAX97": (33.864, -118.261), "LAX99": (34.014, -118.288),
    "MIA00": (25.958, -80.239), "MIN01": (44.974, -93.258), "NAS00": (36.166, -86.771),
    "NOR00": (29.951, -90.081), "NYC01": (40.813, -74.074), "OAK00": (37.752, -122.201),
    "PHI00": (39.901, -75.168), "PHO00": (33.528, -112.263), "PIT00": (40.447, -80.016),
    "SDG00": (32.783, -117.120), "SEA00": (47.595, -122.332), "SFO01": (37.403, -121.970),
    "TAM00": (27.976, -82.503), "VEG00": (36.091, -115.184), "WAS00": (38.908, -76.864),
    # international
    "LON00": (51.556, -0.280), "LON01": (51.456, -0.342), "LON02": (51.604, -0.066),
    "FRA00": (50.069, 8.645), "GER00": (48.219, 11.625), "MUN01": (48.219, 11.625),
    "MEX00": (19.303, -99.150), "MAD01": (40.453, -3.688), "PAR00": (48.924, 2.360),
    "MEL00": (-37.820, 144.983), "RIO00": (-22.912, -43.230), "SAO00": (-23.545, -46.474),
    "DUB00": (53.361, -6.251), "BER00": (52.515, 13.239),
}
INDOOR_ROOFS = {"dome", "closed"}

# nflverse gives some international games the home team's US stadium; these are where they were played.
GAME_STADIUM_FIX = {
    "2025_01_KC_LAC": "SAO00", "2025_04_MIN_PIT": "DUB00", "2025_05_MIN_CLE": "LON02",
    "2025_06_DEN_NYJ": "LON02", "2025_07_LA_JAX": "LON00", "2025_10_ATL_IND": "BER00",
    "2025_11_WAS_MIA": "MAD01", "2026_05_PHI_JAX": "LON02",
}
# Roof type of each venue where nflverse is wrong or blank (open-air grounds listed as domes, etc.).
STADIUM_ROOF_FIX = {"SAO00": "outdoors", "DUB00": "outdoors", "LON00": "outdoors", "LON01": "outdoors",
                    "LON02": "outdoors", "BER00": "outdoors", "FRA00": "outdoors", "GER00": "outdoors",
                    "MUN01": "outdoors", "MEL00": "outdoors", "PAR00": "outdoors", "RIO00": "outdoors",
                    "MEX00": "outdoors"}


def venues() -> pd.DataFrame:
    """Schedule rows with a corrected stadium_id, roof and surface for every game.

    - International games nflverse files under a US stadium are moved to the real venue.
    - A blank roof (future retractable-roof games) takes the stadium's usual roof; retractable stadiums
      default to their most common setting (open or closed).
    - A blank surface takes the stadium's most recent known surface.
    """
    sc = pd.read_parquet(DATA / "schedules.parquet").copy()
    sc["stadium_id"] = sc.game_id.map(GAME_STADIUM_FIX).fillna(sc.stadium_id)
    fixed = sc.game_id.isin(GAME_STADIUM_FIX)
    sc.loc[fixed, ["roof", "surface"]] = [None, ""]
    sc["roof"] = sc.stadium_id.map(STADIUM_ROOF_FIX).fillna(sc.roof)
    known = sc[sc.roof.notna()]
    usual_roof = known.groupby("stadium_id").roof.agg(lambda x: x.mode().iloc[0])
    sc["roof"] = sc.roof.fillna(sc.stadium_id.map(usual_roof))
    retract = set(known[known.roof.isin(["open", "closed"])].stadium_id)
    sc["retractable"] = (sc.roof.isin(["open", "closed"]) | sc.stadium_id.isin(retract)).astype(int)
    sc["surface"] = sc.surface.fillna("").str.strip().replace("", np.nan)
    last_surface = sc.dropna(subset=["surface"]).sort_values("gameday").groupby("stadium_id").surface.last()
    sc["surface"] = sc.surface.fillna(sc.stadium_id.map(last_surface)).fillna("")
    return sc


def games() -> pd.DataFrame:
    sc = venues()
    sc = sc[(sc.game_type == "REG") & (sc.season >= FIRST_SEASON)].copy()
    sc["kickoff"] = pd.to_datetime(sc.gameday + " " + sc.gametime.fillna("13:00"))
    return sc[["game_id", "season", "stadium_id", "roof", "kickoff"]]


def _get(url: str, params: dict) -> dict:
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 429:  # rate limited: back off
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def _hourly(url: str, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    js = _get(url, dict(latitude=lat, longitude=lon, start_date=start.isoformat(), end_date=end.isoformat(),
                        hourly=HOURLY, **UNITS))
    h = pd.DataFrame(js["hourly"])
    h["time"] = pd.to_datetime(h.time)
    return h.set_index("time")


def _summarise(g: pd.DataFrame, h: pd.DataFrame) -> list[dict]:
    out = []
    for r in g.itertuples():
        start = r.kickoff.floor("h")
        w = h.loc[start: start + pd.Timedelta(hours=GAME_HOURS - 1)]
        if w.empty or w.temperature_2m.isna().all():
            continue
        out.append(dict(game_id=r.game_id, temp_f=w.temperature_2m.mean(), wind_mph=w.wind_speed_10m.max(),
                        gust_mph=w.wind_gusts_10m.max(), precip_in=w.precipitation.sum(),
                        snow_in=w.snowfall.sum()))  # inches (precipitation_unit=inch also sets snowfall)
    return out


def fetch_weather() -> pd.DataFrame:
    g = games()
    g = g[~g.roof.isin(INDOOR_ROOFS)]
    missing = sorted(set(g.stadium_id) - set(STADIUMS))
    if missing:
        print("No coordinates for stadium ids (skipped):", missing)
    g = g[g.stadium_id.isin(STADIUMS)]

    today = date.today()
    recent_cut = pd.Timestamp(today - timedelta(days=ARCHIVE_LAG_DAYS))
    horizon = pd.Timestamp(today + timedelta(days=15))
    cached = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["game_id", "source"])
    keep = cached[(cached.source == "archive") & ~cached.game_id.isin(GAME_STADIUM_FIX)]

    old = g[(g.kickoff < recent_cut) & ~g.game_id.isin(keep.game_id)]
    new = g[(g.kickoff >= recent_cut) & (g.kickoff <= horizon)]
    rows = []
    # Archive: one request per stadium per season (Sept-Feb, ~11 call-units of the 10,000/day free quota)
    for (sid, season), grp in old.groupby(["stadium_id", "season"]):
        lat, lon = STADIUMS[sid]
        h = _hourly("https://archive-api.open-meteo.com/v1/archive", lat, lon,
                    grp.kickoff.min().date(), (grp.kickoff.max() + pd.Timedelta(days=1)).date())
        rows += [dict(r, source="archive") for r in _summarise(grp, h)]
        time.sleep(0.3)
    # Forecast: one request per stadium covering the recent and upcoming games there
    for sid, grp in new.groupby("stadium_id"):
        lat, lon = STADIUMS[sid]
        h = _hourly("https://api.open-meteo.com/v1/forecast", lat, lon,
                    grp.kickoff.min().date(), (grp.kickoff.max() + pd.Timedelta(days=1)).date())
        rows += [dict(r, source="forecast") for r in _summarise(grp, h)]
        time.sleep(0.3)

    fresh = pd.DataFrame(rows)
    out = pd.concat([keep, fresh], ignore_index=True).drop_duplicates("game_id", keep="last")
    out["fetched"] = pd.Timestamp.now().floor("s")
    out.to_parquet(CACHE, index=False)
    print(f"weather: {len(out):,} outdoor games ({len(old)} archive fetched now, {len(new)} forecast refreshed)")
    return out


if __name__ == "__main__":
    fetch_weather()
