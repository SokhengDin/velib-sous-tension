"""Target and features. Every feature at slot t uses data from slots <= t only."""

import holidays
import numpy as np
import pandas as pd

from velib.data import TZ, neighbours

SUMMER_END = pd.Timestamp("2026-09-01", tz=TZ)   # rentrée scolaire, zone C


def blocked(g: pd.DataFrame) -> pd.Series:
    """Departure impossible: fewer than two bikes, or the station does not rent. NaN when unobserved."""
    y = ((g.bikes_available < 2) | (g.is_renting == 0)).astype(float)
    return y.where(g.observed)


def build(g: pd.DataFrame, horizon_min: int) -> pd.DataFrame:
    h        = horizon_min // 15
    g        = g.copy()
    by       = g.groupby("station_code", sort=False)

    g["y_now"]    = blocked(g)
    g["y"]        = by.y_now.shift(-h)

    # current state
    g["fill"]         = g.bikes_available / g.capacity
    g["elec_share"]   = g.electric_bikes / g.bikes_available.where(g.bikes_available > 0)
    g["staleness"]    = (g.collected_at_utc - g.source_updated_at).dt.total_seconds() / 60
    g["src_unchanged"] = (g.source_updated_at == by.source_updated_at.shift(1)).astype(float)

    # past of the same station (missing slots stay NaN)
    for k in (1, 2, 4, 8):
        g[f"bikes_lag{k}"] = by.bikes_available.shift(k)

    g["delta1"]   = g.bikes_available - g.bikes_lag1
    g["delta4"]   = g.bikes_available - g.bikes_lag4
    g["roll4"]    = by.bikes_available.transform(lambda s: s.rolling(4, min_periods=1).mean())
    g["min4"]     = by.bikes_available.transform(lambda s: s.rolling(4, min_periods=1).min())
    g["y_day_before"] = by.y_now.shift(96 - h)   # state one day before the target slot

    # calendar, local time
    local          = g.slot.dt.tz_convert(TZ)
    fr             = holidays.France(years=2026)
    g["hour"]      = local.dt.hour + local.dt.minute / 60
    g["hour_sin"]  = np.sin(2 * np.pi * g.hour / 24)
    g["hour_cos"]  = np.cos(2 * np.pi * g.hour / 24)
    g["dow"]       = local.dt.dayofweek
    g["weekend"]   = (g.dow >= 5).astype(int)
    g["holiday"]   = local.dt.date.map(lambda d: d in fr).astype(int)
    g["summer"]    = (local < SUMMER_END).astype(int)

    # station
    g["paris"]     = (g.commune == "Paris").astype(int)

    # neighbourhood at the same slot
    wide     = g.pivot(index="slot", columns="station_code", values="fill")
    wide_y   = g.pivot(index="slot", columns="station_code", values="y_now")
    nb       = neighbours(g)
    nb_fill  = pd.DataFrame({c: wide[n].mean(axis=1) for c, n in nb.items()})
    nb_y     = pd.DataFrame({c: wide_y[n].mean(axis=1) for c, n in nb.items()})
    g        = g.join(nb_fill.stack().rename("nb_fill"), on=["slot", "station_code"])
    g        = g.join(nb_y.stack().rename("nb_blocked"), on=["slot", "station_code"])

    return g[g.observed & g.y.notna()].reset_index(drop=True)


FEATURES = [
    "y_now", "bikes_available", "mechanical_bikes", "electric_bikes", "docks_available",
    "capacity", "fill", "elec_share", "staleness", "src_unchanged",
    "bikes_lag1", "bikes_lag2", "bikes_lag4", "bikes_lag8", "delta1", "delta4", "roll4", "min4",
    "y_day_before", "hour_sin", "hour_cos", "dow", "weekend", "holiday", "summer",
    "paris", "latitude", "longitude", "nb_fill", "nb_blocked", "te_station_hour",
]
