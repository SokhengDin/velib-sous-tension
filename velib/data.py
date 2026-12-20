"""Load, check and audit the frozen Vélib' file; build the 15-minute station grid."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL      = "https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz"
MD5      = "02ab1e3fdac10579e4ce93d1540a5dc7"
RAW      = Path("data/velib-2026-10-08.csv.gz")
TZ       = "Europe/Paris"
STEP     = "15min"


def fetch(path: Path = RAW) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)

    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != MD5:
        raise ValueError(f"md5 mismatch: {digest} != {MD5}")

    return path


def load(path: Path = RAW) -> pd.DataFrame:
    return pd.read_csv(fetch(path), parse_dates=["collected_at_utc", "source_updated_at"])


def audit(d: pd.DataFrame) -> dict:
    """Counts of every data problem found; nothing is removed here."""
    snaps     = d.collected_at_utc.drop_duplicates().sort_values()
    gaps      = snaps.diff().dt.total_seconds() / 60
    per_snap  = d.groupby("collected_at_utc").size()
    total     = d.bikes_available + d.docks_available
    stale     = (d.collected_at_utc - d.source_updated_at).dt.total_seconds() / 60

    return {
        "rows"                    : len(d),
        "stations"                : d.station_code.nunique(),
        "paris_stations"          : d.loc[d.commune == "Paris", "station_code"].nunique(),
        "communes_banlieue"       : d.loc[d.commune != "Paris", "commune"].nunique(),
        "snapshots"               : len(snaps),
        "start_utc"               : str(snaps.min()),
        "end_utc"                 : str(snaps.max()),
        "gaps_over_20min"         : int((gaps > 20).sum()),
        "longest_gap_hours"       : round(gaps.max() / 60, 1),
        "incomplete_snapshots"    : int((per_snap < d.station_code.nunique()).sum()),
        "duplicate_rows"          : int(d.duplicated(["station_code", "collected_at_utc"]).sum()),
        "capacity_missing_rows"   : int(d.capacity.isna().sum()),
        "bikes_plus_docks_gt_cap" : int((total > d.capacity).sum()),
        "bikes_plus_docks_lt_cap" : int((total < d.capacity).sum()),
        "not_renting_rows"        : int((d.is_renting == 0).sum()),
        "not_renting_stations"    : int(d.loc[d.is_renting == 0, "station_code"].nunique()),
        "source_lag_median_min"   : round(stale.median(), 1),
        "source_lag_p99_min"      : round(stale.quantile(0.99), 1),
    }


def grid(d: pd.DataFrame) -> pd.DataFrame:
    """One row per station and 15-minute slot. Missing slots stay missing (no interpolation)."""
    d          = d.copy()
    d["slot"]  = d.collected_at_utc.dt.round(STEP)
    d          = d.sort_values("collected_at_utc").drop_duplicates(["station_code", "slot"], keep="last")

    # capacity is constant per station; the few missing values are restored from the station itself
    d["capacity"] = d.groupby("station_code").capacity.transform(lambda c: c.fillna(c.median()))

    slots    = pd.date_range(d.slot.min(), d.slot.max(), freq=STEP)
    full     = pd.MultiIndex.from_product([d.station_code.unique(), slots], names=["station_code", "slot"])
    g        = d.set_index(["station_code", "slot"]).reindex(full).reset_index()

    static   = d.groupby("station_code")[["name", "commune", "latitude", "longitude", "capacity"]].first()
    g        = g.drop(columns=static.columns).join(static, on="station_code")
    g["observed"] = g.collected_at_utc.notna()

    return g.sort_values(["station_code", "slot"]).reset_index(drop=True)


def neighbours(g: pd.DataFrame, k: int = 5) -> dict:
    """k nearest other stations, by great-circle distance."""
    s     = g.groupby("station_code")[["latitude", "longitude"]].first()
    lat   = np.radians(s.latitude.to_numpy())
    lon   = np.radians(s.longitude.to_numpy())

    dlat  = lat[:, None] - lat[None, :]
    dlon  = lon[:, None] - lon[None, :]
    a     = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist  = 2 * 6371 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(dist, np.inf)

    codes = s.index.to_numpy()
    return {c: codes[np.argsort(dist[i])[:k]] for i, c in enumerate(codes)}
