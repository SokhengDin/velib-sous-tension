"""python -m velib.run : audit, descriptive figures, experiments at 30 and 60 minutes."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from velib.data import TZ, audit, grid, load
from velib.experiment import run
from velib.features import blocked, build

OUT = Path("results")


def describe(g, out: Path):
    g        = g.assign(y=blocked(g), local=g.slot.dt.tz_convert(TZ))
    g["h"]   = g.local.dt.hour
    g["we"]  = g.local.dt.dayofweek >= 5
    g["zone"] = g.commune.eq("Paris").map({True: "Paris", False: "banlieue"})

    fig, ax = plt.subplots(figsize=(5, 3))
    for (zone, we), s in g.groupby(["zone", "we"]):
        s.groupby("h").y.mean().plot(ax=ax, label=f"{zone}, {'week-end' if we else 'semaine'}")
    ax.set(xlabel="heure locale", ylabel="part de stations bloquées", title="Cible par heure")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "target_by_hour.png", dpi=150); plt.close(fig)

    cov     = g.assign(day=g.local.dt.date).pivot_table(index="station_code", columns="day",
                                                         values="observed", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.imshow(cov, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set(xlabel="jour (25 août → 8 oct.)", ylabel="station", title="Couverture de la collecte")
    fig.tight_layout(); fig.savefig(out / "coverage.png", dpi=150); plt.close(fig)

    per_station = g.groupby(["station_code", "zone"]).y.mean().rename("blocked_rate").reset_index()
    per_station.to_csv(out / "station_rates.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    raw  = load()
    (OUT / "audit.json").write_text(json.dumps(audit(raw), indent=2))
    g    = grid(raw)
    describe(g, OUT)

    horizons = [int(a) for a in sys.argv[1:]] or [30, 60]
    for h in horizons:
        run(build(g, h), h, OUT / f"h{h}")


if __name__ == "__main__":
    main()
