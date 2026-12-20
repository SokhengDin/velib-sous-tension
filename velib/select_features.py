"""python -m velib.select_features : choose feature groups by time-ordered cross-validation (no test data).

Each candidate group is added to the base set alone; a group is kept when it raises the mean PR-AUC of
the three validation weeks. Gradient boosting is used because it is fast and handles missing values.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from velib.data import TZ, grid, load
from velib.experiment import FOLDS, SEED, before, te_add, te_fit, window
from velib.features import build

BASE   = [
    "y_now", "bikes_available", "mechanical_bikes", "electric_bikes", "docks_available",
    "capacity", "fill", "elec_share", "staleness", "src_unchanged",
    "bikes_lag1", "bikes_lag2", "bikes_lag4", "bikes_lag8", "delta1", "delta4", "roll4", "min4",
    "y_day_before", "hour_sin", "hour_cos", "dow", "weekend", "holiday", "summer",
    "paris", "latitude", "longitude", "nb_fill", "nb_blocked", "te_station_hour",
]
GROUPS = {
    "longer_memory" : ["bikes_lag16", "delta8", "max4", "blocked_share_4h"],
    "state_age"     : ["state_age"],
    "day_before"    : ["bikes_day_before"],
    "week_before"   : ["y_week_before", "bikes_week_before"],
    "neighbours"    : ["nb_delta4"],
    "weekday_hour"  : ["te_station_dow_hour"],
}


def cv(folds, cols):
    aps = []
    for tr, va in folds:
        m = HistGradientBoostingClassifier(learning_rate=0.06, max_leaf_nodes=31, max_iter=200,
                                           l2_regularization=1.0, early_stopping=False, random_state=SEED)
        aps.append(average_precision_score(va.y, m.fit(tr[cols], tr.y).predict_proba(va[cols])[:, 1]))
    return float(np.mean(aps)), aps


def te_out_of_fold(tr, va):
    """Training rows get the rate from the other weeks of the training part only."""
    wk  = tr.slot.dt.tz_convert(TZ).dt.isocalendar().week.to_numpy()
    out = np.empty(len(tr))
    for w in np.unique(wk):
        out[wk == w] = te_add(tr[wk == w], te_fit(tr[wk != w])).te_station_hour.to_numpy()
    return tr.assign(te_station_hour=out), te_add(va, te_fit(tr))


LABELS = {
    "longer_memory" : "mémoire de 4 h",
    "state_age"     : "âge de l'état courant",
    "day_before"    : "vélos la veille",
    "week_before"   : "état la semaine précédente",
    "neighbours"    : "tendance des voisines",
}

MIN_GAIN = 0.001          # below this a change is within the noise of three folds


def main(h=30, out=Path("results")):
    df              = build(grid(load()), h)
    folds, folds_oo = [], []
    for s, e in FOLDS:
        tr, va = before(df, h, s), window(df, h, s, e)
        fit    = te_fit(tr)
        folds.append((te_add(tr, fit), te_add(va, fit)))
        folds_oo.append(te_out_of_fold(tr, va))

    rows = []
    def record(name, folds_, cols, ref=None):
        m, f = cv(folds_, cols)
        rows.append({"step": name, "cv_pr_auc": m, "gain": None if ref is None else m - ref,
                     **{f"fold{i + 1}": a for i, a in enumerate(f)}})
        print(f"{name:45s} {m:.4f}", flush=True)
        return m

    base    = record("base (taux station x heure en échantillon)", folds, BASE)
    no_te   = [c for c in BASE if c != "te_station_hour"]
    m_no_te = record("base sans taux station x heure", folds, no_te, base)
    record("base, taux station x heure hors semaine", folds_oo, BASE, base)

    kept = []
    for g, cols in GROUPS.items():
        if g == "weekday_hour":
            record("+ taux station x jour x heure (en échantillon)", folds, BASE + cols, base)
            continue
        m = record(f"sans taux + {LABELS[g]}", folds, no_te + cols, m_no_te)
        if m - m_no_te > MIN_GAIN:
            kept.append(g)

    final = no_te + [c for g in kept for c in GROUPS[g]]
    record("retenu : sans taux" + "".join(f" + {LABELS[g]}" for g in kept), folds, final, base)

    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "feature_selection.csv", index=False)
    (out / "selected_features.json").write_text(json.dumps({"kept_groups": kept, "features": final}, indent=2))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:2]))
