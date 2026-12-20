"""Chronological split, baselines, models, tuning on validation, single final test."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from velib.data import TZ
from velib.features import FEATURES

SEED   = 2026
VAL    = pd.Timestamp("2026-09-24", tz=TZ)   # after the 28 h collection gap
TEST   = pd.Timestamp("2026-10-01", tz=TZ)
KNN    = ["fill", "bikes_available", "bikes_lag1", "bikes_lag4", "delta4", "hour_sin", "hour_cos",
          "weekend", "nb_fill", "te_station_hour"]


def split(df: pd.DataFrame, horizon_min: int) -> dict:
    local   = df.slot.dt.tz_convert(TZ)
    target  = local + pd.Timedelta(minutes=horizon_min)
    part    = np.select([target < VAL, (local >= VAL) & (target < TEST), local >= TEST],
                        ["train", "val", "test"], "embargo")
    return {p: df[part == p].reset_index(drop=True) for p in ("train", "val", "test")}


def target_encode(sets: dict) -> None:
    """Rate of blocked state per station x hour x weekend, fitted on train only, shrunk to the station rate."""
    tr        = sets["train"].assign(h=lambda d: d.hour.astype(int))
    station   = tr.groupby("station_code").y_now.mean()
    cell      = tr.groupby(["station_code", "h", "weekend"]).y_now.agg(["sum", "count"])
    prior     = station.reindex(cell.index.get_level_values(0)).to_numpy()
    m         = 10
    te        = (cell["sum"] + m * prior) / (cell["count"] + m)

    for name, d in sets.items():
        key = pd.MultiIndex.from_arrays([d.station_code, d.hour.astype(int), d.weekend])
        v   = te.reindex(key).to_numpy()
        sets[name]["te_station_hour"] = np.where(np.isnan(v), station.reindex(d.station_code).to_numpy(), v)


def candidates() -> dict:
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "naive_bayes": [
            ({}, lambda: make_pipeline(imp(), StandardScaler(), GaussianNB())),
        ],
        "knn": [
            ({"k": k}, lambda k=k: make_pipeline(imp(), StandardScaler(),
                                                 KNeighborsClassifier(k, weights="distance", n_jobs=-1)))
            for k in (25, 100)
        ],
        "random_forest": [
            ({"min_leaf": l, "max_features": f},
             lambda l=l, f=f: make_pipeline(imp(), RandomForestClassifier(
                 300, min_samples_leaf=l, max_features=f, n_jobs=-1, random_state=SEED)))
            for l in (5, 50) for f in ("sqrt", 0.5)
        ],
        "boosting": [
            ({"lr": lr, "leaves": n},
             lambda lr=lr, n=n: HistGradientBoostingClassifier(
                 learning_rate=lr, max_leaf_nodes=n, max_iter=500, early_stopping=True,
                 validation_fraction=0.1, random_state=SEED))
            for lr in (0.03, 0.1) for n in (15, 63)
        ],
    }


def columns(name: str) -> list:
    return KNN if name == "knn" else FEATURES


def best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1             = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def scores(y, p, thr) -> dict:
    yhat           = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "pr_auc"    : average_precision_score(y, p),
        "f1"        : f1_score(y, yhat, zero_division=0),
        "precision" : precision_score(y, yhat, zero_division=0),
        "recall"    : recall_score(y, yhat, zero_division=0),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def run(df: pd.DataFrame, horizon_min: int, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sets           = split(df, horizon_min)
    target_encode(sets)
    tr, va, te     = sets["train"], sets["val"], sets["test"]

    # 1. tuning on validation only
    tuning, chosen = [], {}
    for name, grid in candidates().items():
        best = None
        for params, make in grid:
            cols  = columns(name)
            model = make().fit(tr[cols], tr.y)
            p     = model.predict_proba(va[cols])[:, 1]
            ap    = average_precision_score(va.y, p)
            tuning.append({"model": name, **params, "val_pr_auc": round(ap, 4)})
            if best is None or ap > best[0]:
                best = (ap, params, model, best_threshold(va.y, p))
        chosen[name] = best
        print(f"[{horizon_min}] {name}: {best[1]} val PR-AUC {best[0]:.4f}", flush=True)

    # 2. baselines need no fitting; persistence threshold is 0.5
    preds = {
        "majority"    : (np.zeros(len(te)), 0.5),
        "persistence" : (te.y_now.to_numpy(), 0.5),
    }
    for name, (_, _, model, thr) in chosen.items():
        preds[name] = (model.predict_proba(te[columns(name)])[:, 1], thr)

    # 3. single evaluation on test
    results = {n: scores(te.y, p, t) | {"threshold": t} for n, (p, t) in preds.items()}

    by_group = []
    for n in ("persistence", "random_forest", "boosting"):
        p, t = preds[n]
        for gname, mask in (("Paris", te.paris == 1), ("banlieue", te.paris == 0)):
            by_group.append({"model": n, "group": gname, "prevalence": te.y[mask].mean(),
                             **scores(te.y[mask], p[mask], t)})

    day      = te.slot.dt.tz_convert(TZ).dt.date
    by_day   = []
    for n in ("persistence", "boosting"):
        p, t = preds[n]
        for dd in sorted(day.unique()):
            m = (day == dd).to_numpy()
            by_day.append({"model": n, "day": str(dd), **scores(te.y[m], p[m], t)})

    # dispersion: bootstrap over test days (blocks)
    rng      = np.random.default_rng(SEED)
    days     = np.array(sorted(day.unique()))
    idx      = {dd: np.flatnonzero((day == dd).to_numpy()) for dd in days}
    boot     = {n: {"pr_auc": [], "f1": []} for n in ("persistence", "random_forest", "boosting")}
    for _ in range(500):
        rows = np.concatenate([idx[dd] for dd in rng.choice(days, len(days))])
        for n in boot:
            p, t = preds[n]
            s    = scores(te.y.to_numpy()[rows], p[rows], t)
            boot[n]["pr_auc"].append(s["pr_auc"])
            boot[n]["f1"].append(s["f1"])
    dispersion = {n: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                      for k, v in b.items()} for n, b in boot.items()}
    for n in ("random_forest", "boosting"):
        gain = np.array(boot[n]["f1"]) - np.array(boot["persistence"]["f1"])
        dispersion[n]["f1_gain_vs_persistence"] = [float(np.percentile(gain, 2.5)),
                                                   float(np.percentile(gain, 97.5))]
        dispersion[n]["share_gain_positive"]    = float((gain > 0).mean())

    # errors of the best model by local hour
    p, t     = preds["boosting"]
    yhat     = p >= t
    err      = pd.DataFrame({"hour": te.hour.astype(int), "fp": yhat & (te.y == 0),
                             "fn": ~yhat & (te.y == 1), "y": te.y, "changed": te.y != te.y_now})
    by_hour  = err.groupby("hour").mean()
    changed  = {
        "share_changing_state"     : float(err.changed.mean()),
        "boosting_f1_on_changes"   : f1_score(te.y[err.changed], yhat[err.changed], zero_division=0),
        "persistence_f1_on_changes": 0.0,
        "boosting_recall_new_blocks": float(yhat[(te.y == 1) & (te.y_now == 0)].mean()),
    }

    # variable contribution: permutation on validation (best boosting)
    _, _, gb, _ = chosen["boosting"]
    pi          = permutation_importance(gb, va[FEATURES], va.y, scoring="average_precision",
                                         n_repeats=5, random_state=SEED, n_jobs=-1)
    importance  = pd.Series(pi.importances_mean, FEATURES).sort_values(ascending=False)

    # ablation: boosting without the current-state and lag block
    state_cols  = ["y_now", "bikes_available", "mechanical_bikes", "electric_bikes", "docks_available",
                   "fill", "elec_share", "bikes_lag1", "bikes_lag2", "bikes_lag4", "bikes_lag8",
                   "delta1", "delta4", "roll4", "min4"]
    no_state    = [c for c in FEATURES if c not in state_cols]
    _, params, _, _ = chosen["boosting"]
    abl         = HistGradientBoostingClassifier(learning_rate=params["lr"], max_leaf_nodes=params["leaves"],
                                                 max_iter=500, early_stopping=True, validation_fraction=0.1,
                                                 random_state=SEED).fit(tr[no_state], tr.y)
    ablation    = {"boosting_without_current_state_pr_auc_val":
                   average_precision_score(va.y, abl.predict_proba(va[no_state])[:, 1])}

    summary = {
        "horizon_min" : horizon_min,
        "rows"        : {k: len(v) for k, v in sets.items()},
        "prevalence"  : {k: float(v.y.mean()) for k, v in sets.items()},
        "chosen"      : {n: c[1] for n, c in chosen.items()},
        "test"        : results,
        "dispersion"  : dispersion,
        "changes"     : changed,
        "ablation"    : ablation,
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)
    pd.DataFrame(by_group).to_csv(out / "by_group.csv", index=False)
    pd.DataFrame(by_day).to_csv(out / "by_day.csv", index=False)
    by_hour.to_csv(out / "errors_by_hour.csv")
    importance.to_csv(out / "importance.csv", header=["pr_auc_drop"])

    figures(te, preds, by_day, importance, out, horizon_min)
    return summary


def figures(te, preds, by_day, importance, out, h):
    fig, ax = plt.subplots(figsize=(5, 4))
    for n in ("persistence", "naive_bayes", "knn", "random_forest", "boosting"):
        p, _        = preds[n]
        prec, rec, _ = precision_recall_curve(te.y, p)
        ax.plot(rec, prec, label=f"{n} ({average_precision_score(te.y, p):.2f})")
    ax.axhline(te.y.mean(), ls=":", c="grey", label="majorité")
    ax.set(xlabel="rappel", ylabel="précision", title=f"Test, horizon {h} min")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "pr_curves.png", dpi=150); plt.close(fig)

    bd      = pd.DataFrame(by_day).pivot(index="day", columns="model", values="f1")
    fig, ax = plt.subplots(figsize=(5, 3))
    bd.plot(ax=ax, marker="o")
    ax.set(ylabel="F1", xlabel="", title=f"F1 par jour de test, {h} min")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout(); fig.savefig(out / "f1_by_day.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    importance.head(12)[::-1].plot.barh(ax=ax)
    ax.set(xlabel="baisse de PR-AUC (validation)", title="Importance par permutation")
    fig.tight_layout(); fig.savefig(out / "importance.png", dpi=150); plt.close(fig)
