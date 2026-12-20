"""Time-ordered cross-validation for tuning, refit on train + validation, a single final test."""

import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from velib.data import TZ
from velib.features import FEATURES

SEED   = 2026
C      = 3                                   # cost ratio c_FN / c_FP: a missed empty station
                                             # strands a user, a false alert costs a check

# rolling origin: each validation week is predicted by a model fitted on everything before it
FOLDS  = [("2026-09-08", "2026-09-15"),
          ("2026-09-15", "2026-09-23"),
          ("2026-09-24", "2026-10-01")]      # 23-24 Sept.: 28 h collection gap
TEST   = ("2026-10-01", "2026-10-09")

KNN    = ["fill", "bikes_available", "bikes_lag1", "bikes_lag4", "delta4", "hour_sin", "hour_cos",
          "weekend", "nb_fill", "te_station_hour"]

ALPHAS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]

STATE  = ["y_now", "bikes_available", "mechanical_bikes", "electric_bikes", "docks_available",
          "fill", "elec_share", "bikes_lag1", "bikes_lag2", "bikes_lag4", "bikes_lag8",
          "delta1", "delta4", "roll4", "min4"]


# splits

def ts(s):
    return pd.Timestamp(s, tz=TZ)


def before(df, h, start):
    """Rows whose target is known before `start` (embargo at the boundary)."""
    local = df.slot.dt.tz_convert(TZ)
    return df[local + pd.Timedelta(minutes=h) < ts(start)].reset_index(drop=True)


def window(df, h, start, end):
    local = df.slot.dt.tz_convert(TZ)
    keep  = (local >= ts(start)) & (local + pd.Timedelta(minutes=h) < ts(end))
    return df[keep].reset_index(drop=True)


# target encoding, always fitted on the training part only

def te_fit(tr, m=10):
    station = tr.groupby("station_code").y_now.mean()
    cell    = tr.groupby(["station_code", tr.hour.astype(int), "weekend"]).y_now.agg(["sum", "count"])
    prior   = station.reindex(cell.index.get_level_values(0)).to_numpy()
    return station, (cell["sum"] + m * prior) / (cell["count"] + m)


def te_add(d, fit):
    station, te = fit
    key         = pd.MultiIndex.from_arrays([d.station_code, d.hour.astype(int), d.weekend])
    v           = te.reindex(key).to_numpy()
    fallback    = station.reindex(d.station_code).to_numpy()
    return d.assign(te_station_hour=np.where(np.isnan(v), fallback, v))


# models

def candidates() -> dict:
    imp  = lambda: SimpleImputer(strategy="median")
    sc   = lambda: StandardScaler()
    rf   = lambda **k: make_pipeline(imp(), RandomForestClassifier(200, n_jobs=-1, random_state=SEED, **k))

    return {
        "naive_bayes"  : [({}, lambda: make_pipeline(imp(), sc(), GaussianNB()))],
        "lda"          : [({}, lambda: make_pipeline(imp(), sc(), LinearDiscriminantAnalysis()))],
        "knn"          : [({"k": k}, lambda k=k: make_pipeline(imp(), sc(),
                              KNeighborsClassifier(k, weights="distance", n_jobs=-1)))
                          for k in (25, 51, 101)],
        "tree"         : [({"ccp_alpha": a}, lambda a=a: make_pipeline(imp(),
                              DecisionTreeClassifier(ccp_alpha=a, min_samples_leaf=5, random_state=SEED)))
                          for a in ALPHAS],
        "bagging"      : [({"min_leaf": 5}, lambda: rf(max_features=None, min_samples_leaf=5))],
        "random_forest": [({"max_features": f, "min_leaf": l}, lambda f=f, l=l: rf(max_features=f, min_samples_leaf=l))
                          for f in ("sqrt", 0.5) for l in (20, 50)],
        "extra_trees"  : [({"max_features": f}, lambda f=f: make_pipeline(imp(), ExtraTreesClassifier(
                              200, max_features=f, min_samples_leaf=20, n_jobs=-1, random_state=SEED)))
                          for f in ("sqrt", 1.0)],
        "adaboost"     : [({"depth": d}, lambda d=d: make_pipeline(imp(), AdaBoostClassifier(
                              DecisionTreeClassifier(max_depth=d), n_estimators=100, learning_rate=0.5,
                              random_state=SEED)))
                          for d in (1, 2)],
        "boosting"     : [({"lr": lr, "leaves": n}, lambda lr=lr, n=n: HistGradientBoostingClassifier(
                              learning_rate=lr, max_leaf_nodes=n, max_iter=300, early_stopping=False,
                              random_state=SEED))
                          for lr in (0.03, 0.1) for n in (15, 63)],
    }


def columns(name):
    return KNN if name == "knn" else FEATURES


# measures

def best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1             = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def mean_cost(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float((C * ((yhat == 0) & (y == 1)) + ((yhat == 1) & (y == 0))).mean())


def cost_threshold(y, p) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    return float(min(grid, key=lambda t: mean_cost(y, (p >= t).astype(int))))


def scores(y, p, thr) -> dict:
    y              = np.asarray(y)
    yhat           = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    tpr            = tp / max(tp + fn, 1)
    return {
        "n"         : len(y),
        "pr_auc"    : average_precision_score(y, p),
        "f1"        : f1_score(y, yhat, zero_division=0),
        "precision" : precision_score(y, yhat, zero_division=0),
        "recall"    : recall_score(y, yhat, zero_division=0),
        "tpr"       : tpr,
        "tpr_se"    : float(np.sqrt(tpr * (1 - tpr) / max(tp + fn, 1))),
        "fpr"       : fp / max(fp + tn, 1),
        "mean_cost" : mean_cost(y, yhat),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# experiment

def run(df: pd.DataFrame, h: int, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)

    folds = []
    for s, e in FOLDS:
        tr, va = before(df, h, s), window(df, h, s, e)
        fit    = te_fit(tr)
        folds.append((te_add(tr, fit), te_add(va, fit)))

    full  = before(df, h, TEST[0])
    fit   = te_fit(full)
    full  = te_add(full, fit)
    te    = te_add(window(df, h, *TEST), fit)
    y_oof = np.concatenate([va.y for _, va in folds])

    # 1. tuning by time-ordered cross-validation
    tuning, chosen = [], {}
    for name, grid in candidates().items():
        cols, runs = columns(name), []
        for params, make in grid:
            aps, oof = [], []
            for tr, va in folds:
                p = make().fit(tr[cols], tr.y).predict_proba(va[cols])[:, 1]
                aps.append(average_precision_score(va.y, p))
                oof.append(p)
            mean, se = float(np.mean(aps)), float(np.std(aps, ddof=1) / np.sqrt(len(aps)))
            runs.append((params, make, mean, se, np.concatenate(oof)))
            tuning.append({"model": name, **params, "cv_pr_auc": round(mean, 4), "cv_se": round(se, 4),
                           **{f"fold{i + 1}": round(a, 4) for i, a in enumerate(aps)}})

        best = max(runs, key=lambda r: r[2])
        if name == "tree":                   # one-standard-error rule: simplest tree within 1 SE
            best = max((r for r in runs if r[2] >= best[2] - best[3]), key=lambda r: r[0]["ccp_alpha"])
        params, make, mean, se, oof = best
        chosen[name] = {"params": params, "make": make, "cv": mean, "se": se,
                        "thr_f1": best_threshold(y_oof, oof), "thr_cost": cost_threshold(y_oof, oof)}
        print(f"[{h}] {name}: {params} CV PR-AUC {mean:.4f} ± {se:.4f}", flush=True)

    # 2. refit on train + validation, predict the test once
    preds = {"majority": (np.zeros(len(te)), 0.5, 0.5), "persistence": (te.y_now.to_numpy(), 0.5, 0.5)}
    for name, c in chosen.items():
        cols        = columns(name)
        model       = c["make"]().fit(full[cols], full.y)
        preds[name] = (model.predict_proba(te[cols])[:, 1], c["thr_f1"], c["thr_cost"])
        del model                            # forests are large: keep only the predictions
        gc.collect()

    results = {}
    for n, (p, t, tc) in preds.items():
        results[n] = scores(te.y, p, t) | {"threshold": t, "cost_threshold": tc,
                                           "mean_cost_at_cost_threshold": mean_cost(te.y, (p >= tc).astype(int))}

    best_name = max(chosen, key=lambda n: chosen[n]["cv"])

    # 3. per zone, per day, dispersion
    groups = ("persistence", "tree", "random_forest", "boosting")
    by_group = [{"model": n, "group": g, "prevalence": te.y[m].mean(), **scores(te.y[m], preds[n][0][m.to_numpy()], preds[n][1])}
                for n in groups for g, m in (("Paris", te.paris == 1), ("banlieue", te.paris == 0)) if m.any()]

    day    = te.slot.dt.tz_convert(TZ).dt.date
    by_day = [{"model": n, "day": str(d), **scores(te.y[(day == d)], preds[n][0][(day == d).to_numpy()], preds[n][1])}
              for n in ("persistence", best_name) for d in sorted(day.unique())]

    rng   = np.random.default_rng(SEED)
    days  = np.array(sorted(day.unique()))
    idx   = {d: np.flatnonzero((day == d).to_numpy()) for d in days}
    yt    = te.y.to_numpy()
    boot  = {n: {"pr_auc": [], "f1": []} for n in ("persistence", "tree", "random_forest", "boosting")}
    for _ in range(500):
        rows = np.concatenate([idx[d] for d in rng.choice(days, len(days))])
        for n in boot:
            p, t, _ = preds[n]
            s       = scores(yt[rows], p[rows], t)
            boot[n]["pr_auc"].append(s["pr_auc"])
            boot[n]["f1"].append(s["f1"])
    dispersion = {}
    for n, b in boot.items():
        dispersion[n] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in b.items()}
        if n != "persistence":
            gain = np.array(b["f1"]) - np.array(boot["persistence"]["f1"])
            dispersion[n]["f1_gain_vs_persistence"] = [float(np.percentile(gain, 2.5)), float(np.percentile(gain, 97.5))]
            dispersion[n]["share_gain_positive"]    = float((gain > 0).mean())

    # 4. state changes: where persistence is wrong by construction
    p, t, _ = preds[best_name]
    yhat    = p >= t
    changed = (te.y != te.y_now).to_numpy()
    changes = {"share_changing_state": float(changed.mean()),
               "best_f1_on_changes"  : f1_score(yt[changed], yhat[changed], zero_division=0),
               "best_recall_new_blocks": float(yhat[(yt == 1) & (te.y_now.to_numpy() == 0)].mean())}

    # 5. out-of-bag error on time-ordered data: tuning m without a validation set (TP 4)
    oob = []
    for f in ("sqrt", 0.33, 0.5, 1.0):
        m = RandomForestClassifier(200, max_features=f, min_samples_leaf=chosen["random_forest"]["params"]["min_leaf"],
                                   oob_score=True, n_jobs=-1, random_state=SEED)
        m.fit(SimpleImputer(strategy="median").fit_transform(full[FEATURES]), full.y)
        oob.append({"max_features": str(f), "oob_pr_auc": average_precision_score(full.y, m.oob_decision_function_[:, 1])})
        del m
        gc.collect()

    # 6. variable contribution on the last fold: impurity vs permutation, and ablation of current state
    tr3, va3 = folds[-1]
    rf3      = chosen["random_forest"]["make"]().fit(tr3[FEATURES], tr3.y)
    impurity = pd.Series(rf3[-1].feature_importances_, FEATURES)
    perm     = permutation_importance(rf3, va3[FEATURES], va3.y, scoring="average_precision",
                                      n_repeats=5, random_state=SEED, n_jobs=-1)
    importance = pd.DataFrame({"impurity": impurity, "permutation": perm.importances_mean})
    importance["rank_impurity"]    = importance.impurity.rank(ascending=False).astype(int)
    importance["rank_permutation"] = importance.permutation.rank(ascending=False).astype(int)
    importance = importance.sort_values("permutation", ascending=False)

    no_state = [c for c in FEATURES if c not in STATE]
    bp       = chosen["boosting"]["params"]
    abl      = HistGradientBoostingClassifier(learning_rate=bp["lr"], max_leaf_nodes=bp["leaves"], max_iter=300,
                                              early_stopping=False, random_state=SEED).fit(tr3[no_state], tr3.y)
    gb3      = chosen["boosting"]["make"]().fit(tr3[FEATURES], tr3.y)
    ablation = {"fold3_full_pr_auc"    : average_precision_score(va3.y, gb3.predict_proba(va3[FEATURES])[:, 1]),
                "fold3_no_state_pr_auc": average_precision_score(va3.y, abl.predict_proba(va3[no_state])[:, 1])}

    # 7. the same forest under a random row split: what the course warns against
    pool    = pd.concat([full, te], ignore_index=True)
    order   = np.random.default_rng(SEED).permutation(len(pool))
    a, b    = pool.iloc[order[:int(0.7 * len(pool))]], pool.iloc[order[int(0.7 * len(pool)):]]
    pr      = chosen["random_forest"]["make"]().fit(a[FEATURES], a.y).predict_proba(b[FEATURES])[:, 1]
    shuffled = {"random_split_pr_auc": average_precision_score(b.y, pr),
                "random_split_f1"    : f1_score(b.y, pr >= chosen["random_forest"]["thr_f1"]),
                "chrono_test_pr_auc" : results["random_forest"]["pr_auc"],
                "chrono_test_f1"     : results["random_forest"]["f1"]}

    summary = {
        "horizon_min" : h,
        "cost_ratio"  : C,
        "folds"       : FOLDS,
        "rows"        : {"refit": len(full), "test": len(te), **{f"fold{i + 1}_val": len(v) for i, (_, v) in enumerate(folds)}},
        "prevalence"  : {"refit": float(full.y.mean()), "test": float(te.y.mean())},
        "best_cv"     : best_name,
        "chosen"      : {n: {"params": c["params"], "cv_pr_auc": c["cv"], "cv_se": c["se"],
                             "thr_f1": c["thr_f1"], "thr_cost": c["thr_cost"]} for n, c in chosen.items()},
        "test"        : results,
        "dispersion"  : dispersion,
        "changes"     : changes,
        "oob"         : oob,
        "ablation"    : ablation,
        "random_split": shuffled,
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)
    pd.DataFrame(by_group).to_csv(out / "by_group.csv", index=False)
    pd.DataFrame(by_day).to_csv(out / "by_day.csv", index=False)
    importance.to_csv(out / "importance.csv")

    figures(te, preds, by_day, importance, pd.DataFrame(tuning), chosen, out, h, best_name)
    return summary


def figures(te, preds, by_day, importance, tuning, chosen, out, h, best_name):
    fig, ax = plt.subplots(figsize=(5, 4))
    for n in ("persistence", "naive_bayes", "lda", "knn", "tree", "bagging", "random_forest",
              "extra_trees", "adaboost", "boosting"):
        p            = preds[n][0]
        prec, rec, _ = precision_recall_curve(te.y, p)
        ax.plot(rec, prec, lw=1, label=f"{n} ({average_precision_score(te.y, p):.2f})")
    ax.axhline(te.y.mean(), ls=":", c="grey", label="majorité")
    ax.set(xlabel="rappel", ylabel="précision", title=f"Test, horizon {h} min")
    ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "pr_curves.png", dpi=150); plt.close(fig)

    bd      = pd.DataFrame(by_day).pivot(index="day", columns="model", values="f1")
    fig, ax = plt.subplots(figsize=(5, 3))
    bd.plot(ax=ax, marker="o")
    ax.set(ylabel="F1", xlabel="", title=f"F1 par jour de test, {h} min")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout(); fig.savefig(out / "f1_by_day.png", dpi=150); plt.close(fig)

    top     = importance.head(12)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharey=True)
    top.impurity.plot.barh(ax=axes[0], color="tab:grey")
    top.permutation.plot.barh(ax=axes[1])
    axes[0].set(title="impureté (apprentissage)")
    axes[1].set(title="permutation (validation)", xlabel="baisse de PR-AUC")
    fig.tight_layout(); fig.savefig(out / "importance.png", dpi=150); plt.close(fig)

    t       = tuning[tuning.model == "tree"]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.errorbar(t.ccp_alpha, t.cv_pr_auc, yerr=t.cv_se, marker="o", capsize=3)
    ax.axvline(chosen["tree"]["params"]["ccp_alpha"], ls="--", c="tab:red", label="règle 1 écart-type")
    ax.set(xscale="log", xlabel=r"$\alpha$", ylabel="PR-AUC (validation croisée)", title="Élagage CART")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "tree_path.png", dpi=150); plt.close(fig)
