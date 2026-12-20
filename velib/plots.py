"""python -m velib.plots : every figure, from the data and results/ (no model is refitted)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from velib.data import TZ, grid, load
from velib.experiment import C
from velib.features import blocked

RES     = Path("results")
DPI     = 300
DAYS    = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]

NAMES   = {
    "majority"      : "classe majoritaire",
    "persistence"   : "persistance",
    "naive_bayes"   : "Bayes naïf",
    "lda"           : "LDA",
    "knn"           : "k-PPV",
    "tree"          : "arbre élagué",
    "bagging"       : "bagging",
    "random_forest" : "forêt aléatoire",
    "extra_trees"   : "Extra-Trees",
    "adaboost"      : "AdaBoost",
    "boosting"      : "gradient boosting",
}
COLORS  = {                                   # one colour per model, the same in every figure
    "persistence"   : "#4d4d4d",
    "naive_bayes"   : "#9467bd",
    "lda"           : "#17becf",
    "knn"           : "#bcbd22",
    "tree"          : "#2ca02c",
    "bagging"       : "#8c564b",
    "random_forest" : "#d62728",
    "extra_trees"   : "#ff7f0e",
    "adaboost"      : "#e377c2",
    "boosting"      : "#1f77b4",
}
MODELS  = list(COLORS)
H_C     = {30: "#d62728", 60: "#1f77b4"}
ZONE_C  = {"Paris": "#1f77b4", "banlieue": "#ff7f0e"}
FOLD_C  = ["#2ca02c", "#9467bd", "#ff7f0e"]

FAMILY  = {                                   # feature families, for the importance chart
    "état courant"   : ["y_now", "bikes_available", "mechanical_bikes", "electric_bikes", "docks_available",
                        "fill", "elec_share"],
    "passé récent"   : ["bikes_lag1", "bikes_lag2", "bikes_lag4", "bikes_lag8", "delta1", "delta4", "roll4",
                        "min4", "y_day_before"],
    "calendrier"     : ["hour_sin", "hour_cos", "dow", "weekend", "holiday", "summer"],
    "voisinage"      : ["nb_fill", "nb_blocked"],
    "station, source": ["capacity", "paris", "latitude", "longitude", "staleness", "src_unchanged"],
}
FAM_C   = dict(zip(FAMILY, ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd"]))
FAM_OF  = {v: k for k, vs in FAMILY.items() for v in vs}


def style():
    for f in Path("slides/fonts").glob("*.otf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family"       : "Latin Modern Sans",
        "font.size"         : 9,
        "axes.titlesize"    : 10,
        "axes.titleweight"  : "bold",
        "axes.labelsize"    : 9,
        "axes.spines.top"   : False,
        "axes.spines.right" : False,
        "axes.grid"         : True,
        "grid.alpha"        : 0.25,
        "grid.linewidth"    : 0.6,
        "legend.fontsize"   : 7.5,
        "legend.frameon"    : True,
        "legend.framealpha" : 0.9,
        "legend.edgecolor"  : "#cccccc",
        "figure.dpi"        : DPI,
    })


def save(fig, path, tight=False):
    if not tight:
        fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight" if tight else None)
    plt.close(fig)


def summaries():
    return {h: json.loads((RES / f"h{h}/summary.json").read_text()) for h in (30, 60)}


def fold_label(i):
    return ["semaine 1 (8–14 sept.)", "semaine 2 (15–22 sept.)", "semaine 3 (24–30 sept.)"][i]


# data

def descriptive(g):
    g          = g.assign(y=blocked(g), local=g.slot.dt.tz_convert(TZ))
    g["zone"]  = np.where(g.commune == "Paris", "Paris", "banlieue")
    g["hour"]  = g.local.dt.hour
    g["dow"]   = g.local.dt.dayofweek
    g["we"]    = g.dow >= 5

    fig, ax = plt.subplots(figsize=(5.2, 3))
    for (zone, we), s in g.groupby(["zone", "we"]):
        r = s.groupby("hour").y.mean()
        ax.plot(r.index, r.values, color=ZONE_C[zone], ls="--" if we else "-", lw=2,
                label=f"{zone}, {'week-end' if we else 'semaine'}")
    ax.set(xlabel="heure locale", ylabel="part des stations bloquées", title="Cible selon l'heure et la zone",
           xticks=range(0, 24, 3))
    ax.legend()
    save(fig, RES / "target_by_hour.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=True)
    for ax, zone in zip(axes, ("Paris", "banlieue")):
        m  = g[g.zone == zone].pivot_table(index="dow", columns="hour", values="y", aggfunc="mean")
        im = ax.imshow(m, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.25)
        ax.set(title=f"{zone}", xlabel="heure locale", yticks=range(7), yticklabels=DAYS, xticks=range(0, 24, 3))
        ax.grid(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.92, pad=0.02)
    cb.set_label("part des stations bloquées")
    fig.suptitle("Départ impossible selon le jour et l'heure", fontweight="bold", fontsize=10, y=1.02)
    save(fig, RES / "weekly_heatmap.png", tight=True)

    st      = g.groupby("station_code").agg(lat=("latitude", "first"), lon=("longitude", "first"),
                                            cap=("capacity", "first"), rate=("y", "mean"), zone=("zone", "first"),
                                            name=("name", "first"))
    st.to_csv(RES / "station_rates.csv")
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for zone, mk in (("Paris", "o"), ("banlieue", "^")):
        s  = st[st.zone == zone]
        sc = ax.scatter(s.lon, s.lat, c=s.rate, s=s.cap * 2.5, marker=mk, cmap="plasma", vmin=0, vmax=0.4,
                        edgecolor="k", linewidth=0.5)
    for (_, r), off in zip(st.nlargest(3, "rate").iterrows(), ((-40, 38), (25, 30), (30, -30))):
        ax.annotate(f"{r['name'][:24]} ({100 * r.rate:.0f} %)", (r.lon, r.lat), xytext=off,
                    textcoords="offset points", fontsize=6.5,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#999", "lw": 0.5},
                    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "k"})
    cb = fig.colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label("part du temps bloquée")
    handles = [Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=7, label="Paris (50)"),
               Line2D([], [], marker="^", ls="", mfc="w", mec="k", ms=7, label="banlieue (30)"),
               Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=4, label="taille : capacité")]
    ax.legend(handles=handles, loc="lower left")
    ax.set(xlabel="longitude", ylabel="latitude", title="Les 80 stations et leur taux de blocage")
    ax.set_aspect(1 / np.cos(np.radians(48.86)))
    save(fig, RES / "station_map.png")

    lengths = []
    for (_, zone), s in g.sort_values("slot").groupby(["station_code", "zone"]):
        run = 0
        for v in s.y.to_numpy():
            if v == 1:
                run += 1
                continue
            if run:
                lengths.append((zone, run))
            run = 0                                   # an unobserved slot also ends the episode
        if run:
            lengths.append((zone, run))
    ep      = pd.DataFrame(lengths, columns=["zone", "slots"]).assign(hours=lambda d: d.slots / 4)
    edges   = [0.25, 0.5, 1, 2, 4, 8, 16, 1000]
    labels  = ["15 min", "30 min", "1 h", "2–4 h", "4–8 h", "8–16 h", "> 16 h"]
    labels  = ["15 min", "30–45 min", "1–2 h", "2–4 h", "4–8 h", "8–16 h", "> 16 h"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8))
    x       = np.arange(len(labels))
    for j, zone in enumerate(("Paris", "banlieue")):
        e   = ep[ep.zone == zone]
        cnt = pd.cut(e.hours, edges, right=False).value_counts(sort=False).to_numpy()
        tim = e.groupby(pd.cut(e.hours, edges, right=False), observed=False).slots.sum().to_numpy()
        axes[0].bar(x + (j - 0.5) * 0.4, cnt / cnt.sum(), width=0.4, color=ZONE_C[zone], label=zone)
        axes[1].bar(x + (j - 0.5) * 0.4, tim / tim.sum(), width=0.4, color=ZONE_C[zone], label=zone)
    for ax, t in zip(axes, ("Part des épisodes", "Part du temps bloqué")):
        ax.set(xticks=x, title=t, xlabel="durée de l'épisode")
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.legend()
    fig.suptitle("Beaucoup de blocages courts, mais l'essentiel du temps bloqué dans des épisodes longs",
                 fontweight="bold", fontsize=10)
    save(fig, RES / "episode_length.png")

    (RES / "descriptive.json").write_text(json.dumps({
        "episodes"                 : len(ep),
        "median_hours"             : float(ep.hours.median()),
        "share_one_slot"           : float((ep.slots == 1).mean()),
        "time_in_episodes_over_2h" : float(ep.slots[ep.hours > 2].sum() / ep.slots.sum()),
        "rate_max_station"         : float(st.rate.max()),
        "rate_median_station"      : float(st.rate.median()),
        "stations_over_25pct"      : int((st.rate > 0.25).sum()),
    }, indent=2))
    return st


# results, both horizons

def compare(s):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
    y         = np.arange(len(MODELS))
    for ax, key, title, lim in ((axes[0], "f1", "F1 au seuil F1 (plus haut = mieux)", (0.6, 0.8)),
                                (axes[1], "mean_cost_at_cost_threshold",
                                 f"Coût moyen au seuil de coût, c = {C} (plus bas = mieux)", (0.09, 0.18))):
        for dy, h in ((-0.2, 30), (0.2, 60)):
            v = [s[h]["test"][n][key] for n in MODELS]
            ax.barh(y + dy, v, height=0.38, color=[COLORS[n] for n in MODELS], alpha=1 if h == 30 else 0.45,
                    edgecolor="k", linewidth=0.3)
            for yi, vi in zip(y + dy, v):
                ax.text(vi + (lim[1] - lim[0]) * 0.01, yi, f"{vi:.3f}", va="center", fontsize=6)
            ax.axvline(s[h]["test"]["persistence"][key], color="k", ls=":" if h == 30 else "--", lw=1)
        ax.set(title=title, xlim=lim)
        ax.grid(axis="y", visible=False)
    axes[0].set(yticks=y, yticklabels=[NAMES[n] for n in MODELS])
    axes[0].invert_yaxis()
    legend = [Patch(fc="#777", label="30 min (couleur pleine)"), Patch(fc="#777", alpha=0.45, label="60 min (couleur claire)"),
              Line2D([], [], color="k", ls=":", label="persistance, 30 min"),
              Line2D([], [], color="k", ls="--", label="persistance, 60 min")]
    fig.legend(handles=legend, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(RES / "model_compare.png", dpi=DPI)
    plt.close(fig)


def cv_folds(s):
    tun     = pd.read_csv(RES / "h30/tuning.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for i, n in enumerate(MODELS[1:]):
        rows = tun[tun.model == n]
        for k, v in s[30]["chosen"][n]["params"].items():
            col  = rows[k]
            keep = col.astype(str) == v if isinstance(v, str) else (pd.to_numeric(col, errors="coerce") - v).abs() < 1e-12
            rows = rows[keep]
        r = rows.iloc[0]
        for j in range(3):
            ax.plot(r[f"fold{j + 1}"], i, "o", color=FOLD_C[j], ms=6, mec="k", mew=0.3,
                    label=fold_label(j) if i == 0 else None)
        ax.plot(r.cv_pr_auc, i, "D", color=COLORS[n], ms=7, mec="k", mew=0.6, label="moyenne (couleur du modèle)" if i == 0 else None)
    ax.set(yticks=range(len(MODELS) - 1), yticklabels=[NAMES[n] for n in MODELS[1:]],
           xlabel="PR-AUC sur la semaine de validation", title="Validation croisée temporelle, 30 min")
    ax.invert_yaxis()
    ax.legend(loc="lower left")
    save(fig, RES / "cv_folds.png")


def gains(s):
    fig, ax = plt.subplots(figsize=(5.4, 3))
    models  = ("tree", "bagging", "boosting", "extra_trees", "random_forest")
    ticks   = []
    for i, h in enumerate((30, 60)):
        for j, n in enumerate(models):
            lo, hi = s[h]["dispersion"].get(n, {}).get("f1_gain_vs_persistence", [np.nan, np.nan])
            if np.isnan(lo):
                continue
            yy = i * (len(models) + 1) + j
            ax.plot([lo, hi], [yy, yy], lw=7, color=COLORS[n], solid_capstyle="butt", alpha=1 if h == 30 else 0.55)
            ax.plot((lo + hi) / 2, yy, "|", color="k", ms=10)
            ticks.append((yy, f"{NAMES[n]}, {h} min"))
    ax.axvline(0, color="k", lw=1)
    ax.set(yticks=[t[0] for t in ticks], yticklabels=[t[1] for t in ticks],
           xlabel="gain de F1 sur la persistance (0 = persistance ; IC 95 %, bootstrap des jours)",
           title="Le gain est positif dans tous les tirages")
    ax.invert_yaxis()
    save(fig, RES / "gain_ci.png")


def protocol(s):
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    kinds   = ["hors-sac (OOB)", "lignes tirées\nau hasard", "validation croisée\ntemporelle", "test\nchronologique"]
    kc      = ["#ff7f0e", "#e377c2", "#2ca02c", "#1f77b4"]
    x       = np.arange(len(kinds))
    allv    = []
    for dx, h in ((-0.2, 30), (0.2, 60)):
        m   = str(s[h]["chosen"]["random_forest"]["params"]["max_features"])
        oob = next(o["oob_pr_auc"] for o in s[h]["oob"] if o["max_features"] == m)
        v   = [oob, s[h]["random_split"]["random_split_pr_auc"], s[h]["chosen"]["random_forest"]["cv_pr_auc"],
               s[h]["random_split"]["chrono_test_pr_auc"]]
        allv += v
        ax.bar(x + dx, v, width=0.38, color=kc, alpha=1 if h == 30 else 0.5, edgecolor="k", linewidth=0.4,
               hatch=None if h == 30 else "//")
        for xi, vi in zip(x + dx, v):
            ax.text(xi, vi + 0.002, f"{vi:.3f}", ha="center", fontsize=6.5)
    ax.set(xticks=x, xticklabels=kinds, ylim=(min(allv) - 0.04, max(allv) + 0.02), ylabel="PR-AUC annoncée",
           title="Même forêt aléatoire, quatre façons de l'évaluer")
    ax.legend(handles=[Patch(fc="#999", ec="k", label="30 min"), Patch(fc="#999", ec="k", alpha=0.5, hatch="//", label="60 min")],
              loc="upper right")
    save(fig, RES / "protocol_bars.png")


def group_audit(s):
    best      = s[30]["best_cv"]
    grp       = pd.read_csv(RES / "h30/by_group.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7))
    for ax, key, title in zip(axes, ("tpr", "fpr", "precision"),
                              ("TPR (rappel) : blocages annoncés", "FPR : fausses alertes", "VPP : alertes fondées")):
        for j, m in enumerate(("persistence", best)):
            r = grp[grp.model == m].set_index("group").loc[["Paris", "banlieue"]]
            b = ax.bar(np.arange(2) + (j - 0.5) * 0.38, r[key], width=0.38, color=COLORS[m], label=NAMES[m],
                       yerr=1.96 * r.tpr_se if key == "tpr" else None, capsize=3, edgecolor="k", linewidth=0.3)
            ax.bar_label(b, fmt="%.3f", fontsize=6, padding=2)
        ax.set(xticks=[0, 1], xticklabels=["Paris", "banlieue"], title=title)
        ax.margins(y=0.15)
    axes[0].legend(loc="lower left")
    save(fig, RES / "group_audit.png")


# results, per horizon

def per_horizon(h, s, st):
    out  = RES / f"h{h}"
    te   = pd.read_parquet(out / "test_predictions.parquet")
    cv   = pd.read_parquet(out / "cv_predictions.parquet")
    best = s["best_cv"]
    thr  = s["chosen"][best]["thr_f1"]
    tc   = s["chosen"][best]["thr_cost"]

    # precision-recall
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for n in MODELS:
        prec, rec, _ = precision_recall_curve(te.y, te[n])
        ax.plot(rec, prec, color=COLORS[n], lw=2.2 if n in (best, "persistence") else 1.1,
                label=f"{NAMES[n]} ({average_precision_score(te.y, te[n]):.3f})")
    ax.axhline(te.y.mean(), ls=":", c="grey", label=f"classe majoritaire ({te.y.mean():.3f})")
    ax.set(xlabel="rappel", ylabel="précision", title=f"Précision-rappel sur le test, {h} min", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(title="modèle (PR-AUC)", fontsize=6.5, title_fontsize=7, loc="lower left")
    save(fig, out / "pr_curves.png")

    # calibration
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for n in dict.fromkeys(("naive_bayes", "lda", "tree", "random_forest", "boosting", best)):
        pt, pp = calibration_curve(te.y, te[n], n_bins=12, strategy="quantile")
        axes[0].plot(pp, pt, "o-", ms=3.5, lw=1.5, color=COLORS[n], label=NAMES[n])
    axes[0].plot([0, 1], [0, 1], "k:", lw=1, label="calibration parfaite")
    axes[0].set(ylabel="fréquence observée de blocage", title=f"Calibration sur le test, {h} min")
    axes[0].legend(loc="upper left")
    axes[1].hist(te[best], bins=40, color=COLORS[best], edgecolor="k", linewidth=0.2)
    axes[1].set(xlabel="probabilité prédite", ylabel="effectif", yscale="log", title=f"probabilités prédites, {NAMES[best]}")
    save(fig, out / "calibration.png")

    # cost against the threshold
    grid_t  = np.linspace(0.02, 0.9, 150)
    cost    = lambda y, p, t: (C * ((p < t) & (y == 1)) + ((p >= t) & (y == 0))).mean()
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.plot(grid_t, [cost(cv.y.to_numpy(), cv[best].to_numpy(), t) for t in grid_t], color=COLORS[best], lw=2,
            label=f"{NAMES[best]}, validation croisée")
    ax.plot(grid_t, [cost(te.y.to_numpy(), te[best].to_numpy(), t) for t in grid_t], color=COLORS[best], lw=2, ls="--",
            label=f"{NAMES[best]}, test")
    ax.axhline(cost(te.y.to_numpy(), te.persistence.to_numpy(), 0.5), color=COLORS["persistence"], lw=1.5, ls=":",
               label="persistance, test")
    ax.axvline(tc, color="#2ca02c", lw=1.5, label=f"seuil retenu en validation ({tc:.2f})")
    ax.axvline(1 / (1 + C), color="#9467bd", lw=1.5, ls="-.", label=f"règle de Bayes 1/(1+c) = {1 / (1 + C):.2f}")
    ax.set(xlabel="seuil de décision", ylabel=f"coût moyen par créneau (c = {C})", title=f"Coût selon le seuil, {h} min")
    ax.legend(fontsize=6.5)
    save(fig, out / "cost_threshold.png")

    # errors by local hour, with the blocked share behind
    yhat    = te[best] >= thr
    e       = pd.DataFrame({"hour": te.hour.astype(int), "y": te.y,
                            "fn_m": ~yhat & (te.y == 1), "fp_m": yhat & (te.y == 0),
                            "fn_p": (te.persistence < 0.5) & (te.y == 1), "fp_p": (te.persistence >= 0.5) & (te.y == 0)})
    by      = e.groupby("hour").mean()
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.bar(by.index, by.y, color="#fdd0a2", width=0.9, label="part bloquée (cible)", zorder=0)
    ax.plot(by.index, by.fn_p, color=COLORS["persistence"], ls="--", lw=1.5, marker="o", ms=2.5, label="faux négatifs, persistance")
    ax.plot(by.index, by.fp_p, color=COLORS["persistence"], ls=":", lw=1.5, marker="s", ms=2.5, label="faux positifs, persistance")
    ax.plot(by.index, by.fn_m, color=COLORS[best], ls="--", lw=1.8, marker="o", ms=2.5, label=f"faux négatifs, {NAMES[best]}")
    ax.plot(by.index, by.fp_m, color=COLORS[best], ls=":", lw=1.8, marker="s", ms=2.5, label=f"faux positifs, {NAMES[best]}")
    ax.set(xlabel="heure locale", ylabel="part des lignes du test", title=f"Erreurs selon l'heure, test, {h} min",
           xticks=range(0, 24, 3))
    ax.legend(fontsize=6.3, ncol=1, loc="upper left")
    save(fig, out / "errors_by_hour.png")

    # F1 by day
    bd      = pd.read_csv(out / "by_day.csv").pivot(index="day", columns="model", values="f1")
    days    = pd.to_datetime(bd.index)
    fig, ax = plt.subplots(figsize=(5.2, 3))
    for i, d in enumerate(days):
        if d.dayofweek >= 5:
            ax.axvspan(i - 0.5, i + 0.5, color="#ffe9a8", zorder=0, label="week-end" if d.dayofweek == 5 else None)
    for n in ("persistence", best):
        ax.plot(range(len(bd)), bd[n], "o-", color=COLORS[n], lw=2, label=NAMES[n])
    ax.set(xticks=range(len(bd)), xticklabels=[f"{DAYS[d.dayofweek]} {d.day}/10" for d in days],
           ylabel="F1", title=f"F1 par jour de test, {h} min")
    ax.tick_params(axis="x", labelsize=7)
    ax.legend()
    save(fig, out / "f1_by_day.png")

    # gain per station, on the map
    rows = []
    for code, d in te.groupby("station_code"):
        if d.y.sum() < 5:
            continue
        rows.append({"station_code": code, "gain": f1_score(d.y, d[best] >= thr) - f1_score(d.y, d.persistence >= 0.5)})
    sg      = pd.DataFrame(rows).set_index("station_code").join(st)
    sg.to_csv(out / "station_gain.csv")
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    lim     = 0.2                              # a few stations go beyond; the colour bar shows the overflow
    for zone, mk in (("Paris", "o"), ("banlieue", "^")):
        d  = sg[sg.zone == zone]
        sc = ax.scatter(d.lon, d.lat, c=d.gain, s=55, marker=mk, cmap="RdYlGn", vmin=-lim, vmax=lim,
                        edgecolor="k", linewidth=0.5)
    cb = fig.colorbar(sc, ax=ax, shrink=0.85, extend="both")
    cb.set_label("F1 du modèle − F1 de la persistance")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="w", mec="k", label="Paris"),
                       Line2D([], [], marker="^", ls="", mfc="w", mec="k", label="banlieue")], loc="lower left")
    ax.set(xlabel="longitude", ylabel="latitude",
           title=f"Gain par station, test, {h} min ({(sg.gain > 0).sum()} / {len(sg)} positives)")
    ax.set_aspect(1 / np.cos(np.radians(48.86)))
    save(fig, out / "station_gain.png")

    # confusion matrices, counts and row shares
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, n, yh, cmap in ((axes[0], "persistence", te.persistence >= 0.5, "Greys"), (axes[1], best, te[best] >= thr, "Reds")):
        m = pd.crosstab(te.y, yh).reindex(index=[0, 1], columns=[False, True], fill_value=0).to_numpy()
        r = m / m.sum(axis=1, keepdims=True)
        ax.imshow(r, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}\n({100 * r[i, j]:.1f} %)", ha="center", va="center", fontsize=8,
                        color="white" if r[i, j] > 0.6 else "black")
        ax.set(xticks=[0, 1], xticklabels=["prédit libre", "prédit bloqué"], yticks=[0, 1],
               yticklabels=["vraiment libre", "vraiment bloqué"], title=NAMES[n])
        ax.grid(False)
    fig.suptitle(f"Matrices de confusion, test, {h} min (part par ligne)", fontweight="bold", fontsize=10)
    save(fig, out / "confusion.png")

    # importance, coloured by feature family
    imp       = pd.read_csv(out / "importance.csv", index_col=0).head(15)[::-1]
    colors    = [FAM_C[FAM_OF.get(v, "station, source")] for v in imp.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4), sharey=True)
    axes[0].barh(imp.index, imp.impurity, color=colors, edgecolor="k", linewidth=0.3)
    axes[1].barh(imp.index, imp.permutation, color=colors, edgecolor="k", linewidth=0.3)
    axes[0].set(title="impureté (sur l'apprentissage)", xlabel="baisse d'impureté")
    axes[1].set(title="permutation (sur la validation)", xlabel="baisse de PR-AUC")
    fig.legend(handles=[Patch(fc=c, ec="k", label=k) for k, c in FAM_C.items()], loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "importance.png", dpi=DPI)
    plt.close(fig)

    # pruning path
    t       = pd.read_csv(out / "tuning.csv")
    t       = t[t.model == "tree"].sort_values("ccp_alpha")
    a_best  = t.loc[t.cv_pr_auc.idxmax()]
    a_sel   = s["chosen"]["tree"]["params"]["ccp_alpha"]
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.fill_between(t.ccp_alpha, t.cv_pr_auc - t.cv_se, t.cv_pr_auc + t.cv_se, color=COLORS["tree"], alpha=0.2,
                    label="± un écart-type")
    ax.plot(t.ccp_alpha, t.cv_pr_auc, "o-", color=COLORS["tree"], lw=2, label="PR-AUC moyenne des trois plis")
    ax.axhline(a_best.cv_pr_auc - a_best.cv_se, color="grey", ls=":", lw=1, label="meilleur − un écart-type")
    ax.axvline(a_best.ccp_alpha, color="#1f77b4", ls="--", lw=1.2, label=rf"meilleur $\alpha$ = {a_best.ccp_alpha:g}")
    ax.axvline(a_sel, color="#d62728", lw=1.5, label=rf"retenu (règle d'un écart-type) $\alpha$ = {a_sel:g}")
    ax.set(xscale="log", xlabel=r"pénalité $\alpha$ (échelle log)", ylabel="PR-AUC (validation croisée)",
           title=f"Élagage CART par coût-complexité, {h} min")
    ax.legend(fontsize=6.3, loc="lower center")
    save(fig, out / "tree_path.png")


def main():
    style()
    st = descriptive(grid(load()))
    s  = summaries()
    compare(s)
    cv_folds(s)
    gains(s)
    protocol(s)
    group_audit(s)
    for h in (30, 60):
        per_horizon(h, s[h], st)
    print("figures written to results/")


if __name__ == "__main__":
    main()
