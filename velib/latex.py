"""python -m velib.latex : write report/report.tex and slides/slides.tex from results/.

Same text and figures as the Typst report and slides; numbers come from results/.
"""

import csv
import json
import re
from pathlib import Path

RES = Path("results")

NAMES = {
    "majority"      : "classe majoritaire",
    "persistence"   : "persistance",
    "naive_bayes"   : "Bayes naïf",
    "lda"           : "LDA",
    "knn"           : "$k$-PPV",
    "tree"          : "arbre élagué",
    "bagging"       : "bagging",
    "random_forest" : "forêt aléatoire",
    "extra_trees"   : "Extra-Trees",
    "adaboost"      : "AdaBoost",
    "boosting"      : "gradient boosting",
}
MODELS = ["persistence", "naive_bayes", "lda", "knn", "tree", "bagging",
          "random_forest", "extra_trees", "adaboost", "boosting"]


def f(x, d=3):
    return f"{float(x):.{d}f}"


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}\\,\\%"


def ci(v):
    return f"[{f(v[0])}\\,;\\,{f(v[1])}]"


def num(n):
    return f"{n:,}".replace(",", "\\,")


def values() -> dict:
    au   = json.loads((RES / "audit.json").read_text())
    ds   = json.loads((RES / "descriptive.json").read_text())
    s    = {h: json.loads((RES / f"h{h}/summary.json").read_text()) for h in (30, 60)}
    grp  = list(csv.DictReader(open(RES / "h30/by_group.csv")))
    sel  = list(csv.DictReader(open(RES / "feature_selection.csv")))
    s30, s60 = s[30], s[60]
    b30, b60 = s30["best_cv"], s60["best_cv"]
    t30, t60 = s30["test"], s60["test"]

    def cut(x):
        b = x["best_cv"]
        return 1 - x["test"][b]["mean_cost_at_cost_threshold"] / x["test"]["persistence"]["mean_cost_at_cost_threshold"]

    def cv(x, n):
        return f(x["chosen"][n]["cv_pr_auc"]) if n in x["chosen"] else "---"

    def step(prefix):
        return f(next(r for r in sel if r["step"].startswith(prefix))["cv_pr_auc"])

    main_rows = "\n".join(
        f"{NAMES[n]} & {cv(s30, n)} & {f(t30[n]['pr_auc'])} & {f(t30[n]['f1'])} & {f(t30[n]['mean_cost_at_cost_threshold'])}"
        f" & {cv(s60, n)} & {f(t60[n]['pr_auc'])} & {f(t60[n]['f1'])} & {f(t60[n]['mean_cost_at_cost_threshold'])} \\\\"
        for n in ["majority"] + MODELS)

    slide_rows = "\n".join(
        f"{NAMES[n]} & {cv(s30, n)} & {f(t30[n]['f1'])} & {f(t30[n]['mean_cost_at_cost_threshold'])} & "
        f"{cv(s60, n)} & {f(t60[n]['f1'])} & {f(t60[n]['mean_cost_at_cost_threshold'])} \\\\"
        for n in MODELS)

    tex      = lambda s: s.replace(" x ", " $\\times$ ").replace("_", "\\_")
    sel_rows = "\n".join(f"{tex(r['step'])} & {f(r['cv_pr_auc'])} \\\\" for r in sel)

    g        = {(r["model"], r["group"]): r for r in grp}
    grp_rows = "\n".join(
        f"{z} & {NAMES[m]} & {r['n']} & {pct(r['prevalence'])} & {f(r['tpr'])} $\\pm$ {f(1.96 * float(r['tpr_se']))} & "
        f"{f(r['fpr'])} & {f(r['precision'])} \\\\"
        for z in ("Paris", "banlieue") for m in ("persistence", b30) for r in [g[(m, z)]])

    return {
        "rows": num(au["rows"]), "stations": au["stations"], "paris": au["paris_stations"],
        "communes": au["communes_banlieue"], "snapshots": num(au["snapshots"]), "gaps": au["gaps_over_20min"],
        "gap_h": au["longest_gap_hours"], "incomplete": au["incomplete_snapshots"], "dups": au["duplicate_rows"],
        "cap_missing": num(au["capacity_missing_rows"]), "gt_cap": num(au["bikes_plus_docks_gt_cap"]),
        "lt_cap": num(au["bikes_plus_docks_lt_cap"]), "not_renting": au["not_renting_rows"],
        "not_renting_st": au["not_renting_stations"], "lag": au["source_lag_median_min"],

        "rate_med": pct(ds["rate_median_station"]), "rate_max": pct(ds["rate_max_station"]),
        "over25": ds["stations_over_25pct"], "episodes": num(ds["episodes"]),
        "one_slot": pct(ds["share_one_slot"], 0), "over2h": pct(ds["time_in_episodes_over_2h"], 0),

        "prev_refit": pct(s30["prevalence"]["refit"]), "prev_test": pct(s30["prevalence"]["test"]),
        "n_refit": num(s30["rows"]["refit"]), "n_test": num(s30["rows"]["test"]), "c": s30["cost_ratio"],

        "sel_base": step("base ("), "sel_no_te": step("base sans"), "sel_oof": step("base, taux"),
        "sel_dow": step("+ taux"), "sel_rows": sel_rows,

        "main_rows": main_rows, "slide_rows": slide_rows, "grp_rows": grp_rows,
        "best": NAMES[b30], "best60": NAMES[b60],
        "best_cv": f(s30["chosen"][b30]["cv_pr_auc"]), "best_se": f(s30["chosen"][b30]["cv_se"]),
        "best_f1": f(t30[b30]["f1"]), "pers_f1": f(t30["persistence"]["f1"]), "pers60_f1": f(t60["persistence"]["f1"]),
        "gain30": ci(s30["dispersion"][b30]["f1_gain_vs_persistence"]),
        "gain60": ci(s60["dispersion"][b60]["f1_gain_vs_persistence"]),
        "share_pos": pct(s30["dispersion"][b30]["share_gain_positive"], 0),
        "best_cost": f(t30[b30]["mean_cost_at_cost_threshold"]), "pers_cost": f(t30["persistence"]["mean_cost_at_cost_threshold"]),
        "cut30": pct(cut(s30), 0), "cut60": pct(cut(s60), 0), "thr_cost": f(s30["chosen"][b30]["thr_cost"]),
        "tree_f1": f(t30["tree"]["f1"]), "tree_alpha": s30["chosen"]["tree"]["params"]["ccp_alpha"],

        "rs30": f(s30["random_split"]["random_split_pr_auc"]), "ch30": f(s30["random_split"]["chrono_test_pr_auc"]),
        "rs60": f(s60["random_split"]["random_split_pr_auc"]), "ch60": f(s60["random_split"]["chrono_test_pr_auc"]),

        "share_change": pct(s30["changes"]["share_changing_state"]), "f1_changes": f(s30["changes"]["best_f1_on_changes"]),
        "new_blocks": pct(s30["changes"]["best_recall_new_blocks"], 0),
        "abl_full": f(s30["ablation"]["fold3_full_pr_auc"]), "abl_nostate": f(s30["ablation"]["fold3_no_state_pr_auc"]),
    }


def fill(template: str, v: dict) -> str:
    out     = re.sub(r"@@(\w+)@@", lambda m: str(v[m.group(1)]), template)
    missing = re.findall(r"@@\w+@@", out)
    if missing:
        raise KeyError(missing)
    return out


REPORT = r"""\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{lmodern}
\usepackage[margin=1.9cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{subcaption}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small}
\graphicspath{{../results/}}
\setlength{\parskip}{2pt}

\title{Vélib' sous tension : prévoir un départ impossible}
\author{Sokheng Din}
\date{M2 Machine Learning --- question A --- décembre 2026}

\begin{document}
\maketitle

\section{Question}

\textbf{Cible.} Une station est en \emph{départ impossible} au créneau $t$ si elle a moins de deux
vélos disponibles ou si elle ne loue pas (\texttt{is\_renting = 0}). \textbf{Horizon.} 30 minutes
(deux pas de collecte), 60 minutes en complément. \textbf{Population.} Les 80 stations, un modèle
commun. \textbf{Références.} La classe majoritaire (jamais bloquée) et la persistance (l'état futur
égale l'état courant). On prédit un état observé du service sur la période collectée, pas la demande.

\section{Données}

Le fichier figé (md5 \texttt{02ab1e3f\ldots5dc7}, vérifié par le code) contient @@rows@@ lignes,
@@stations@@ stations (@@paris@@ à Paris, 30 en banlieue sur @@communes@@ communes) et @@snapshots@@
instantanés du 25 août au 8 octobre 2026.

\begin{table}[h]
\centering\small
\begin{tabular}{lrp{8.8cm}}
\toprule
Constat & Nombre & Traitement \\
\midrule
Interruptions $>$ 20 min & @@gaps@@ & la plus longue : @@gap_h@@\,h (23--24 sept.) ; créneaux laissés vides, jamais interpolés \\
Instantanés incomplets & @@incomplete@@ & stations absentes laissées vides \\
Doublons station $\times$ instant & @@dups@@ & --- \\
Capacité manquante & @@cap_missing@@ & capacité constante par station : reprise de la station \\
Vélos + bornettes $\neq$ capacité & @@gt_cap@@ ($>$) / @@lt_cap@@ ($<$) & conservé : bornettes hors service ; la cible ne dépend que des vélos \\
Lignes hors location & @@not_renting@@ (@@not_renting_st@@ stations) & comptées comme départ impossible \\
Retard de la source & médiane @@lag@@ min & variable \texttt{staleness} \\
\bottomrule
\end{tabular}
\caption{Audit de la collecte (comptes sur le fichier brut).}
\end{table}

Les instantanés sont ramenés sur une grille de 15 minutes par station et les heures converties en
heure de Paris (UTC+2). La cible concerne @@prev_refit@@ des lignes avant le test et @@prev_test@@ en
test. Elle dépend de l'heure, du jour et de la zone (figure~\ref{fig:week}) : en semaine, la banlieue
se vide en journée, Paris est plus chargé la nuit et le vendredi matin. Elle dépend surtout de la
station (figure~\ref{fig:desc}) : la médiane des stations est bloquée @@rate_med@@ du temps, la plus
touchée @@rate_max@@ ; @@over25@@ stations dépassent 25\,\%.

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{weekly_heatmap.png}
\caption{Part des stations bloquées par jour et heure locale.}
\label{fig:week}
\end{figure}

\begin{figure}[h]
\centering
\begin{subfigure}{0.42\linewidth}
\includegraphics[width=\linewidth]{station_map.png}
\caption{Part du temps bloquée par station.}
\label{fig:desc}
\end{subfigure}\hfill
\begin{subfigure}{0.56\linewidth}
\includegraphics[width=\linewidth]{episode_length.png}
\caption{Durée des épisodes bloqués (créneaux consécutifs).}
\end{subfigure}
\caption{Où et combien de temps les stations sont bloquées.}
\end{figure}

Sur @@episodes@@ épisodes bloqués, @@one_slot@@ ne durent qu'un créneau (le seuil de deux vélos
oscille), mais @@over2h@@ du temps bloqué appartient à des épisodes de plus de deux heures : c'est ce
qui rend la persistance si forte à 30 minutes.

\section{Protocole}

\textbf{Découpage chronologique}, aucun mélange aléatoire. Le test couvre le 1\textsuperscript{er} au
8 octobre (@@n_test@@ lignes) et n'est évalué qu'une fois. Les choix sont faits par \emph{validation
croisée temporelle à origine glissante} : trois semaines (8--14, 15--22, 24--30 sept.), chacune
prédite par un modèle ajusté sur tout ce qui la précède, avec embargo aux frontières. Le modèle
retenu est réajusté sur toute la période avant le test (@@n_refit@@ lignes).

\textbf{Variables}, calculées par station avec le passé seulement : état courant (vélos mécaniques et
électriques, bornettes, remplissage, cible courante), retards à 15, 30, 60 et 120 min, variations,
moyenne et minimum glissants sur une heure, état un jour avant le créneau cible, heure locale (sinus,
cosinus), jour, week-end, férié, fin des vacances, Paris ou banlieue, coordonnées, retard de la
source, remplissage et part bloquée chez les cinq voisines au même instant.

\textbf{Sélection de variables}, par la même validation croisée (boosting, test jamais utilisé) : un
groupe n'est gardé que s'il gagne plus de 0,001 de PR-AUC. Un taux historique station $\times$ heure,
estimé sur les lignes mêmes de l'apprentissage, \emph{fuit} : il retient l'état de chaque ligne. Le
retirer fait passer la PR-AUC CV de @@sel_base@@ à @@sel_no_te@@ (sur le test, qui n'était pas
touché par la fuite, l'effet est faible) ; sa version hors semaine
(@@sel_oof@@) n'apporte rien de plus. La version station $\times$ jour $\times$ heure, à quatre
observations par case, s'effondre (@@sel_dow@@). Aucun des cinq groupes ajoutés (mémoire de 4\,h, âge
de l'état, vélos la veille et la semaine précédente, tendance des voisines) ne dépasse le seuil : plus
de variables n'est pas mieux.

\textbf{Modèles}, toutes les familles du cours : Bayes naïf gaussien, LDA, $k$-PPV
($k \in \{25, 51, 101\}$, dix variables standardisées), CART élagué par coût-complexité avec la règle
d'un écart-type, puis la suite du TP 4 : bagging, forêt aléatoire, Extra-Trees, AdaBoost, gradient
boosting. Imputation et standardisation sont dans une chaîne \texttt{Pipeline} ajustée dans chaque
pli ; grilles fixées avant tout résultat ; critère : PR-AUC moyenne des trois plis.

\textbf{Seuil.} Paramètre de décision, pas du modèle. Deux règles, réglées sur les prédictions hors
pli : F1 maximal, et coût moyen minimal avec $c = c_{\mathrm{FN}}/c_{\mathrm{FP}} = @@c@@$ (une
station vide non annoncée laisse un usager sans vélo, une fausse alerte coûte une vérification). La
règle de Bayes à coûts donnerait $1/(1+c) = 0{,}25$ pour une probabilité calibrée. \textbf{Mesures.}
PR-AUC, F1, coût moyen, matrice de confusion, par zone, par jour et par heure ; intervalle à 95\,\%
par bootstrap des jours de test (500 tirages, appariés entre modèles).

\section{Résultats}

\begin{table}[h]
\centering\small
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{30 min} & \multicolumn{4}{c}{60 min} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Modèle & CV & PR-AUC & F1 & Coût & CV & PR-AUC & F1 & Coût \\
\midrule
@@main_rows@@
\bottomrule
\end{tabular}
\caption{CV : PR-AUC moyenne des trois plis temporels. Autres colonnes : test du 1\textsuperscript{er}
au 8 octobre ; F1 au seuil F1 ; coût moyen au seuil de coût ($c = @@c@@$). La persistance donne un
score binaire : sa PR-AUC est pénalisée par construction, comparer F1 et coût.}
\label{tab:main}
\end{table}

Le modèle retenu par la validation croisée est le \textbf{@@best@@} (PR-AUC CV @@best_cv@@ $\pm$ @@best_se@@). Sur le
test à 30 min, il atteint un F1 de @@best_f1@@ contre @@pers_f1@@ pour la persistance : gain apparié
@@gain30@@, positif dans @@share_pos@@ des tirages. Son coût moyen est @@best_cost@@ contre
@@pers_cost@@, soit @@cut30@@ de moins. À 60 min, la persistance tombe à un F1 de @@pers60_f1@@ ; le
meilleur modèle (@@best60@@) gagne @@gain60@@ et réduit le coût de @@cut60@@
(figures~\ref{fig:compare} et~\ref{fig:gain}).

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{model_compare.png}
\caption{F1 et coût moyen sur le test, par modèle et horizon ; pointillés : persistance.}
\label{fig:compare}
\end{figure}

\begin{figure}[h]
\centering
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{gain_ci.png}
\caption{Gain de F1 sur la persistance, IC 95\,\%.}
\label{fig:gain}
\end{subfigure}\hfill
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{cv_folds.png}
\caption{PR-AUC de chaque semaine de validation.}
\end{subfigure}
\caption{Gain et stabilité.}
\end{figure}

\begin{figure}[h]
\centering
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/pr_curves.png}
\caption{Précision-rappel, test, 30 min.}
\end{subfigure}\hfill
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/cost_threshold.png}
\caption{Coût moyen selon le seuil.}
\label{fig:cost}
\end{subfigure}
\caption{Classement du risque et choix du seuil.}
\end{figure}

Le seuil de coût retenu (@@thr_cost@@) est proche de 0,25 et la courbe de coût est plate autour
(figure~\ref{fig:cost}) : le choix du seuil est robuste. Le modèle est bien calibré sur le test, ce
qui explique cet accord avec la règle de Bayes à coûts.

\begin{table}[h]
\centering\small
\begin{tabular}{llrrrrr}
\toprule
Zone & Modèle & $n$ & Taux de base & TPR (IC 95\,\%) & FPR & VPP \\
\midrule
@@grp_rows@@
\bottomrule
\end{tabular}
\caption{Audit par zone, test à 30 min, seuil F1. Taux de base différents : TPR, FPR et VPP ne
peuvent pas être égalisés à la fois (cours 6).}
\label{tab:group}
\end{table}

\textbf{Par zone} (tableau~\ref{tab:group}), le modèle gagne du rappel dans les deux groupes, au prix
de quelques fausses alertes de plus ; la précision reste proche de celle de la persistance.

\section{Ce que le protocole change}

\begin{figure}[h]
\centering
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{protocol_bars.png}
\caption{La même forêt, quatre estimations.}
\end{subfigure}\hfill
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/tree_path.png}
\caption{Élagage CART, règle d'un écart-type.}
\end{subfigure}
\caption{Estimations de performance et élagage.}
\end{figure}

Le tirage aléatoire de 30\,\% des lignes annonce @@rs30@@ à 30 min et @@rs60@@ à 60 min, contre
@@ch30@@ et @@ch60@@ sur le test chronologique. L'erreur hors-sac, que le TP 4 utilise pour régler
$m$, est aussi optimiste : une ligne hors-sac a ses voisines à 15 minutes dans l'échantillon
bootstrap. Elle désigne le même $m$ que la validation croisée à 30 min, pas à 60 min (1,0 contre 0,5) ; elle
ne remplace pas une estimation chronologique. La validation croisée temporelle, elle, est proche du test.

\section{Erreurs et apport des variables}

\begin{figure}[h]
\centering
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/errors_by_hour.png}
\caption{Erreurs par heure, test, 30 min.}
\end{subfigure}\hfill
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/station_gain.png}
\caption{Gain de F1 par station.}
\end{subfigure}
\caption{Où et quand le modèle se trompe.}
\end{figure}

\textbf{Changements d'état.} La persistance a par construction un F1 nul sur les lignes où l'état
change (@@share_change@@ du test). Le meilleur modèle y obtient @@f1_changes@@ et anticipe
@@new_blocks@@ des blocages nouveaux : l'essentiel de son apport. Les erreurs restantes se concentrent
en journée (8\,h--20\,h), quand les stations changent le plus, et sur des stations à un ou deux vélos
dont l'état oscille.

\begin{figure}[h]
\centering
\includegraphics[width=0.8\linewidth]{h30/importance.png}
\caption{Importance par impureté (apprentissage) et par permutation (validation), forêt du troisième pli.}
\label{fig:imp}
\end{figure}

\textbf{Variables} (figure~\ref{fig:imp}). L'état courant, le nombre de vélos et la moyenne glissante
dominent ; l'heure vient ensuite. Impureté et permutation ne classent pas les variables de la même
façon : la première avantage les variables continues, la seconde partage l'importance entre variables
d'état corrélées. Sans le bloc « état courant et passé récent », la PR-AUC du boosting sur la troisième
semaine tombe de @@abl_full@@ à @@abl_nostate@@. Ces importances décrivent le modèle, non des causes.

\section{Limites et conclusion}

Six semaines de fin d'été, huit jours de test et trois plis de validation : les intervalles restent
larges et le modèle n'est pas valide pour l'hiver, des grèves ou des travaux. La source retarde
d'environ une heure, si bien que « l'état courant » est souvent déjà ancien. Le rapport de coûts
$c = @@c@@$ est notre choix, pas celui de l'opérateur ; un autre $c$ change le seuil, pas le modèle.

À 30 minutes, la persistance est une référence très forte, parce que la plupart du temps bloqué tient
dans de longs épisodes. Sous un protocole temporel strict, les ensembles d'arbres la battent nettement
mais modestement en F1, réduisent le coût d'environ un sixième et anticipent une partie des blocages
qu'elle ne peut pas voir ; l'écart grandit à 60 minutes. Le protocole compte plus que le modèle : une variable qui
fuyait faussait la validation, et les modèles les plus riches ne se séparent que de quelques millièmes. Ces résultats sont datés
de la période collectée.

\vspace{3pt}
{\small Données : Vélib' Métropole, disponibilité en temps réel, Paris Data, licence ODbL. Code et
reproduction : github.com/SokhengDin/velib-sous-tension.}

\end{document}
"""


SLIDES = r"""\documentclass[aspectratio=169,11pt]{beamer}
\usetheme{Madrid}
\usecolortheme{beaver}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{booktabs}
\usepackage{graphicx}
\graphicspath{{../results/}}
\setbeamertemplate{navigation symbols}{}

\title[Vélib' sous tension]{Vélib' sous tension}
\subtitle{Prévoir un départ impossible, 30 minutes à l'avance}
\author{Sokheng Din}
\institute{M2 Machine Learning --- question A --- Université d'Évry}
\date{décembre 2026}

\newcommand{\note}[1]{{\small\color{darkgray}#1}}

\begin{document}

\begin{frame}
\titlepage
\end{frame}

\begin{frame}{La question}
\begin{itemize}
\item \textbf{Cible} : moins de 2 vélos, ou station qui ne loue pas
\item \textbf{Horizon} : 30 min (60 min en complément)
\item \textbf{Population} : 80 stations (50 Paris, 30 banlieue), un modèle commun
\item \textbf{Références} : classe majoritaire, persistance (l'état futur = l'état courant)
\end{itemize}
\vspace{8pt}
Cible : @@prev_refit@@ des lignes avant le test, @@prev_test@@ en test.
\end{frame}

\begin{frame}{Les données ne sont pas parfaites}
\begin{columns}[T]
\begin{column}{0.42\textwidth}
\begin{itemize}
\item @@snapshots@@ instantanés, 25 août -- 8 oct.
\item @@gaps@@ interruptions, dont une de @@gap_h@@\,h
\item @@incomplete@@ instantanés incomplets
\item @@cap_missing@@ capacités manquantes
\item @@not_renting@@ lignes hors location
\item Trous laissés vides, jamais interpolés
\item Heures UTC $\to$ heure de Paris
\end{itemize}
\end{column}
\begin{column}{0.58\textwidth}
\includegraphics[width=\linewidth]{target_by_hour.png}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Quand les stations se vident}
\centering
\includegraphics[height=0.68\textheight]{weekly_heatmap.png}

\note{Banlieue vide en journée de semaine ; Paris chargé la nuit et le vendredi matin.}
\end{frame}

\begin{frame}{Où, et combien de temps}
\begin{columns}[T]
\begin{column}{0.42\textwidth}
\includegraphics[width=\linewidth]{station_map.png}
\end{column}
\begin{column}{0.58\textwidth}
\includegraphics[width=\linewidth]{episode_length.png}

\note{@@one_slot@@ des épisodes durent 15 min, mais @@over2h@@ du temps bloqué est dans des
épisodes de plus de 2\,h : la persistance est forte.}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Protocole}
\begin{itemize}
\item Variables du passé seulement, calculées par station
\item \textbf{Validation croisée temporelle} : 3 semaines (8--14, 15--22, 24--30 sept.), chacune
  prédite par un modèle ajusté sur tout ce qui précède ; embargo aux frontières
\item Imputation et standardisation réajustées dans chaque pli (\texttt{Pipeline})
\item Modèle retenu réajusté sur tout l'avant-test, \textbf{test du 1\textsuperscript{er} au 8 oct. évalué une fois}
\item Seuils sur les prédictions hors pli : F1, et coût $c = c_{\mathrm{FN}}/c_{\mathrm{FP}} = @@c@@$
\end{itemize}
\end{frame}

\begin{frame}{Sélection des variables : une fuite trouvée}
\centering\small
\begin{tabular}{lr}
\toprule
Variante (boosting, validation croisée) & PR-AUC CV \\
\midrule
@@sel_rows@@
\bottomrule
\end{tabular}

\vspace{6pt}
\note{Le taux station $\times$ heure, estimé sur les lignes mêmes, retient l'état de chaque ligne.
Aucun groupe ajouté ne gagne plus de 0,001.}
\end{frame}

\begin{frame}{Toutes les familles du cours}
\centering\small
\begin{tabular}{lrrrrrr}
\toprule
Modèle & CV 30 & F1 30 & Coût 30 & CV 60 & F1 60 & Coût 60 \\
\midrule
@@slide_rows@@
\bottomrule
\end{tabular}
\end{frame}

\begin{frame}{Comparaison sur le test}
\centering
\includegraphics[height=0.78\textheight]{model_compare.png}
\end{frame}

\begin{frame}{Un gain petit mais réel}
\begin{columns}[T]
\begin{column}{0.5\textwidth}
\includegraphics[width=\linewidth]{gain_ci.png}
\end{column}
\begin{column}{0.5\textwidth}
\includegraphics[width=\linewidth]{cv_folds.png}
\end{column}
\end{columns}
\note{@@best@@ : F1 @@best_f1@@ contre @@pers_f1@@, coût $-$@@cut30@@ à 30 min, $-$@@cut60@@ à 60 min.}
\end{frame}

\begin{frame}{Classer le risque, choisir le seuil}
\begin{columns}[T]
\begin{column}{0.46\textwidth}
\includegraphics[width=\linewidth]{h30/pr_curves.png}
\end{column}
\begin{column}{0.54\textwidth}
\includegraphics[width=\linewidth]{h30/cost_threshold.png}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Probabilités et erreurs}
\begin{columns}[T]
\begin{column}{0.42\textwidth}
\includegraphics[width=\linewidth]{h30/calibration.png}
\end{column}
\begin{column}{0.58\textwidth}
\includegraphics[width=\linewidth]{h30/confusion.png}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Quand le modèle se trompe}
\begin{columns}[T]
\begin{column}{0.5\textwidth}
\includegraphics[width=\linewidth]{h30/errors_by_hour.png}
\end{column}
\begin{column}{0.5\textwidth}
\includegraphics[width=\linewidth]{h30/f1_by_day.png}
\end{column}
\end{columns}
\note{Persistance : F1 nul sur les @@share_change@@ de lignes qui changent d'état ; le modèle
anticipe @@new_blocks@@ des blocages nouveaux.}
\end{frame}

\begin{frame}{Par station et par zone}
\begin{columns}[T]
\begin{column}{0.42\textwidth}
\includegraphics[width=\linewidth]{h30/station_gain.png}
\end{column}
\begin{column}{0.58\textwidth}
\includegraphics[width=\linewidth]{group_audit.png}

\note{Taux de base différents : TPR, FPR et VPP ne s'égalisent pas à la fois (cours 6).}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Élagage : règle d'un écart-type}
\begin{columns}[T]
\begin{column}{0.6\textwidth}
\includegraphics[width=\linewidth]{h30/tree_path.png}
\end{column}
\begin{column}{0.4\textwidth}
\begin{itemize}
\item $R_\alpha(T) = R(T) + \alpha |T|$
\item $\alpha$ retenu : @@tree_alpha@@
\item Arbre lisible, F1 @@tree_f1@@ : bat déjà la persistance
\end{itemize}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Ce que le protocole change}
\begin{columns}[T]
\begin{column}{0.58\textwidth}
\includegraphics[width=\linewidth]{protocol_bars.png}
\end{column}
\begin{column}{0.42\textwidth}
\begin{itemize}
\item OOB et tirage aléatoire : créneaux voisins de 15 min des deux côtés
\item Optimistes, surtout à 60 min
\item La validation croisée temporelle suit le test
\end{itemize}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Importance : deux mesures, deux réponses}
\centering
\includegraphics[height=0.7\textheight]{h30/importance.png}

\note{Impureté biaisée vers les variables continues ; permutation partagée entre variables corrélées.}
\end{frame}

\begin{frame}{Limites}
\begin{itemize}
\item Six semaines de fin d'été, huit jours de test, trois plis de validation
\item Source mise à jour avec environ une heure de retard
\item Rapport de coûts choisi par nous, pas par l'opérateur
\item Le modèle prédit un état du service, pas la demande
\end{itemize}
\end{frame}

\begin{frame}{Conclusion}
\begin{itemize}
\item La persistance est une référence très forte : le temps bloqué tient dans de longs épisodes.
\item Les ensembles d'arbres la battent de peu en F1 et réduisent le coût d'environ un sixième ; l'écart grandit à 60 min.
\item Le protocole compte plus que le modèle : une variable qui fuyait faussait la validation.
\end{itemize}
\end{frame}

\end{document}
"""


def main():
    v = values()
    Path("report/report.tex").write_text(fill(REPORT, v))
    Path("slides/slides.tex").write_text(fill(SLIDES, v))
    print("wrote report/report.tex, slides/slides.tex")


if __name__ == "__main__":
    main()
