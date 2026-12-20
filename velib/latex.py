"""python -m velib.latex : write report/report.tex and slides/slides.tex from results/.

The numbers come from results/*.json and *.csv, so the LaTeX stays in step with a rerun.
Compile with:  cd report && pdflatex report.tex   /   cd slides && pdflatex slides.tex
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


def tex_escape(s):
    return s.replace("_", "\\_")


def values() -> dict:
    au   = json.loads((RES / "audit.json").read_text())
    s30  = json.loads((RES / "h30/summary.json").read_text())
    s60  = json.loads((RES / "h60/summary.json").read_text())
    grp  = list(csv.DictReader(open(RES / "h30/by_group.csv")))
    imp  = list(csv.DictReader(open(RES / "h30/importance.csv")))

    b30, b60 = s30["best_cv"], s60["best_cv"]
    t30, t60 = s30["test"], s60["test"]
    cut      = lambda s, b: 1 - s["test"][b]["mean_cost_at_cost_threshold"] / s["test"]["persistence"]["mean_cost_at_cost_threshold"]

    def cv(s, n):
        return f(s["chosen"][n]["cv_pr_auc"]) if n in s["chosen"] else "---"

    main_rows = "\n".join(
        f"{NAMES[n]} & {cv(s30, n)} & {f(t30[n]['pr_auc'])} & {f(t30[n]['f1'])} & "
        f"{f(t30[n]['mean_cost_at_cost_threshold'])} & {f(t60[n]['pr_auc'])} & {f(t60[n]['f1'])} & "
        f"{f(t60[n]['mean_cost_at_cost_threshold'])} \\\\"
        for n in ["majority"] + MODELS)

    slide_rows = "\n".join(
        f"{NAMES[n]} & {cv(s30, n)} & {f(t30[n]['f1'])} & {f(t30[n]['mean_cost_at_cost_threshold'])} & "
        f"{f(t60[n]['f1'])} & {f(t60[n]['mean_cost_at_cost_threshold'])} \\\\"
        for n in MODELS)

    g        = {(r["model"], r["group"]): r for r in grp}
    grp_rows = "\n".join(
        f"{z} & {NAMES[m]} & {r['n']} & {pct(r['prevalence'])} & {f(r['tpr'])} $\\pm$ {f(1.96 * float(r['tpr_se']))} & "
        f"{f(r['fpr'])} & {f(r['precision'])} \\\\"
        for z in ("Paris", "banlieue") for m in ("persistence", "random_forest") for r in [g[(m, z)]])

    rank     = {r[""]: (int(r["rank_impurity"]), int(r["rank_permutation"])) for r in imp}
    oob      = {o["max_features"]: o["oob_pr_auc"] for o in s30["oob"]}
    oob_list = ", ".join(f"{tex_escape(k)}\\,: {f(v)}" for k, v in oob.items())

    return {
        # audit
        "rows"             : f"{au['rows']:,}".replace(",", "\\,"),
        "stations"         : au["stations"],
        "paris"            : au["paris_stations"],
        "communes"         : au["communes_banlieue"],
        "snapshots"        : f"{au['snapshots']:,}".replace(",", "\\,"),
        "gaps"             : au["gaps_over_20min"],
        "gap_h"            : au["longest_gap_hours"],
        "incomplete"       : au["incomplete_snapshots"],
        "dups"             : au["duplicate_rows"],
        "cap_missing"      : f"{au['capacity_missing_rows']:,}".replace(",", "\\,"),
        "gt_cap"           : f"{au['bikes_plus_docks_gt_cap']:,}".replace(",", "\\,"),
        "lt_cap"           : f"{au['bikes_plus_docks_lt_cap']:,}".replace(",", "\\,"),
        "not_renting"      : au["not_renting_rows"],
        "not_renting_st"   : au["not_renting_stations"],
        "lag"              : au["source_lag_median_min"],
        # protocol
        "prev_refit"       : pct(s30["prevalence"]["refit"]),
        "prev_test"        : pct(s30["prevalence"]["test"]),
        "n_refit"          : f"{s30['rows']['refit']:,}".replace(",", "\\,"),
        "n_test"           : f"{s30['rows']['test']:,}".replace(",", "\\,"),
        "c"                : s30["cost_ratio"],
        # results
        "main_rows"        : main_rows,
        "slide_rows"       : slide_rows,
        "maj_cost"         : f(t30["majority"]["mean_cost_at_cost_threshold"]),
        "best"             : NAMES[b30],
        "best60"           : NAMES[b60],
        "best_cv"          : f(s30["chosen"][b30]["cv_pr_auc"]),
        "best_se"          : f(s30["chosen"][b30]["cv_se"]),
        "best_f1"          : f(t30[b30]["f1"]),
        "pers_f1"          : f(t30["persistence"]["f1"]),
        "pers60_f1"        : f(t60["persistence"]["f1"]),
        "gain30"           : ci(s30["dispersion"][b30]["f1_gain_vs_persistence"]),
        "gain60"           : ci(s60["dispersion"][b60]["f1_gain_vs_persistence"]),
        "share_pos"        : pct(s30["dispersion"][b30]["share_gain_positive"], 0),
        "best_cost"        : f(t30[b30]["mean_cost_at_cost_threshold"]),
        "pers_cost"        : f(t30["persistence"]["mean_cost_at_cost_threshold"]),
        "cut30"            : pct(cut(s30, b30), 0),
        "cut60"            : pct(cut(s60, b60), 0),
        "tree_gain"        : ci(s30["dispersion"]["tree"]["f1_gain_vs_persistence"]),
        "tree_f1"          : f(t30["tree"]["f1"]),
        "tree_alpha"       : s30["chosen"]["tree"]["params"]["ccp_alpha"],
        "rf_thr_cost"      : f(s30["chosen"]["random_forest"]["thr_cost"]),
        "grp_rows"         : grp_rows,
        "prev_paris"       : pct(g[("persistence", "Paris")]["prevalence"]),
        "prev_banlieue"    : pct(g[("persistence", "banlieue")]["prevalence"]),
        # protocol checks
        "rs30"             : f(s30["random_split"]["random_split_pr_auc"]),
        "ch30"             : f(s30["random_split"]["chrono_test_pr_auc"]),
        "rs60"             : f(s60["random_split"]["random_split_pr_auc"]),
        "ch60"             : f(s60["random_split"]["chrono_test_pr_auc"]),
        "oob_list"         : oob_list,
        "oob05"            : f(oob["0.5"]),
        "rf_cv"            : f(s30["chosen"]["random_forest"]["cv_pr_auc"]),
        "rf_test"          : f(t30["random_forest"]["pr_auc"]),
        # errors and variables
        "share_change"     : pct(s30["changes"]["share_changing_state"]),
        "f1_changes"       : f(s30["changes"]["best_f1_on_changes"]),
        "new_blocks"       : pct(s30["changes"]["best_recall_new_blocks"], 0),
        "abl_full"         : f(s30["ablation"]["fold3_full_pr_auc"]),
        "abl_nostate"      : f(s30["ablation"]["fold3_no_state_pr_auc"]),
        "min4_imp"         : rank["min4"][0],
        "min4_perm"        : rank["min4"][1],
        "hour_imp"         : rank["hour_sin"][0],
        "hour_perm"        : rank["hour_sin"][1],
    }


def fill(template: str, v: dict) -> str:
    out     = re.sub(r"@@(\w+)@@", lambda m: str(v[m.group(1)]), template)
    missing = re.findall(r"@@\w+@@", out)
    if missing:
        raise KeyError(missing)
    return out


REPORT = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{lmodern}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{subcaption}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small}
\graphicspath{{../results/}}

\title{Vélib' sous tension : prévoir un départ impossible}
\author{Sokheng Din}
\date{M2 Machine Learning --- question A --- décembre 2026}

\begin{document}
\maketitle

\section{Question}

\textbf{Cible.} Une station est en \emph{départ impossible} au créneau $t$ si elle a moins de deux
vélos disponibles ou si elle ne loue pas (\texttt{is\_renting = 0}) : dans les deux cas un usager ne
peut pas partir. \textbf{Horizon.} 30 minutes (deux pas de collecte), et 60 minutes en complément.
\textbf{Population.} Les 80 stations, avec un modèle commun. \textbf{Références.} La classe
majoritaire (jamais bloquée) et la persistance : l'état dans 30 minutes égale l'état courant.

On prédit un état observé du service sur la période collectée, pas la demande des usagers.

\section{Données et audit}

Le fichier figé (md5 \texttt{02ab1e3f\ldots5dc7}, vérifié par le code) contient @@rows@@ lignes,
@@stations@@ stations (@@paris@@ à Paris, 30 en banlieue sur @@communes@@ communes) et @@snapshots@@
instantanés du 25 août au 8 octobre 2026. Les problèmes repérés, puis leur traitement :

\begin{table}[h]
\centering\small
\begin{tabular}{lrp{8.5cm}}
\toprule
Constat & Nombre & Traitement \\
\midrule
Interruptions $>$ 20 min & @@gaps@@ & la plus longue : @@gap_h@@ h (23--24 sept.) ; créneaux laissés vides, jamais interpolés \\
Instantanés incomplets & @@incomplete@@ & stations absentes laissées vides \\
Doublons station $\times$ instant & @@dups@@ & --- \\
Capacité manquante & @@cap_missing@@ & capacité constante par station : reprise de la station elle-même \\
Vélos + bornettes $>$ capacité & @@gt_cap@@ & conservé ; la cible ne dépend que des vélos \\
Vélos + bornettes $<$ capacité & @@lt_cap@@ & normal : bornettes hors service \\
Lignes hors location & @@not_renting@@ (@@not_renting_st@@ stations) & comptées comme départ impossible \\
Retard de la source & médiane @@lag@@ min & variable \texttt{staleness} \\
\bottomrule
\end{tabular}
\caption{Audit de la collecte (comptes sur le fichier brut).}
\end{table}

Les instantanés sont ramenés sur une grille de 15 minutes par station (arrondi de l'heure de
collecte, dernier relevé gardé). Les heures sont converties en heure de Paris (UTC+2) avant tout
calcul calendaire. La cible concerne @@prev_refit@@ des lignes avant le test et @@prev_test@@ en test.
Elle varie fortement selon l'heure et la zone (figure~\ref{fig:hour}) : en semaine, la banlieue se
vide de 9\,h à 19\,h, Paris est plus chargé la nuit.

\begin{figure}[h]
\centering
\includegraphics[width=0.6\linewidth]{target_by_hour.png}
\caption{Part des stations bloquées par heure locale.}
\label{fig:hour}
\end{figure}

\section{Protocole}

\textbf{Découpage chronologique} (heure de Paris), aucun mélange aléatoire. Le test couvre le
1\textsuperscript{er} au 8 octobre (@@n_test@@ lignes) et n'est évalué qu'une fois. Les réglages sont choisis par
\emph{validation croisée temporelle à origine glissante} : trois semaines de validation (8--14 sept.,
15--22 sept., 24--30 sept.), chacune prédite par un modèle ajusté sur tout ce qui la précède. Une
ligne dont la cible tombe au-delà d'une frontière est retirée (embargo). Le modèle retenu est ensuite
réajusté sur toute la période avant le test (@@n_refit@@ lignes).

\textbf{Variables}, toutes calculées par station avec le passé seulement : état courant (vélos
mécaniques et électriques, bornettes, taux de remplissage, cible courante), retards à 15, 30, 60 et
120 min, variations, moyenne et minimum glissants sur une heure, état un jour avant le créneau cible,
heure locale (sinus, cosinus), jour, week-end, jour férié, fin des vacances d'été, Paris ou banlieue,
coordonnées, retard de mise à jour de la source, remplissage et part de stations bloquées chez les
cinq voisines les plus proches au même instant. Un taux historique de blocage par station $\times$
heure $\times$ week-end est réestimé dans chaque pli sur sa seule partie apprentissage.

\textbf{Modèles}, toutes les familles du cours : paramétriques (Bayes naïf gaussien, LDA), non
paramétrique ($k$-PPV, $k \in \{25, 51, 101\}$, vote pondéré, dix variables standardisées contre le
fléau de la dimension), CART élagué par coût-complexité, et la suite du TP 4 : bagging, forêt
aléatoire, Extra-Trees, AdaBoost, gradient boosting. Imputation et standardisation sont dans une
chaîne \texttt{Pipeline}, ajustée dans chaque pli. Grilles fixées avant tout résultat, critère :
PR-AUC moyenne sur les trois plis. Pour l'arbre, la règle d'un écart-type retient le $\alpha$ le plus
grand dont la PR-AUC reste à moins d'un écart-type du meilleur (figure~\ref{fig:tree}).

\textbf{Seuil.} Le seuil est un paramètre de décision, pas du modèle. Deux règles, réglées sur les
prédictions hors pli des trois semaines : le F1 maximal, et le coût moyen minimal avec
$c = c_{\mathrm{FN}}/c_{\mathrm{FP}} = @@c@@$ (une station vide non annoncée laisse un usager sans
vélo ; une fausse alerte coûte une vérification). Pour une probabilité calibrée, la règle de Bayes à
coûts donnerait $1/(1+c) = 0{,}25$.

\textbf{Mesures.} PR-AUC, F1, précision, rappel, matrice de confusion, coût moyen ; résultats par
zone et par jour ; intervalle à 95\,\% par bootstrap des jours de test (500 tirages de jours entiers,
appariés entre modèles).

\section{Résultats}

\begin{table}[h]
\centering\small
\begin{tabular}{lrrrrrrr}
\toprule
 & \multicolumn{4}{c}{30 min} & \multicolumn{3}{c}{60 min} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Modèle & PR-AUC CV & PR-AUC & F1 & Coût & PR-AUC & F1 & Coût \\
\midrule
@@main_rows@@
\bottomrule
\end{tabular}
\caption{PR-AUC CV : moyenne des trois plis temporels (choix du modèle). Autres colonnes : test du
1\textsuperscript{er} au 8 octobre, F1 au seuil F1, coût moyen au seuil de coût ($c = @@c@@$). La persistance
donne un score binaire : sa PR-AUC est pénalisée par construction, comparer F1 et coût.}
\label{tab:main}
\end{table}

La validation croisée temporelle retient la \textbf{@@best@@} (PR-AUC CV @@best_cv@@ $\pm$
@@best_se@@) ; Extra-Trees et boosting sont à moins d'un écart-type, le bagging juste derrière. Sur
le test à 30 min (tableau~\ref{tab:main}), elle atteint un F1 de @@best_f1@@ contre @@pers_f1@@ pour
la persistance : gain apparié @@gain30@@, positif dans @@share_pos@@ des tirages. Au seuil de coût,
son coût moyen est @@best_cost@@ contre @@pers_cost@@, soit @@cut30@@ de moins. L'arbre élagué seul
bat déjà la persistance (gain @@tree_gain@@) ; LDA l'égale ; Bayes naïf et le $k$-PPV restent en
dessous en F1 ; AdaBoost reste loin des forêts. Le seuil de coût retenu pour la forêt,
@@rf_thr_cost@@, est proche de la valeur théorique 0,25. À 60 minutes, la persistance tombe à un F1
de @@pers60_f1@@ et le gain du meilleur modèle (@@best60@@) vaut @@gain60@@, coût réduit de @@cut60@@.

\begin{figure}[h]
\centering
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/pr_curves.png}
\caption{Courbes précision-rappel, test, 30 min.}
\end{subfigure}
\hfill
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{h30/tree_path.png}
\caption{Élagage CART : PR-AUC par pli temporel (moyenne $\pm$ écart-type), règle d'un écart-type.}
\label{fig:tree}
\end{subfigure}
\caption{Test et choix de l'élagage, 30 min.}
\end{figure}

\begin{table}[h]
\centering\small
\begin{tabular}{llrrrrr}
\toprule
Zone & Modèle & $n$ & Taux de base & TPR (IC 95\,\%) & FPR & VPP \\
\midrule
@@grp_rows@@
\bottomrule
\end{tabular}
\caption{Audit par zone, test à 30 min, seuil F1. Les 30 stations de banlieue couvrent 23 communes :
aucune commune isolée n'est interprétable.}
\label{tab:group}
\end{table}

\textbf{Par zone} (tableau~\ref{tab:group}), le gain sur la persistance existe dans les deux groupes.
Le taux de base diffère (@@prev_banlieue@@ en banlieue, @@prev_paris@@ à Paris) : comme au cours 6,
TPR, FPR et VPP ne peuvent pas être égalisés à la fois entre les deux zones.

\section{Ce que le protocole change}

\textbf{Découpage aléatoire.} La même forêt, évaluée sur 30\,\% des lignes tirées au hasard, annonce
une PR-AUC de @@rs30@@ contre @@ch30@@ sur le test chronologique. L'écart est faible à 30 minutes,
plus net à 60 (@@rs60@@ contre @@ch60@@), et toujours dans le sens attendu : des créneaux voisins de
15 minutes tombent des deux côtés. Rien ne garantissait qu'il soit faible ; seul le découpage
chronologique mesure ce qui vient après.

\textbf{Erreur hors-sac.} Le TP 4 règle $m$ (\texttt{max\_features}) par l'erreur out-of-bag. Ici,
la PR-AUC hors-sac vaut @@oob_list@@ ; la validation croisée temporelle donne @@rf_cv@@ pour la forêt
retenue. L'erreur hors-sac désigne le même $m$, mais surestime légèrement la performance (test :
@@rf_test@@) : une ligne hors-sac a ses voisines à 15 minutes dans l'échantillon bootstrap, la même
fuite que le découpage aléatoire. Elle peut guider $m$ ; elle ne remplace pas une estimation
chronologique.

\section{Erreurs et apport des variables}

\textbf{Changements d'état.} La persistance a par construction un F1 nul sur les lignes où l'état
change (@@share_change@@ du test à 30 min). Le meilleur modèle y obtient @@f1_changes@@ et anticipe
@@new_blocks@@ des blocages nouveaux : c'est là que se trouve l'essentiel de son apport. Les autres
erreurs sont des stations à un ou deux vélos dont l'état oscille d'un créneau à l'autre.

\textbf{Variables} (figure~\ref{fig:imp}, forêt du troisième pli). Par permutation, le nombre de
vélos courant, l'état courant et la moyenne glissante dominent, puis l'heure et le taux historique.
Les deux mesures divergent : le minimum glissant est @@min4_imp@@\textsuperscript{e} par impureté et
@@min4_perm@@\textsuperscript{e} par permutation, l'heure (sinus) @@hour_imp@@\textsuperscript{e} et @@hour_perm@@\textsuperscript{e}.
L'impureté avantage les variables continues, riches en découpes ; la permutation partage l'importance
entre variables d'état corrélées, qui se remplacent quand on les retire une à une. Sans le bloc
« état courant et passé récent », la PR-AUC du boosting sur la troisième semaine tombe de
@@abl_full@@ à @@abl_nostate@@. Ces importances décrivent le modèle, non des causes.

\begin{figure}[h]
\centering
\includegraphics[width=0.8\linewidth]{h30/importance.png}
\caption{Importance par impureté (calculée sur l'apprentissage, biaisée vers les variables continues)
et par permutation (baisse de PR-AUC sur la semaine de validation), forêt, 30 min.}
\label{fig:imp}
\end{figure}

\section{Limites}

\begin{itemize}
\item Six semaines de fin d'été et début d'automne ; le test couvre huit jours. Le modèle n'est pas
  valide pour l'hiver, des grèves ou des travaux.
\item La coupure de 28\,h et les instantanés incomplets retirent des lignes ; l'heure de mise à jour
  de la source retarde d'environ une heure, si bien que « l'état courant » est souvent déjà ancien.
\item Trois plis de validation seulement : l'écart-type de la PR-AUC CV est grossier.
\item Le rapport de coûts $c = @@c@@$ est un choix : un opérateur qui pèse autrement une station vide
  manquée et une fausse alerte obtient un autre seuil, sans changer le modèle.
\item L'intervalle de confiance repose sur huit jours de test : il reste large.
\end{itemize}

\section{Conclusion}

À 30 minutes, la persistance est une référence très forte : l'état ne change que dans
@@share_change@@ des cas. Toutes les familles du cours ont été comparées sous le même protocole
temporel. Les ensembles d'arbres la battent nettement mais modestement en F1, réduisent le coût
d'environ un sixième et classent bien mieux le risque, en anticipant une partie des blocages que la
persistance ne peut pas voir. L'arbre élagué, lisible, capte déjà une part de ce gain. L'écart grandit
à 60 minutes. Ces résultats sont datés de la période collectée.

\vspace{4pt}
{\small Données : Vélib' Métropole, disponibilité en temps réel, Paris Data, licence ODbL. Code et
commandes de reproduction : dépôt GitHub du projet.}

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

\begin{document}

\begin{frame}
\titlepage
\end{frame}

\begin{frame}{La question}
\begin{itemize}
\item \textbf{Cible} : moins de 2 vélos, ou station qui ne loue pas
\item \textbf{Horizon} : 30 min (60 min en complément)
\item \textbf{Population} : 80 stations, un modèle commun
\item \textbf{Références} : classe majoritaire, persistance
\end{itemize}
\vspace{8pt}
Cible : @@prev_refit@@ des lignes avant le test, @@prev_test@@ en test.
\end{frame}

\begin{frame}{Les données ne sont pas parfaites}
\begin{columns}[T]
\begin{column}{0.45\textwidth}
\begin{itemize}
\item @@snapshots@@ instantanés, 25 août -- 8 oct.
\item @@gaps@@ interruptions, dont une de @@gap_h@@\,h
\item @@incomplete@@ instantanés incomplets
\item @@cap_missing@@ capacités manquantes
\item @@not_renting@@ lignes hors location
\item Trous laissés vides, jamais interpolés
\end{itemize}
\end{column}
\begin{column}{0.55\textwidth}
\includegraphics[width=\linewidth]{target_by_hour.png}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Protocole}
\begin{itemize}
\item Grille de 15 min par station, heure de Paris ; variables du passé seulement
\item \textbf{Validation croisée temporelle} : 3 semaines (8--14, 15--22, 24--30 sept.), chacune
  prédite par un modèle ajusté sur tout ce qui précède ; embargo aux frontières
\item Taux historique et standardisation réajustés dans chaque pli
\item Modèle retenu réajusté sur tout l'avant-test, \textbf{test du 1\textsuperscript{er} au 8 oct. évalué une fois}
\item Seuils sur les prédictions hors pli : F1, et coût $c = c_{\mathrm{FN}}/c_{\mathrm{FP}} = @@c@@$
\end{itemize}
\end{frame}

\begin{frame}{Toutes les familles du cours}
\centering\small
\begin{tabular}{lrrrrr}
\toprule
Modèle & PR-AUC CV & F1 30 & Coût 30 & F1 60 & Coût 60 \\
\midrule
@@slide_rows@@
\bottomrule
\end{tabular}

\vspace{4pt}
{\scriptsize Coût moyen au seuil de coût. Classe majoritaire : coût @@maj_cost@@.}
\end{frame}

\begin{frame}{Un gain petit mais réel}
\begin{columns}[T]
\begin{column}{0.5\textwidth}
\includegraphics[width=\linewidth]{h30/f1_by_day.png}
\end{column}
\begin{column}{0.5\textwidth}
\begin{itemize}
\item Gain de F1 de la @@best@@ sur la persistance (bootstrap des jours) :
  \begin{itemize}
  \item 30 min : @@gain30@@
  \item 60 min : @@gain60@@
  \end{itemize}
\item Coût moyen : @@cut30@@ de moins à 30 min
\item L'état ne change que dans @@share_change@@ des cas
\item @@new_blocks@@ des blocages nouveaux anticipés
\end{itemize}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Élagage : règle d'un écart-type}
\begin{columns}[T]
\begin{column}{0.55\textwidth}
\includegraphics[width=\linewidth]{h30/tree_path.png}
\end{column}
\begin{column}{0.45\textwidth}
\begin{itemize}
\item $R_\alpha(T) = R(T) + \alpha |T|$
\item $\alpha$ retenu : @@tree_alpha@@
\item Arbre lisible, F1 @@tree_f1@@ : bat déjà la persistance
\end{itemize}
\end{column}
\end{columns}
\end{frame}

\begin{frame}{Ce que le protocole change}
\centering
\begin{tabular}{lr}
\toprule
Forêt, 30 min & PR-AUC \\
\midrule
hors-sac (OOB), $m = 0{,}5$ & @@oob05@@ \\
lignes tirées au hasard & @@rs30@@ \\
validation croisée temporelle & @@rf_cv@@ \\
test chronologique & @@ch30@@ \\
\bottomrule
\end{tabular}

\vspace{10pt}
OOB et tirage aléatoire laissent des créneaux voisins de 15 min des deux côtés : optimistes.
À 60 min : @@rs60@@ au hasard contre @@ch60@@ en chronologique.
\end{frame}

\begin{frame}{Importance : deux mesures, deux réponses}
\centering
\includegraphics[height=0.62\textheight]{h30/importance.png}

\small Impureté biaisée vers les variables continues ; permutation partagée entre variables
corrélées. Associations, pas des causes.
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
\vspace{10pt}
\Large
À 30 minutes, la persistance est une référence très forte.

\vspace{8pt}
Les forêts la battent de peu en F1, réduisent le coût d'environ un sixième, et l'écart grandit à
60 minutes.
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
