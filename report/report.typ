#set document(title: "Vélib' sous tension — départ impossible", author: "Sokheng Din")
#set page(paper: "a4", margin: (x: 1.9cm, y: 1.7cm), numbering: "1")
#set text(lang: "fr", size: 10pt, font: "New Computer Modern")
#show raw: set text(size: 0.92em)
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.")
#show heading: set block(above: 0.9em, below: 0.55em)
#show figure.caption: set text(size: 8.5pt)
#set figure(gap: 0.4em)

#let au   = json("../results/audit.json")
#let ds   = json("../results/descriptive.json")
#let s30  = json("../results/h30/summary.json")
#let s60  = json("../results/h60/summary.json")
#let grp  = csv("../results/h30/by_group.csv", row-type: dictionary)
#let sel  = csv("../results/feature_selection.csv", row-type: dictionary)

#let fr = (majority: "classe majoritaire", persistence: "persistance", naive_bayes: "Bayes naïf",
  lda: "LDA", knn: "k-PPV", tree: "arbre élagué", bagging: "bagging", random_forest: "forêt aléatoire",
  extra_trees: "Extra-Trees", adaboost: "AdaBoost", boosting: "gradient boosting")
#let nm(n) = fr.at(n, default: n)
#let f(x, d: 3) = str(calc.round(float(x), digits: d))
#let pct(x, d: 1) = str(calc.round(100 * float(x), digits: d)) + " %"
#let ci(v) = "[" + f(v.at(0)) + " ; " + f(v.at(1)) + "]"
#let fig(path, cap, w: 100%) = figure(image("../results/" + path, width: w), caption: cap)

#let best = s30.best_cv
#let bt   = s30.test.at(best)
#let ps   = s30.test.persistence
#let d30  = s30.dispersion
#let d60  = s60.dispersion
#let cut(s) = 1 - float(s.test.at(s.best_cv).mean_cost_at_cost_threshold) / float(s.test.persistence.mean_cost_at_cost_threshold)

#align(center)[
  #text(16pt, weight: "bold")[Vélib' sous tension : prévoir un départ impossible] \
  #v(2pt)
  Sokheng Din — M2 Machine Learning — question A — décembre 2026
]

= Question

*Cible.* Une station est en _départ impossible_ au créneau $t$ si elle a moins de deux vélos
disponibles ou si elle ne loue pas (`is_renting = 0`). *Horizon.* 30 minutes (deux pas de collecte),
60 minutes en complément. *Population.* Les 80 stations, un modèle commun. *Références.* La classe
majoritaire (jamais bloquée) et la persistance (l'état futur égale l'état courant). On prédit un état
observé du service sur la période collectée, pas la demande des usagers.

= Données

Le fichier figé (md5 `02ab1e3f…5dc7`, vérifié par le code) contient #au.rows lignes, #au.stations
stations (#au.paris_stations à Paris, 30 en banlieue sur #au.communes_banlieue communes) et
#au.snapshots instantanés du 25 août au 8 octobre 2026.

#figure(
  table(
    columns: (auto, auto, 1fr), stroke: 0.4pt, inset: 3.2pt, align: (left, right, left),
    table.header[*Constat*][*Nombre*][*Traitement*],
    [Interruptions > 20 min], [#au.gaps_over_20min], [la plus longue : #au.longest_gap_hours h (23–24 sept.) ; créneaux laissés vides, jamais interpolés],
    [Instantanés incomplets], [#au.incomplete_snapshots], [stations absentes laissées vides],
    [Doublons station × instant], [#au.duplicate_rows], [—],
    [Capacité manquante], [#au.capacity_missing_rows], [capacité constante par station : reprise de la station],
    [Vélos + bornettes ≠ capacité], [#au.bikes_plus_docks_gt_cap (>) / #au.bikes_plus_docks_lt_cap (<)], [conservé : bornettes hors service ; la cible ne dépend que des vélos],
    [Lignes hors location], [#au.not_renting_rows (#au.not_renting_stations stations)], [comptées comme départ impossible],
    [Retard de la source], [médiane #au.source_lag_median_min min], [variable `staleness`],
  ),
  caption: [Audit de la collecte (comptes sur le fichier brut).],
)

Les instantanés sont ramenés sur une grille de 15 minutes par station et les heures converties en
heure de Paris (UTC+2). La cible concerne #pct(s30.prevalence.refit) des lignes avant le test et
#pct(s30.prevalence.test) en test. Elle dépend de l'heure, du jour et de la zone (@fig-week) : en
semaine, la banlieue se vide en journée, Paris est plus chargé la nuit et le vendredi matin. Elle
dépend surtout de la station (@fig-desc) : la médiane des stations est bloquée #pct(ds.rate_median_station)
du temps, la plus touchée #pct(ds.rate_max_station) ; #ds.stations_over_25pct stations dépassent 25 %.

#fig("weekly_heatmap.png", [Part des stations bloquées par jour et heure locale.], w: 86%) <fig-week>

#grid(columns: (0.8fr, 1.2fr), gutter: 6pt,
  [#fig("station_map.png", [Part du temps bloquée par station.]) <fig-desc>],
  fig("episode_length.png", [Durée des épisodes bloqués (créneaux consécutifs).]),
)

Sur #ds.episodes épisodes bloqués, #pct(ds.share_one_slot, d: 0) ne durent qu'un créneau (le seuil de
deux vélos oscille), mais #pct(ds.time_in_episodes_over_2h, d: 0) du temps bloqué appartient à des
épisodes de plus de deux heures : c'est ce qui rend la persistance si forte à 30 minutes.

= Protocole

*Découpage chronologique*, aucun mélange aléatoire. Le test couvre le 1#super[er] au 8 octobre
(#s30.rows.test lignes) et n'est évalué qu'une fois. Les choix sont faits par *validation croisée
temporelle à origine glissante* : trois semaines (8–14, 15–22, 24–30 sept.), chacune prédite par un
modèle ajusté sur tout ce qui la précède, avec embargo aux frontières. Le modèle retenu est réajusté
sur toute la période avant le test (#s30.rows.refit lignes).

*Variables*, calculées par station avec le passé seulement : état courant (vélos mécaniques et
électriques, bornettes, remplissage, cible courante), retards à 15, 30, 60 et 120 min, variations,
moyenne et minimum glissants sur une heure, état un jour avant le créneau cible, heure locale (sinus,
cosinus), jour, week-end, férié, fin des vacances, Paris ou banlieue, coordonnées, retard de la source,
remplissage et part bloquée chez les cinq voisines au même instant.

#let sr(step) = sel.find(r => r.step.starts-with(step))
*Sélection de variables*, par la même validation croisée (boosting, test jamais utilisé) : un groupe
n'est gardé que s'il gagne plus de 0,001 de PR-AUC. Un taux historique station × heure, estimé sur
les lignes mêmes de l'apprentissage, *fuit* : il retient l'état de chaque ligne. Le retirer fait passer
la PR-AUC CV de #f(sr("base (").cv_pr_auc) à #f(sr("base sans").cv_pr_auc) (sur le test, qui n'était pas
touché par la fuite, l'effet est faible) ; sa version hors semaine
(#f(sr("base, taux").cv_pr_auc)) n'apporte rien de plus. La version station × jour × heure, à quatre
observations par case, s'effondre (#f(sr("+ taux").cv_pr_auc)). Aucun des cinq groupes ajoutés
(mémoire de 4 h, âge de l'état, vélos la veille et la semaine précédente, tendance des voisines) ne
dépasse le seuil : plus de variables n'est pas mieux.

*Modèles*, toutes les familles du cours : Bayes naïf gaussien, LDA, $k$-PPV ($k in {25, 51, 101}$,
dix variables standardisées), CART élagué par coût-complexité avec la règle d'un écart-type, puis la
suite du TP 4 : bagging, forêt aléatoire, Extra-Trees, AdaBoost, gradient boosting. Imputation et
standardisation sont dans une chaîne `Pipeline` ajustée dans chaque pli ; grilles fixées avant tout
résultat ; critère : PR-AUC moyenne des trois plis.

*Seuil.* Paramètre de décision, pas du modèle. Deux règles, réglées sur les prédictions hors pli : F1
maximal, et coût moyen minimal avec $c = c_"FN" slash c_"FP" = #s30.cost_ratio$ (une station vide non
annoncée laisse un usager sans vélo, une fausse alerte coûte une vérification). La règle de Bayes à
coûts donnerait $1 slash (1 + c) = 0,25$ pour une probabilité calibrée. *Mesures.* PR-AUC, F1, coût
moyen, matrice de confusion, par zone, par jour et par heure ; intervalle à 95 % par bootstrap des
jours de test (500 tirages, appariés entre modèles).

= Résultats

#let names = ("majority", "persistence", "naive_bayes", "lda", "knn", "tree", "bagging",
              "random_forest", "extra_trees", "adaboost", "boosting")
#let cvv(s, n) = if n in s.chosen { f(s.chosen.at(n).cv_pr_auc) } else { "—" }
#let row(n) = {
  let a = s30.test.at(n)
  let b = s60.test.at(n)
  (nm(n), cvv(s30, n), f(a.pr_auc), f(a.f1), f(a.mean_cost_at_cost_threshold),
   cvv(s60, n), f(b.pr_auc), f(b.f1), f(b.mean_cost_at_cost_threshold))
}
#figure(
  table(
    columns: 9, stroke: 0.4pt, inset: 3pt, align: (left,) + (right,) * 8,
    table.header(
      [], table.cell(colspan: 4, align: center)[*30 min*], table.cell(colspan: 4, align: center)[*60 min*],
      [*Modèle*], [CV], [PR-AUC], [F1], [Coût], [CV], [PR-AUC], [F1], [Coût],
    ),
    ..names.map(row).flatten(),
  ),
  caption: [CV : PR-AUC moyenne des trois plis temporels. Autres colonnes : test du 1#super[er] au
  8 octobre ; F1 au seuil F1 ; coût moyen au seuil de coût ($c = #s30.cost_ratio$). La persistance
  donne un score binaire : sa PR-AUC est pénalisée par construction, comparer F1 et coût.],
) <tab-main>

Le modèle retenu par la validation croisée est le *#nm(best)* (PR-AUC CV #f(s30.chosen.at(best).cv_pr_auc) ±
#f(s30.chosen.at(best).cv_se)). Sur le test à 30 min, il atteint un F1 de #f(bt.f1) contre #f(ps.f1)
pour la persistance : gain apparié #ci(d30.at(best).f1_gain_vs_persistence), positif dans
#pct(d30.at(best).share_gain_positive, d: 0) des tirages. Son coût moyen est #f(bt.mean_cost_at_cost_threshold)
contre #f(ps.mean_cost_at_cost_threshold), soit #pct(cut(s30), d: 0) de moins. À 60 min, la persistance
tombe à un F1 de #f(s60.test.persistence.f1) ; le meilleur modèle (#nm(s60.best_cv)) gagne
#ci(d60.at(s60.best_cv).f1_gain_vs_persistence) et réduit le coût de #pct(cut(s60), d: 0)
(@fig-compare, @fig-gain).

#fig("model_compare.png", [F1 et coût moyen sur le test, par modèle et horizon ; pointillés : persistance.]) <fig-compare>

#grid(columns: 2, gutter: 6pt,
  [#fig("gain_ci.png", [Gain de F1 sur la persistance, IC 95 % (bootstrap des jours).]) <fig-gain>],
  fig("cv_folds.png", [PR-AUC de chaque semaine de validation : la troisième est la plus facile pour tous.]),
)

#grid(columns: 2, gutter: 6pt,
  fig("h30/pr_curves.png", [Précision-rappel, test, 30 min.]),
  [#fig("h30/cost_threshold.png", [Coût moyen selon le seuil : courbe plate autour du seuil retenu,
  proche de $1 slash (1 + c)$ (pointillé).]) <fig-cost>],
)

Le seuil de coût retenu (#f(s30.chosen.at(best).thr_cost)) est proche de 0,25 et la courbe de coût
est plate autour (@fig-cost) : le choix du seuil est robuste. Le modèle est bien calibré sur le test (slides), ce qui explique cet accord avec la règle de Bayes à
coûts.

#let g(m, z) = grp.find(r => r.model == m and r.group == z)
#let gr(m, z) = {
  let r = g(m, z)
  (z, nm(m), r.n, pct(r.prevalence), f(r.tpr) + " ± " + f(1.96 * float(r.tpr_se), d: 3), f(r.fpr), f(r.precision))
}
#figure(
  table(columns: 7, stroke: 0.4pt, inset: 3pt, align: (left, left) + (right,) * 5,
    table.header[*Zone*][*Modèle*][$n$][*Taux de base*][*TPR (IC 95 %)*][*FPR*][*VPP*],
    ..("Paris", "banlieue").map(z => ("persistence", best).map(m => gr(m, z))).flatten(),
  ),
  caption: [Audit par zone, test à 30 min, seuil F1. Taux de base différents : TPR, FPR et VPP ne
  peuvent pas être égalisés à la fois (cours 6).],
) <tab-group>

*Par zone* (@tab-group), le modèle gagne du rappel dans les deux groupes, au prix de quelques fausses
alertes de plus ; la précision reste proche de celle de la persistance.

= Ce que le protocole change

#let rs3 = s30.random_split
#let rs6 = s60.random_split
#grid(columns: (1fr, 1fr), gutter: 8pt,
  fig("protocol_bars.png", [La même forêt, quatre estimations de sa PR-AUC.]),
  fig("h30/tree_path.png", [Élagage CART : PR-AUC par pli (moyenne ± écart-type), règle d'un écart-type.]),
)

Le tirage aléatoire de 30 % des lignes annonce #f(rs3.random_split_pr_auc) à 30 min et
#f(rs6.random_split_pr_auc) à 60 min, contre #f(rs3.chrono_test_pr_auc) et #f(rs6.chrono_test_pr_auc)
sur le test chronologique. L'erreur hors-sac, que le TP 4 utilise pour régler $m$, est aussi optimiste :
une ligne hors-sac a ses voisines à 15 minutes dans l'échantillon bootstrap. Elle désigne le même $m$
que la validation croisée à 30 min, pas à 60 min (1,0 contre 0,5) ; elle ne remplace pas une estimation
chronologique. La validation croisée
temporelle, elle, est proche du test.

= Erreurs et apport des variables

#grid(columns: 2, gutter: 6pt,
  fig("h30/errors_by_hour.png", [Faux négatifs et faux positifs par heure, test, 30 min.]),
  fig("h30/station_gain.png", [Gain de F1 sur la persistance par station (stations à au moins 5 blocages).]),
)

*Changements d'état.* La persistance a par construction un F1 nul sur les lignes où l'état change
(#pct(s30.changes.share_changing_state) du test). Le meilleur modèle y obtient
#f(s30.changes.best_f1_on_changes) et anticipe #pct(s30.changes.best_recall_new_blocks, d: 0) des
blocages nouveaux : l'essentiel de son apport. Les erreurs restantes se concentrent en journée (8 h–20 h),
quand les stations changent le plus, et sur des stations à un ou deux vélos dont l'état oscille.

#fig("h30/importance.png", [Importance par impureté (apprentissage, biaisée vers les variables continues)
et par permutation (baisse de PR-AUC sur la semaine de validation), forêt du troisième pli.], w: 64%) <fig-imp>

*Variables* (@fig-imp). L'état courant, le nombre de vélos et la moyenne glissante dominent ; l'heure
vient ensuite. Impureté et permutation ne classent pas les variables de la même façon : la première
avantage les variables continues, la seconde partage l'importance entre variables d'état corrélées.
Sans le bloc « état courant et passé récent », la PR-AUC du boosting sur la troisième semaine tombe de
#f(s30.ablation.fold3_full_pr_auc) à #f(s30.ablation.fold3_no_state_pr_auc). Ces importances décrivent
le modèle, non des causes.

= Limites et conclusion

Six semaines de fin d'été, huit jours de test et trois plis de validation : les intervalles restent
larges et le modèle n'est pas valide pour l'hiver, des grèves ou des travaux. La source retarde
d'environ une heure, si bien que « l'état courant » est souvent déjà ancien. Le rapport de coûts
$c = #s30.cost_ratio$ est notre choix, pas celui de l'opérateur ; un autre $c$ change le seuil, pas le
modèle.

À 30 minutes, la persistance est une référence très forte, parce que la plupart du temps bloqué tient
dans de longs épisodes. Sous un protocole temporel strict, les ensembles d'arbres la battent nettement
mais modestement en F1, réduisent le coût d'environ un sixième et anticipent une partie des blocages
qu'elle ne peut pas voir ; l'écart grandit à 60 minutes. Le protocole compte plus que le modèle : une variable
qui fuyait faussait la validation, et les modèles les plus riches ne se séparent que de quelques millièmes. Ces résultats sont datés de
la période collectée.


#text(8.5pt)[Données : Vélib' Métropole, disponibilité en temps réel, Paris Data, licence ODbL. Code et
reproduction : github.com/SokhengDin/velib-sous-tension.]
