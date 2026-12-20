#set document(title: "Vélib' sous tension — départ impossible", author: "Sokheng Din")
#set page(paper: "a4", margin: (x: 2cm, y: 1.8cm), numbering: "1")
#set text(lang: "fr", size: 10.5pt, font: "New Computer Modern")
#show raw: set text(size: 0.92em)
#set par(justify: true, leading: 0.6em)
#set heading(numbering: "1.")
#show heading: set block(above: 1em, below: 0.6em)
#show figure.caption: set text(size: 9pt)

#let au   = json("../results/audit.json")
#let s30  = json("../results/h30/summary.json")
#let s60  = json("../results/h60/summary.json")
#let grp  = csv("../results/h30/by_group.csv", row-type: dictionary)
#let tun  = csv("../results/h30/tuning.csv", row-type: dictionary)

#let fr = (majority: "classe majoritaire", persistence: "persistance", naive_bayes: "Bayes naïf",
  lda: "LDA", knn: "k-PPV", tree: "arbre élagué", bagging: "bagging", random_forest: "forêt aléatoire",
  extra_trees: "Extra-Trees", adaboost: "AdaBoost", boosting: "gradient boosting")
#let nm(n) = fr.at(n, default: n)
#let f(x, d: 3) = str(calc.round(float(x), digits: d))
#let pct(x, d: 1) = str(calc.round(100 * float(x), digits: d)) + " %"
#let ci(v) = "[" + f(v.at(0)) + " ; " + f(v.at(1)) + "]"

#align(center)[
  #text(16pt, weight: "bold")[Vélib' sous tension : prévoir un départ impossible] \
  #v(2pt)
  Sokheng Din — M2 Machine Learning — question A — décembre 2026
]

= Question

*Cible.* Une station est en _départ impossible_ au créneau $t$ si elle a moins de deux vélos
disponibles ou si elle ne loue pas (`is_renting = 0`) : dans les deux cas un usager ne peut pas partir.
*Horizon.* 30 minutes (deux pas de collecte), et 60 minutes en complément.
*Population.* Les 80 stations, avec un modèle commun.
*Références.* La classe majoritaire (jamais bloquée) et la persistance : l'état dans 30 minutes égale
l'état courant.

On prédit un état observé du service sur la période collectée, pas la demande des usagers.

= Données et audit

Le fichier figé (md5 `02ab1e3f…5dc7`, vérifié par le code) contient #au.rows lignes,
#au.stations stations (#au.paris_stations à Paris, 30 en banlieue sur #au.communes_banlieue communes)
et #au.snapshots instantanés du 25 août au 8 octobre 2026. Les problèmes repérés, puis leur traitement :

#figure(
  table(
    columns: (auto, auto, 1fr), stroke: 0.4pt, inset: 4pt, align: (left, right, left),
    table.header[*Constat*][*Nombre*][*Traitement*],
    [Interruptions > 20 min], [#au.gaps_over_20min], [la plus longue : #au.longest_gap_hours h (23–24 sept.) ; créneaux laissés vides, jamais interpolés],
    [Instantanés incomplets], [#au.incomplete_snapshots], [stations absentes laissées vides],
    [Doublons station × instant], [#au.duplicate_rows], [—],
    [Capacité manquante], [#au.capacity_missing_rows], [capacité constante par station : reprise de la station elle-même],
    [Vélos + bornettes > capacité], [#au.bikes_plus_docks_gt_cap], [conservé ; la cible ne dépend que des vélos],
    [Vélos + bornettes < capacité], [#au.bikes_plus_docks_lt_cap], [normal : bornettes hors service],
    [Lignes hors location], [#au.not_renting_rows (#au.not_renting_stations stations)], [comptées comme départ impossible],
    [Retard de la source], [médiane #au.source_lag_median_min min], [variable `staleness`],
  ),
  caption: [Audit de la collecte (comptes sur le fichier brut).],
)

Les instantanés sont ramenés sur une grille de 15 minutes par station (arrondi de l'heure de collecte,
dernier relevé gardé). Les heures sont converties en heure de Paris (UTC+2) avant tout calcul
calendaire. La cible concerne #pct(s30.prevalence.refit) des lignes avant le test et
#pct(s30.prevalence.test) en test. Elle varie fortement selon l'heure et la zone
(@fig-hour) : en semaine, la banlieue se vide de 9 h à 19 h, Paris est plus chargé la nuit.

#figure(image("../results/target_by_hour.png", width: 62%), caption: [Part des stations bloquées par heure locale.]) <fig-hour>

= Protocole

#let fo = s30.folds
*Découpage chronologique* (heure de Paris), aucun mélange aléatoire. Le test couvre le 1#super[er]
au 8 octobre (#s30.rows.test lignes) et n'est évalué qu'une fois. Les réglages sont choisis par
*validation croisée temporelle à origine glissante* : trois semaines de validation (8–14 sept.,
15–22 sept., 24–30 sept.), chacune prédite par un modèle ajusté sur tout ce qui la précède. Une
ligne dont la cible tombe au-delà d'une frontière est retirée (embargo). Le modèle retenu est
ensuite réajusté sur toute la période avant le test (#s30.rows.refit lignes).

*Variables*, toutes calculées par station avec le passé seulement : état courant (vélos mécaniques et
électriques, bornettes, taux de remplissage, cible courante), retards à 15, 30, 60 et 120 min,
variations, moyenne et minimum glissants sur une heure, état un jour avant le créneau cible, heure
locale (sinus, cosinus), jour, week-end, jour férié, fin des vacances d'été, Paris ou banlieue,
coordonnées, retard de mise à jour de la source, remplissage et part de stations bloquées chez les cinq
voisines les plus proches au même instant. Un taux historique de blocage par station × heure ×
week-end est réestimé dans chaque pli sur sa seule partie apprentissage.

*Modèles*, toutes les familles du cours : paramétriques (Bayes naïf gaussien, LDA), non
paramétrique ($k$-PPV, $k in {25, 51, 101}$, vote pondéré, dix variables standardisées contre le fléau
de la dimension), CART élagué par coût-complexité, et la suite du TP 4 : bagging, forêt aléatoire,
Extra-Trees, AdaBoost, gradient boosting. Imputation et standardisation sont dans une chaîne
`Pipeline`, ajustée dans chaque pli. Grilles fixées avant tout résultat, critère : PR-AUC moyenne
sur les trois plis. Pour l'arbre, la règle d'un écart-type retient le $alpha$ le plus grand dont la
PR-AUC reste à moins d'un écart-type du meilleur (@fig-tree).

*Seuil.* Le seuil est un paramètre de décision, pas du modèle. Deux règles, réglées sur les
prédictions hors pli des trois semaines : le F1 maximal, et le coût moyen minimal avec
$c = c_"FN" slash c_"FP" = #s30.cost_ratio$ (une station vide non annoncée laisse un usager sans
vélo ; une fausse alerte coûte une vérification). Pour une probabilité calibrée, la règle de Bayes à
coûts donnerait $1 slash (1 + c) = 0,25$.

*Mesures.* PR-AUC, F1, précision, rappel, matrice de confusion, coût moyen ; résultats par zone et
par jour ; intervalle à 95 % par bootstrap des jours de test (500 tirages de jours entiers, appariés
entre modèles).

= Résultats

#let names = ("majority", "persistence", "naive_bayes", "lda", "knn", "tree", "bagging",
              "random_forest", "extra_trees", "adaboost", "boosting")
#let cvv(s, n) = if n in s.chosen { f(s.chosen.at(n).cv_pr_auc) } else { "—" }
#let row(n) = {
  let a = s30.test.at(n)
  let b = s60.test.at(n)
  (nm(n), cvv(s30, n), f(a.pr_auc), f(a.f1), f(a.mean_cost_at_cost_threshold),
   f(b.pr_auc), f(b.f1), f(b.mean_cost_at_cost_threshold))
}

#figure(
  table(
    columns: 8, stroke: 0.4pt, inset: 3.5pt, align: (left,) + (right,) * 7,
    table.header(
      [], table.cell(colspan: 4, align: center)[*30 min*], table.cell(colspan: 3, align: center)[*60 min*],
      [*Modèle*], [PR-AUC CV], [PR-AUC], [F1], [Coût], [PR-AUC], [F1], [Coût],
    ),
    ..names.map(row).flatten(),
  ),
  caption: [PR-AUC CV : moyenne des trois plis temporels (choix du modèle). Autres colonnes : test du
  1#super[er] au 8 octobre, F1 au seuil F1, coût moyen au seuil de coût ($c = #s30.cost_ratio$). La
  persistance donne un score binaire : sa PR-AUC est pénalisée par construction, comparer F1 et coût.],
) <tab-main>

#let best = s30.best_cv
#let bt   = s30.test.at(best)
#let ps   = s30.test.persistence
#let d30  = s30.dispersion
#let d60  = s60.dispersion

#let cut(s) = 1 - float(s.test.at(s.best_cv).mean_cost_at_cost_threshold) / float(s.test.persistence.mean_cost_at_cost_threshold)
La validation croisée temporelle retient la *#nm(best)* (PR-AUC CV
#f(s30.chosen.at(best).cv_pr_auc) ± #f(s30.chosen.at(best).cv_se)) ; Extra-Trees et boosting sont à
moins d'un écart-type, le bagging juste derrière. Sur le test à 30 min (@tab-main), elle atteint un F1
de #f(bt.f1) contre #f(ps.f1) pour la persistance : gain apparié #ci(d30.at(best).f1_gain_vs_persistence),
positif dans #pct(d30.at(best).share_gain_positive, d: 0) des tirages. Au seuil de coût, son coût
moyen est #f(bt.mean_cost_at_cost_threshold) contre #f(ps.mean_cost_at_cost_threshold), soit
#pct(cut(s30), d: 0) de moins. L'arbre élagué seul bat déjà la persistance (gain
#ci(d30.tree.f1_gain_vs_persistence)) ; LDA l'égale ; Bayes naïf et le $k$-PPV restent en dessous en
F1 ; AdaBoost reste loin des forêts. Le seuil de coût retenu pour la forêt,
#f(s30.chosen.random_forest.thr_cost), est proche de la valeur théorique 0,25.
À 60 minutes, la persistance tombe à un F1 de #f(s60.test.persistence.f1) et le gain du meilleur
modèle (#nm(s60.best_cv)) vaut #ci(d60.at(s60.best_cv).f1_gain_vs_persistence), coût
réduit de #pct(cut(s60), d: 0).

#grid(columns: 2, gutter: 8pt,
  figure(image("../results/h30/pr_curves.png"), caption: [Courbes précision-rappel, test, 30 min.]),
  [#figure(image("../results/h30/tree_path.png"), caption: [Élagage CART : PR-AUC par pli temporel
  (moyenne ± écart-type) et choix par la règle d'un écart-type.]) <fig-tree>],
)

#let g(m, z) = grp.find(r => r.model == m and r.group == z)
#let gr(m, z) = {
  let r = g(m, z)
  (z, nm(m), r.n, pct(r.prevalence), f(r.tpr) + " ± " + f(1.96 * float(r.tpr_se), d: 3),
   f(r.fpr), f(r.precision))
}
#figure(
  table(columns: 7, stroke: 0.4pt, inset: 3.5pt, align: (left, left) + (right,) * 5,
    table.header[*Zone*][*Modèle*][$n$][*Taux de base*][*TPR (IC 95 %)*][*FPR*][*VPP*],
    ..("Paris", "banlieue").map(z => ("persistence", "random_forest").map(m => gr(m, z))).flatten(),
  ),
  caption: [Audit par zone, test à 30 min, seuil F1. Les 30 stations de banlieue couvrent 23
  communes : aucune commune isolée n'est interprétable.],
) <tab-group>

*Par zone* (@tab-group), le gain sur la persistance existe dans les deux groupes. Le taux de base
diffère (#pct(g("persistence", "banlieue").prevalence) en banlieue, #pct(g("persistence", "Paris").prevalence)
à Paris) : comme au cours 6, TPR, FPR et VPP ne peuvent pas être égalisés à la fois entre les deux
zones.

= Ce que le protocole change

#let rs = s30.random_split
#let oo = s30.oob
*Découpage aléatoire.* La même forêt, évaluée sur 30 % des lignes tirées au hasard, annonce une
PR-AUC de #f(rs.random_split_pr_auc) contre #f(rs.chrono_test_pr_auc) sur le test chronologique.
L'écart est faible à 30 minutes, plus net à 60 (#f(s60.random_split.random_split_pr_auc) contre
#f(s60.random_split.chrono_test_pr_auc)), et toujours dans le sens attendu : des créneaux voisins de
15 minutes tombent des deux côtés. Rien ne garantissait qu'il soit faible ; seul le découpage chronologique mesure ce qui vient après.

*Erreur hors-sac.* Le TP 4 règle $m$ (`max_features`) par l'erreur out-of-bag. Ici, la PR-AUC hors-sac
vaut #oo.map(o => o.max_features + " : " + f(o.oob_pr_auc)).join(", ") ; la validation croisée
temporelle donne #f(s30.chosen.random_forest.cv_pr_auc) pour la forêt retenue.
L'erreur hors-sac désigne le même $m$, mais surestime légèrement la performance (test : #f(s30.test.random_forest.pr_auc)) : une ligne hors-sac a ses
voisines à 15 minutes dans l'échantillon bootstrap, la même fuite que le découpage aléatoire. Elle
peut guider $m$ ; elle ne remplace pas une estimation chronologique.

= Erreurs et apport des variables

*Changements d'état.* La persistance a par construction un F1 nul sur les lignes où l'état change
(#pct(s30.changes.share_changing_state) du test à 30 min). Le meilleur modèle y obtient
#f(s30.changes.best_f1_on_changes) et anticipe #pct(s30.changes.best_recall_new_blocks, d: 0) des
blocages nouveaux : c'est là que se trouve l'essentiel de son apport. Les autres erreurs sont des
stations à un ou deux vélos dont l'état oscille d'un créneau à l'autre.

*Variables* (@fig-imp, forêt du troisième pli). Par permutation, le nombre de vélos courant, l'état courant et la moyenne glissante dominent, puis
l'heure et le taux historique. Les deux mesures divergent : le minimum glissant est 4#super[e] par
impureté et 8#super[e] par permutation, l'heure (sinus) 9#super[e] et 5#super[e]. L'impureté avantage
les variables continues, riches en découpes ; la permutation partage l'importance entre variables
d'état corrélées, qui se remplacent quand on les retire une à une. Sans le bloc « état courant et passé
récent », la PR-AUC du boosting sur la troisième semaine tombe de #f(s30.ablation.fold3_full_pr_auc)
à #f(s30.ablation.fold3_no_state_pr_auc). Ces importances décrivent le modèle, non des causes.

#figure(image("../results/h30/importance.png", width: 80%), caption: [Importance par impureté
(calculée sur l'apprentissage, biaisée vers les variables continues) et par permutation (baisse de
PR-AUC sur la semaine de validation), forêt, 30 min.]) <fig-imp>

= Limites

- Six semaines de fin d'été et début d'automne ; le test couvre huit jours. Le modèle n'est pas
  valide pour l'hiver, des grèves ou des travaux.
- La coupure de 28 h et les instantanés incomplets retirent des lignes ; l'heure de mise à jour de la
  source retarde d'environ une heure, si bien que « l'état courant » est souvent déjà ancien.
- Trois plis de validation seulement : l'écart-type de la PR-AUC CV est grossier.
- Le rapport de coûts $c = #s30.cost_ratio$ est un choix : un opérateur qui pèse autrement une station
  vide manquée et une fausse alerte obtient un autre seuil, sans changer le modèle.
- L'intervalle de confiance repose sur huit jours de test : il reste large.

= Conclusion

À 30 minutes, la persistance est une référence très forte : l'état ne change que dans
#pct(s30.changes.share_changing_state) des cas. Toutes les familles du cours ont été comparées sous le
même protocole temporel. Les ensembles d'arbres la battent nettement mais modestement en F1, réduisent
le coût d'environ un sixième et classent bien mieux le risque, en anticipant une partie des blocages
que la persistance ne peut pas voir. L'arbre élagué, lisible, capte déjà une part de ce gain. L'écart
grandit à 60 minutes. Ces résultats sont datés de la période collectée.

#v(4pt)
#text(9pt)[Données : Vélib' Métropole, disponibilité en temps réel, Paris Data, licence ODbL. Code et
commandes de reproduction : dépôt GitHub du projet.]
