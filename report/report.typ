#set document(title: "Vélib' sous tension — départ impossible")
#set page(paper: "a4", margin: (x: 2cm, y: 1.8cm), numbering: "1")
#set text(lang: "fr", size: 10.5pt)
#set par(justify: true, leading: 0.6em)
#set heading(numbering: "1.")
#show heading: set block(above: 1em, below: 0.6em)
#show figure.caption: set text(size: 9pt)

#let au   = json("../results/audit.json")
#let s30  = json("../results/h30/summary.json")
#let s60  = json("../results/h60/summary.json")
#let grp  = csv("../results/h30/by_group.csv", row-type: dictionary)
#let tun  = csv("../results/h30/tuning.csv", row-type: dictionary)

#let f(x, d: 3) = str(calc.round(float(x), digits: d))
#let pct(x, d: 1) = str(calc.round(100 * float(x), digits: d)) + " %"
#let ci(v) = "[" + f(v.at(0)) + " ; " + f(v.at(1)) + "]"

#align(center)[
  #text(16pt, weight: "bold")[Vélib' sous tension : prévoir un départ impossible] \
  #v(2pt)
  Projet M2 Machine Learning — question A — décembre 2026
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
calendaire. La cible concerne #pct(s30.prevalence.train) des lignes d'apprentissage et
#pct(s30.prevalence.test) en test. Elle varie fortement selon l'heure et la zone
(@fig-hour) : en semaine, la banlieue se vide de 9 h à 19 h, Paris est plus chargé la nuit.

#figure(image("../results/target_by_hour.png", width: 62%), caption: [Part des stations bloquées par heure locale.]) <fig-hour>

= Protocole

*Découpage chronologique* (heure de Paris) : apprentissage du 25 août au 22 septembre
(#s30.rows.train lignes), validation du 24 au 30 septembre (#s30.rows.val), test du 1#super[er] au
8 octobre (#s30.rows.test). La coupure de 28 h sépare naturellement apprentissage et validation. Une
ligne dont la cible tombe dans l'ensemble suivant est retirée (embargo). Aucun mélange aléatoire.

*Variables*, toutes calculées par station avec le passé seulement : état courant (vélos mécaniques et
électriques, bornettes, taux de remplissage, cible courante), retards à 15, 30, 60 et 120 min,
variations, moyenne et minimum glissants sur une heure, état un jour avant le créneau cible, heure
locale (sinus, cosinus), jour, week-end, jour férié, fin des vacances d'été, Paris ou banlieue,
coordonnées, retard de mise à jour de la source, remplissage et part de stations bloquées chez les cinq
voisines les plus proches au même instant, et un taux historique de blocage par station × heure ×
week-end estimé sur l'apprentissage seul.

*Modèles*, trois familles du cours : paramétriques (Bayes naïf gaussien, LDA), non paramétrique
($k$-PPV, $k in {25, 51, 101}$, vote pondéré, dix variables standardisées pour limiter le fléau de la
dimension), arbres (CART élagué par coût-complexité, $alpha$ sur une grille) et ensembles (forêt
aléatoire, boosting `HistGradientBoosting`). Imputation et standardisation sont ajustées sur
l'apprentissage dans une chaîne `Pipeline`. Les hyperparamètres (grilles fixées avant tout résultat)
sont choisis par aire sous la courbe précision-rappel (PR-AUC) en validation. Le test n'est évalué
qu'une seule fois, après ces choix.

*Seuil.* Le seuil est un paramètre de décision, pas du modèle. Deux règles, réglées en validation :
le F1 maximal, et le coût moyen minimal avec $c = c_"FN" slash c_"FP" = #s30.cost_ratio$ (une station
vide non annoncée laisse un usager sans vélo ; une fausse alerte coûte une vérification). Pour une
probabilité calibrée, la règle de Bayes à coûts donnerait le seuil $1 slash (1 + c) = 0,25$.

*Mesures.* PR-AUC, F1, précision, rappel, matrice de confusion ; résultats par zone et par jour ;
intervalle à 95 % par bootstrap des jours de test (500 tirages de jours entiers, appariés entre modèles).

= Résultats

#let row(s, n) = {
  let r = s.test.at(n)
  (n.replace("_", " "), f(r.pr_auc), f(r.f1), f(r.precision), f(r.recall))
}
#let names = ("majority", "persistence", "naive_bayes", "lda", "knn", "tree", "random_forest", "boosting")

#figure(
  table(
    columns: 9, stroke: 0.4pt, inset: 3.5pt, align: (left,) + (right,) * 8,
    table.header(
      [], table.cell(colspan: 4, align: center)[*30 min*], table.cell(colspan: 4, align: center)[*60 min*],
      [*Modèle*], [PR-AUC], [F1], [Préc.], [Rappel], [PR-AUC], [F1], [Préc.], [Rappel],
    ),
    ..names.map(n => row(s30, n) + row(s60, n).slice(1)).flatten(),
  ),
  caption: [Test (1#super[er]–8 octobre). La persistance donne un score binaire : sa PR-AUC est
  pénalisée par construction, la comparaison juste est le F1 au seuil choisi.],
) <tab-main>

#let rf30 = s30.test.random_forest
#let ps30 = s30.test.persistence
#let d30  = s30.dispersion
#let d60  = s60.dispersion

À 30 minutes (@tab-main), la forêt aléatoire atteint un F1 de #f(rf30.f1) contre #f(ps30.f1) pour la
persistance. Le gain apparié vaut #ci(d30.random_forest.f1_gain_vs_persistence) (positif dans
#pct(d30.random_forest.share_gain_positive, d: 0) des tirages) : réel mais petit, car l'état change
rarement en 30 minutes (#pct(s30.changes.share_changing_state) des lignes de test). À 60 minutes,
la persistance se dégrade (F1 #f(s60.test.persistence.f1)) et l'écart grandit
(#ci(d60.random_forest.f1_gain_vs_persistence)). La forêt et le boosting sont indiscernables ;
LDA égale la persistance en F1, Bayes naïf et le $k$-PPV restent en dessous, l'arbre élagué seul la
dépasse déjà (F1 #f(s30.test.tree.f1)).
Le gain se maintient chaque jour de test (@fig-day) ; le dimanche 4 octobre est le plus difficile pour tous les modèles.

Matrice de confusion de la forêt à 30 min (test) : #rf30.tp vrais positifs, #rf30.fp faux positifs,
#rf30.fn faux négatifs, #rf30.tn vrais négatifs ; la persistance commet #ps30.fn faux négatifs et
#ps30.fp faux positifs.

#grid(columns: 2, gutter: 8pt,
  figure(image("../results/h30/pr_curves.png"), caption: [Courbes précision-rappel, 30 min.]),
  [#figure(image("../results/h30/f1_by_day.png"), caption: [F1 par jour de test, boosting et persistance.]) <fig-day>],
)

*Coût* ($c = #s30.cost_ratio$, seuil réglé en validation, coût moyen par station et par créneau) :
#for n in ("majority", "persistence", "random_forest", "boosting") [
  #n.replace("_", " ") #f(s30.test.at(n).mean_cost_at_cost_threshold) (30 min),
  #f(s60.test.at(n).mean_cost_at_cost_threshold) (60 min) ;
]
seuil retenu pour la forêt à 30 min : #f(s30.test.random_forest.cost_threshold), proche de la valeur
théorique 0,25.

#let g(m, z) = grp.find(r => r.model == m and r.group == z)
#let gr(m, z) = {
  let r = g(m, z)
  (z, m.replace("_", " "), r.n, pct(r.prevalence), f(r.tpr) + " ± " + f(1.96 * float(r.tpr_se), d: 3),
   f(r.fpr), f(r.precision))
}
#figure(
  table(columns: 7, stroke: 0.4pt, inset: 3.5pt, align: (left, left) + (right,) * 5,
    table.header[*Zone*][*Modèle*][$n$][*Taux de base*][*TPR (IC 95 %)*][*FPR*][*VPP*],
    ..("Paris", "banlieue").map(z => ("persistence", "random_forest").map(m => gr(m, z))).flatten(),
  ),
  caption: [Audit par zone, test à 30 min, seuil F1. Effectifs publiés : les 30 stations de banlieue
  couvrent 23 communes, aucune commune isolée n'est interprétable.],
) <tab-group>

*Par zone* (@tab-group), le gain sur la persistance existe dans les deux groupes. Le taux de base
diffère (#pct(g("persistence", "banlieue").prevalence) en banlieue, #pct(g("persistence", "Paris").prevalence)
à Paris) : comme pour l'équité au cours 6, on ne peut pas égaliser à la fois TPR, FPR et VPP entre
les deux zones.

#let rs = s30.random_split
*Découpage aléatoire.* La même forêt, évaluée sur un tirage aléatoire de 30 % des lignes, annonce une
PR-AUC de #f(rs.random_split_pr_auc) et un F1 de #f(rs.random_split_f1), contre #f(rs.chrono_test_pr_auc)
et #f(rs.chrono_test_f1) sur le test chronologique. L'écart est ici faible (feuilles d'au moins 50
lignes, peu de mémorisation), mais il va dans le sens attendu : des créneaux voisins de 15 minutes se
retrouvent des deux côtés. Rien ne garantissait qu'il soit faible ; seul le découpage chronologique
mesure ce qui vient après.

= Erreurs et apport des variables

*Changements d'état.* La persistance a par construction un F1 nul sur les lignes où l'état change.
Le boosting y obtient #f(s30.changes.boosting_f1_on_changes) et anticipe
#pct(s30.changes.boosting_recall_new_blocks, d: 0) des blocages nouveaux à 30 min : c'est là que
se trouve l'essentiel de l'apport du modèle. Les autres erreurs sont des stations à la limite (un ou deux vélos)
dont l'état oscille d'un créneau à l'autre.

*Variables* (@fig-imp). Le minimum glissant sur une heure domine (importance partagée avec les
variables d'état corrélées : retirées ensemble, elles coûtent bien plus que chacune seule), suivi du taux historique par heure,
de la moyenne glissante et du nombre de vélos courant. Sans le bloc « état courant et passé
récent », la PR-AUC de validation tombe de #f(calc.max(..tun.filter(r => r.model == "boosting").map(r => float(r.val_pr_auc)))) à
#f(s30.ablation.boosting_without_current_state_pr_auc_val) : le calendrier et la station seuls
expliquent une part du risque mais pas l'état précis. Ces importances décrivent le modèle, non des
causes : un minimum faible accompagne un blocage, il ne le provoque pas.

#figure(image("../results/h30/importance.png", width: 58%), caption: [Baisse de PR-AUC en validation par permutation (boosting, 30 min).]) <fig-imp>

= Limites

- Six semaines de fin d'été et début d'automne ; le test couvre huit jours. Le modèle n'est pas
  valide pour l'hiver, des grèves ou des travaux.
- La coupure de 28 h et les instantanés incomplets retirent des lignes ; l'heure de mise à jour de la
  source retarde d'environ une heure, si bien que « l'état courant » est souvent déjà ancien.
- Les quatre stations hors location sont rares ; leur cible est fiable mais peu représentée.
- Le rapport de coûts $c = #s30.cost_ratio$ est un choix : un opérateur qui pèse autrement une station
  vide manquée et une fausse alerte obtient un autre seuil, sans changer le modèle.
- L'intervalle de confiance repose sur huit jours de test : il reste large.

= Conclusion

Prévoir un départ impossible à 30 minutes est surtout une affaire de persistance : l'état courant
suffit dans plus de 93 % des cas. Une forêt aléatoire construite sur l'état récent, le calendrier et le
voisinage améliore modestement mais nettement le F1 et classe bien mieux le risque (PR-AUC), en
détectant une partie des blocages à venir que la persistance ne peut pas voir. L'apport croît avec
l'horizon. Un modèle simple, évalué sur des jours jamais vus, suffit ; la performance reste datée de
la période collectée.

#v(4pt)
#text(9pt)[Données : Vélib' Métropole, disponibilité en temps réel, Paris Data, licence ODbL. Code et
commandes de reproduction : dépôt GitHub du projet.]
