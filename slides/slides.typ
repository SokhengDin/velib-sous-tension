#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.6cm, y: 1.2cm),
          footer: context align(right, text(9pt, fill: gray)[#counter(page).display()]))
#set text(lang: "fr", size: 18pt)
#set list(spacing: 0.7em)
#show heading: set text(size: 24pt, fill: rgb("#1d4e89"))

#let s30 = json("../results/h30/summary.json")
#let s60 = json("../results/h60/summary.json")
#let au  = json("../results/audit.json")
#let f(x) = str(calc.round(float(x), digits: 2))
#let f3(x) = str(calc.round(float(x), digits: 3))
#let pct(x) = str(calc.round(100 * float(x), digits: 1)) + " %"
#let slide(title, body) = { pagebreak(weak: true); heading(title); v(6pt); body }

#align(center + horizon)[
  #text(30pt, weight: "bold", fill: rgb("#1d4e89"))[Vélib' sous tension] \
  #v(4pt)
  #text(20pt)[Prévoir un départ impossible, 30 minutes à l'avance] \
  #v(10pt)
  #text(14pt, fill: gray)[M2 Machine Learning — question A — décembre 2026]
]

#slide("La question")[
  - *Cible* : moins de 2 vélos, ou station qui ne loue pas
  - *Horizon* : 30 min (60 min en complément)
  - *Population* : 80 stations, un modèle commun
  - *Références* : classe majoritaire, persistance
  #v(10pt)
  Cible : #pct(s30.prevalence.train) des lignes en apprentissage, #pct(s30.prevalence.test) en test.
]

#slide("Les données ne sont pas parfaites")[
  #grid(columns: (1fr, 1.1fr), gutter: 16pt,
    [
      - #au.snapshots instantanés, 25 août → 8 oct.
      - #au.gaps_over_20min interruptions, dont une de #au.longest_gap_hours h
      - #au.incomplete_snapshots instantanés incomplets
      - #au.capacity_missing_rows capacités manquantes
      - #au.not_renting_rows lignes hors location
      - Trous laissés vides, jamais interpolés
    ],
    image("../results/target_by_hour.png"),
  )
]

#slide("Protocole")[
  - Grille de 15 min par station, heure de Paris
  - *Apprentissage* 25 août – 22 sept. · *validation* 24 – 30 sept. · *test* 1#super[er] – 8 oct.
  - Embargo à chaque frontière, aucun mélange aléatoire
  - Variables du passé seulement, par station : état, retards, minimum glissant, calendrier,
    5 voisines, taux historique (appris sur l'apprentissage)
  - Réglages et seuil choisis en validation ; test évalué une fois
  - Seuil par les coûts : $c = c_"FN" slash c_"FP" = #s30.cost_ratio$
]

#let rs = s30.random_split
#slide("Pourquoi pas un découpage aléatoire")[
  #table(columns: 3, stroke: 0.4pt, inset: 8pt, align: (left, center, center),
    table.header([*Forêt, 30 min*], [*PR-AUC*], [*F1*]),
    [lignes tirées au hasard], f(rs.random_split_pr_auc), f(rs.random_split_f1),
    [test chronologique], f(rs.chrono_test_pr_auc), f(rs.chrono_test_f1),
  )
  #v(8pt)
  Écart faible ici, mais dans le sens attendu : des créneaux voisins de 15 min tombent des deux côtés. Seul le test chronologique mesure l'avenir.
]

#let r(s, n) = s.test.at(n)
#slide("Résultats sur le test")[
  #table(columns: 5, stroke: 0.4pt, inset: 6pt, align: (left,) + (center,) * 4,
    table.header([*Modèle*], [*F1 30 min*], [*PR-AUC 30*], [*F1 60 min*], [*PR-AUC 60*]),
    ..("majority", "persistence", "naive_bayes", "lda", "knn", "tree", "random_forest", "boosting").map(n => (
      n.replace("_", " "), f(r(s30, n).f1), f(r(s30, n).pr_auc), f(r(s60, n).f1), f(r(s60, n).pr_auc),
    )).flatten(),
  )
  #text(13pt, fill: gray)[PR-AUC de la persistance pénalisée (score binaire) : comparer le F1.]
]

#slide("Un gain petit mais réel")[
  #grid(columns: (1fr, 1fr), gutter: 16pt,
    image("../results/h30/f1_by_day.png"),
    [
      - Gain de F1 de la forêt sur la persistance (bootstrap des jours) :
        - 30 min : #f3(s30.dispersion.random_forest.f1_gain_vs_persistence.at(0)) à
          #f3(s30.dispersion.random_forest.f1_gain_vs_persistence.at(1))
        - 60 min : #f3(s60.dispersion.random_forest.f1_gain_vs_persistence.at(0)) à
          #f3(s60.dispersion.random_forest.f1_gain_vs_persistence.at(1))
      - L'état ne change que dans #pct(s30.changes.share_changing_state) des cas à 30 min
      - Coût moyen ($c = #s30.cost_ratio$) : persistance #f3(s30.test.persistence.mean_cost_at_cost_threshold),
        forêt #f3(s30.test.random_forest.mean_cost_at_cost_threshold)
    ],
  )
]

#slide("Où le modèle apporte")[
  #grid(columns: (1fr, 1fr), gutter: 16pt,
    [
      - Persistance : F1 nul sur les changements d'état
      - Boosting : #pct(s30.changes.boosting_recall_new_blocks) des blocages nouveaux anticipés
      - Sans état courant ni passé récent : PR-AUC validation #f(s30.ablation.boosting_without_current_state_pr_auc_val)
      - Associations, pas des causes
    ],
    image("../results/h30/importance.png"),
  )
]

#slide("Limites")[
  - Six semaines de fin d'été, huit jours de test
  - Source mise à jour avec environ une heure de retard
  - Rapport de coûts choisi par nous, pas par l'opérateur
  - Le modèle prédit un état du service, pas la demande
]

#slide("Conclusion")[
  #v(20pt)
  #text(22pt)[
    À 30 minutes, la persistance est une référence très forte. \
    Une forêt aléatoire la bat de peu en F1, nettement en classement du risque,
    et l'écart grandit à 60 minutes.
  ]
]
