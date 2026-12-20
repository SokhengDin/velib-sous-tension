// Beamer look: Madrid layout, beaver (red) colours
#let red    = rgb("#8b1a1a")
#let red2   = rgb("#b03a3a")
#let grey   = rgb("#ece4e4")
#let short  = [Vélib' sous tension]

#set text(lang: "fr", size: 17pt, font: ("Latin Modern Sans", "New Computer Modern Sans", "DejaVu Sans"))
#set list(spacing: 0.65em, marker: (text(fill: red)[▶], text(fill: red)[•]))
#show math.equation: set text(font: "New Computer Modern Math")

#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.3cm, top: 2.1cm, bottom: 1.2cm),
  footer-descent: 0pt,
  footer: context {
    set text(9pt, fill: white)
    let n   = counter(page).get().first()
    let tot = counter(page).final().first()
    move(dx: -1.3cm, block(width: 25.4cm, height: 0.55cm, grid(columns: (1fr, 1fr, 1fr),
      block(fill: red, width: 100%, height: 100%, inset: (x: 8pt), align(center + horizon)[Sokheng Din]),
      block(fill: red2, width: 100%, height: 100%, inset: (x: 8pt), align(center + horizon)[#short]),
      block(fill: grey, width: 100%, height: 100%, inset: (x: 8pt),
            align(right + horizon, text(fill: red)[décembre 2026 #h(1.2em) #n / #tot])),
    )))
  })

#show heading: it => place(top + left, dx: -1.3cm, dy: -2.1cm,
  block(width: 25.4cm, height: 1.5cm, fill: grey, inset: (x: 1.3cm),
        align(left + horizon, text(22pt, fill: red, weight: "bold", it.body))))

#let s30 = json("../results/h30/summary.json")
#let s60 = json("../results/h60/summary.json")
#let au  = json("../results/audit.json")
#let fr = (majority: "classe majoritaire", persistence: "persistance", naive_bayes: "Bayes naïf",
  lda: "LDA", knn: "k-PPV", tree: "arbre élagué", bagging: "bagging", random_forest: "forêt aléatoire",
  extra_trees: "Extra-Trees", adaboost: "AdaBoost", boosting: "gradient boosting")
#let nm(n) = fr.at(n, default: n)
#let f(x) = str(calc.round(float(x), digits: 2))
#let f3(x) = str(calc.round(float(x), digits: 3))
#let pct(x) = str(calc.round(100 * float(x), digits: 1)) + " %"
#let slide(title, body) = { pagebreak(weak: true); heading(title); body }
#set table(fill: (_, y) => if y == 0 { grey })
#show table.cell.where(y: 0): set text(fill: red)
#let best = s30.best_cv

#align(center + horizon)[
  #block(fill: red, radius: 6pt, inset: (x: 28pt, y: 16pt), width: 82%)[
    #text(28pt, fill: white, weight: "bold")[Vélib' sous tension] \
    #v(2pt)
    #text(17pt, fill: white)[Prévoir un départ impossible, 30 minutes à l'avance]
  ]
  #v(14pt)
  #text(17pt)[Sokheng Din] \
  #v(4pt)
  #text(13pt, fill: rgb("#555"))[M2 Machine Learning — question A — Université d'Évry] \
  #text(13pt, fill: rgb("#555"))[décembre 2026]
]

#slide("La question")[
  - *Cible* : moins de 2 vélos, ou station qui ne loue pas
  - *Horizon* : 30 min (60 min en complément)
  - *Population* : 80 stations, un modèle commun
  - *Références* : classe majoritaire, persistance
  #v(10pt)
  Cible : #pct(s30.prevalence.refit) des lignes avant le test, #pct(s30.prevalence.test) en test.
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
  - Grille de 15 min par station, heure de Paris ; variables du passé seulement
  - *Validation croisée temporelle* : 3 semaines (8–14, 15–22, 24–30 sept.), chacune prédite par
    un modèle ajusté sur tout ce qui précède ; embargo aux frontières
  - Taux historique et standardisation réajustés dans chaque pli
  - Modèle retenu réajusté sur tout l'avant-test, *test du 1#super[er] au 8 oct. évalué une fois*
  - Seuils sur les prédictions hors pli : F1, et coût $c = c_"FN" slash c_"FP" = #s30.cost_ratio$
]

#let r(s, n) = s.test.at(n)
#slide("Toutes les familles du cours")[
  #set text(14pt)
  #table(columns: 6, stroke: 0.4pt, inset: (x: 8pt, y: 3.6pt), align: (left,) + (center,) * 5,
    table.header([*Modèle*], [*PR-AUC CV*], [*F1 30*], [*Coût 30*], [*F1 60*], [*Coût 60*]),
    ..("persistence", "naive_bayes", "lda", "knn", "tree", "bagging", "random_forest", "extra_trees",
       "adaboost", "boosting").map(n => (
      nm(n),
      if n in s30.chosen { f3(s30.chosen.at(n).cv_pr_auc) } else { "—" },
      f3(r(s30, n).f1), f3(r(s30, n).mean_cost_at_cost_threshold),
      f3(r(s60, n).f1), f3(r(s60, n).mean_cost_at_cost_threshold),
    )).flatten(),
  )
  #text(12pt, fill: gray)[Coût moyen au seuil de coût. Majorité : coût #f3(r(s30, "majority").mean_cost_at_cost_threshold).]
]

#slide("Un gain petit mais réel")[
  #grid(columns: (1fr, 1fr), gutter: 16pt,
    image("../results/h30/f1_by_day.png"),
    [
      - Gain de F1 de la #nm(best) sur la persistance (bootstrap des jours) :
        - 30 min : #f3(s30.dispersion.at(best).f1_gain_vs_persistence.at(0)) à
          #f3(s30.dispersion.at(best).f1_gain_vs_persistence.at(1))
        - 60 min : #f3(s60.dispersion.at(s60.best_cv).f1_gain_vs_persistence.at(0)) à
          #f3(s60.dispersion.at(s60.best_cv).f1_gain_vs_persistence.at(1))
      - L'état ne change que dans #pct(s30.changes.share_changing_state) des cas à 30 min
      - #pct(s30.changes.best_recall_new_blocks) des blocages nouveaux anticipés
    ],
  )
]

#slide("Élagage : règle d'un écart-type")[
  #grid(columns: (1.2fr, 1fr), gutter: 16pt,
    image("../results/h30/tree_path.png"),
    [
      - $R_alpha (T) = R(T) + alpha |T|$
      - $alpha$ retenu : #s30.chosen.tree.params.ccp_alpha
      - Arbre lisible, F1 #f3(r(s30, "tree").f1) : bat déjà la persistance
    ],
  )
]

#let rs = s30.random_split
#let oo = s30.oob
#slide("Ce que le protocole change")[
  #table(columns: 2, stroke: 0.4pt, inset: 8pt, align: (left, center),
    table.header([*Forêt, 30 min*], [*PR-AUC*]),
    [hors-sac (OOB), m = 0,5], f3(oo.find(o => o.max_features == "0.5").oob_pr_auc),
    [lignes tirées au hasard], f3(rs.random_split_pr_auc),
    [validation croisée temporelle], f3(s30.chosen.random_forest.cv_pr_auc),
    [test chronologique], f3(rs.chrono_test_pr_auc),
  )
  #v(6pt)
  OOB et tirage aléatoire laissent des créneaux voisins de 15 min des deux côtés : optimistes.
]

#slide("Importance : deux mesures, deux réponses")[
  #align(center, image("../results/h30/importance.png", height: 7.6cm))
  #text(14pt)[Impureté biaisée vers les variables continues ; permutation partagée entre variables corrélées.
  Associations, pas des causes.]
]

#slide("Limites")[
  - Six semaines de fin d'été, huit jours de test, trois plis de validation
  - Source mise à jour avec environ une heure de retard
  - Rapport de coûts choisi par nous, pas par l'opérateur
  - Le modèle prédit un état du service, pas la demande
]

#slide("Conclusion")[
  #v(20pt)
  #text(22pt)[
    À 30 minutes, la persistance est une référence très forte. \
    Les forêts la battent de peu en F1, réduisent le coût d'environ un sixième,
    et l'écart grandit à 60 minutes.
  ]
]
