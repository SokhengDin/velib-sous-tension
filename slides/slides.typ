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
#let ds  = json("../results/descriptive.json")
#let sel = csv("../results/feature_selection.csv", row-type: dictionary)
#let fr = (majority: "classe majoritaire", persistence: "persistance", naive_bayes: "Bayes naïf",
  lda: "LDA", knn: "k-PPV", tree: "arbre élagué", bagging: "bagging", random_forest: "forêt aléatoire",
  extra_trees: "Extra-Trees", adaboost: "AdaBoost", boosting: "gradient boosting")
#let nm(n) = fr.at(n, default: n)
#let f(x) = str(calc.round(float(x), digits: 2))
#let f3(x) = str(calc.round(float(x), digits: 3))
#let pct(x, d: 1) = str(calc.round(100 * float(x), digits: d)) + " %"
#let slide(title, body) = { pagebreak(weak: true); heading(title); body }
#let img(p, ..a) = image("../results/" + p, ..a)
#set table(fill: (_, y) => if y == 0 { grey })
#show table.cell.where(y: 0): set text(fill: red)
#let best = s30.best_cv
#let cut(s) = 1 - float(s.test.at(s.best_cv).mean_cost_at_cost_threshold) / float(s.test.persistence.mean_cost_at_cost_threshold)
#let note(body) = text(13pt, fill: rgb("#444"), body)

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
  - *Population* : 80 stations (50 Paris, 30 banlieue), un modèle commun
  - *Références* : classe majoritaire, persistance (l'état futur = l'état courant)
  #v(10pt)
  Cible : #pct(s30.prevalence.refit) des lignes avant le test, #pct(s30.prevalence.test) en test.
]

#slide("Les données ne sont pas parfaites")[
  #grid(columns: (0.9fr, 1.1fr), gutter: 16pt,
    [
      - #au.snapshots instantanés, 25 août → 8 oct.
      - #au.gaps_over_20min interruptions, dont une de #au.longest_gap_hours h
      - #au.incomplete_snapshots instantanés incomplets
      - #au.capacity_missing_rows capacités manquantes
      - #au.not_renting_rows lignes hors location
      - Trous laissés vides, jamais interpolés
      - Heures UTC → heure de Paris
    ],
    img("target_by_hour.png"),
  )
]

#slide("Quand les stations se vident")[
  #align(center, img("weekly_heatmap.png", height: 7.6cm))
  #note[Banlieue vide en journée de semaine ; Paris chargé la nuit et le vendredi matin.]
]

#slide("Où, et combien de temps")[
  #grid(columns: (1fr, 1.25fr), gutter: 12pt,
    img("station_map.png", height: 7.8cm),
    [
      #img("episode_length.png")
      #note[#pct(ds.share_one_slot, d: 0) des épisodes durent 15 min, mais #pct(ds.time_in_episodes_over_2h, d: 0)
      du temps bloqué est dans des épisodes de plus de 2 h : la persistance est forte.]
    ],
  )
]

#slide("Protocole")[
  - Variables du passé seulement, calculées par station
  - *Validation croisée temporelle* : 3 semaines (8–14, 15–22, 24–30 sept.), chacune prédite par
    un modèle ajusté sur tout ce qui précède ; embargo aux frontières
  - Imputation et standardisation réajustées dans chaque pli (`Pipeline`)
  - Modèle retenu réajusté sur tout l'avant-test, *test du 1#super[er] au 8 oct. évalué une fois*
  - Seuils sur les prédictions hors pli : F1, et coût $c = c_"FN" slash c_"FP" = #s30.cost_ratio$
]

#slide("Sélection des variables : une fuite trouvée")[
  #set text(13pt)
  #table(columns: 2, stroke: 0.4pt, inset: (x: 8pt, y: 4pt), align: (left, center),
    table.header([*Variante (boosting, validation croisée)*], [*PR-AUC CV*]),
    ..sel.map(r => (r.step.replace(" x ", " × "), f3(r.cv_pr_auc))).flatten(),
  )
  #note[Le taux station × heure, estimé sur les lignes mêmes, retient l'état de chaque ligne. Aucun groupe
  ajouté ne gagne plus de 0,001.]
]

#let r(s, n) = s.test.at(n)
#slide("Toutes les familles du cours")[
  #set text(13pt)
  #table(columns: 7, stroke: 0.4pt, inset: (x: 7pt, y: 3.4pt), align: (left,) + (center,) * 6,
    table.header([*Modèle*], [*CV 30*], [*F1 30*], [*Coût 30*], [*CV 60*], [*F1 60*], [*Coût 60*]),
    ..("persistence", "naive_bayes", "lda", "knn", "tree", "bagging", "random_forest", "extra_trees",
       "adaboost", "boosting").map(n => (
      nm(n),
      if n in s30.chosen { f3(s30.chosen.at(n).cv_pr_auc) } else { "—" },
      f3(r(s30, n).f1), f3(r(s30, n).mean_cost_at_cost_threshold),
      if n in s60.chosen { f3(s60.chosen.at(n).cv_pr_auc) } else { "—" },
      f3(r(s60, n).f1), f3(r(s60, n).mean_cost_at_cost_threshold),
    )).flatten(),
  )
]

#slide("Comparaison sur le test")[
  #align(center, img("model_compare.png", height: 8cm))
]

#slide("Un gain petit mais réel")[
  #grid(columns: (1fr, 1fr), gutter: 12pt,
    img("gain_ci.png"),
    img("cv_folds.png"),
  )
  #note[#nm(best) : F1 #f3(r(s30, best).f1) contre #f3(r(s30, "persistence").f1), coût −#pct(cut(s30), d: 0) à 30 min,
  −#pct(cut(s60), d: 0) à 60 min.]
]

#slide("Classer le risque, choisir le seuil")[
  #grid(columns: (1fr, 1.1fr), gutter: 12pt,
    img("h30/pr_curves.png", height: 7.8cm),
    img("h30/cost_threshold.png"),
  )
]

#slide("Probabilités et erreurs")[
  #grid(columns: (0.9fr, 1.2fr), gutter: 12pt,
    img("h30/calibration.png", height: 7.8cm),
    img("h30/confusion.png"),
  )
]

#slide("Quand le modèle se trompe")[
  #grid(columns: (1fr, 1fr), gutter: 12pt,
    img("h30/errors_by_hour.png"),
    img("h30/f1_by_day.png"),
  )
  #note[Persistance : F1 nul sur les #pct(s30.changes.share_changing_state) de lignes qui changent d'état ;
  le modèle anticipe #pct(s30.changes.best_recall_new_blocks, d: 0) des blocages nouveaux.]
]

#slide("Par station et par zone")[
  #grid(columns: (0.85fr, 1.15fr), gutter: 12pt,
    img("h30/station_gain.png", height: 7.8cm),
    [
      #img("group_audit.png")
      #note[Taux de base différents : TPR, FPR et VPP ne s'égalisent pas à la fois (cours 6).]
    ],
  )
]

#slide("Élagage : règle d'un écart-type")[
  #grid(columns: (1.3fr, 0.8fr), gutter: 16pt,
    img("h30/tree_path.png"),
    [
      - $R_alpha (T) = R(T) + alpha |T|$
      - $alpha$ retenu : #s30.chosen.tree.params.ccp_alpha
      - Arbre lisible, F1 #f3(r(s30, "tree").f1) : bat déjà la persistance
    ],
  )
]

#slide("Ce que le protocole change")[
  #grid(columns: (1.2fr, 0.9fr), gutter: 16pt,
    img("protocol_bars.png"),
    [
      - OOB et tirage aléatoire : créneaux voisins de 15 min des deux côtés
      - Optimistes, surtout à 60 min
      - La validation croisée temporelle suit le test
    ],
  )
]

#slide("Importance : deux mesures, deux réponses")[
  #align(center, img("h30/importance.png", height: 7.8cm))
  #note[Impureté biaisée vers les variables continues ; permutation partagée entre variables corrélées.]
]

#slide("Limites")[
  - Six semaines de fin d'été, huit jours de test, trois plis de validation
  - Source mise à jour avec environ une heure de retard
  - Rapport de coûts choisi par nous, pas par l'opérateur
  - Le modèle prédit un état du service, pas la demande
]

#slide("Conclusion")[
  #v(10pt)
  #text(20pt)[
    - La persistance est une référence très forte : le temps bloqué tient dans de longs épisodes.
    - Les ensembles d'arbres la battent de peu en F1 et réduisent le coût d'environ un sixième ; l'écart grandit à 60 min.
    - Le protocole compte plus que le modèle : une variable qui fuyait faussait la validation.
  ]
]
