# Vélib' sous tension — départ impossible

Question A : prévoir, 30 minutes à l'avance (et 60 en complément), si une station Vélib' sera en
situation de départ impossible. Modèle commun aux 80 stations.

## Cible

`y(t) = 1` si, au créneau de 15 min `t + h`, la station a **moins de deux vélos disponibles**
(`bikes_available < 2`) **ou ne loue pas** (`is_renting == 0`). Un créneau non collecté n'a pas de
cible : la ligne est retirée, jamais interpolée. Définition : `velib/features.py::blocked`.

## Données

- Fichier : <https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz> (non versionné)
- md5 : `02ab1e3fdac10579e4ce93d1540a5dc7`
- Source : Vélib' Métropole, disponibilité en temps réel, [Paris Data](https://opendata.paris.fr/explore/dataset/velib-disponibilite-en-temps-reel/),
  licence [ODbL](https://opendatacommons.org/licenses/odbl/). Collecte figée le 8 octobre 2026 (C. Ambroise).

Le script télécharge le fichier dans `data/` s'il manque et vérifie son empreinte.
Vérification manuelle : `md5sum data/velib-2026-10-08.csv.gz`.

## Reproduction

```bash
uv sync                                  # Python 3.12, versions figées dans uv.lock
uv run python -m velib.select_features   # sélection des variables par validation croisée -> results/
uv run python -m velib.run               # audit, expériences 30 et 60 min -> results/
uv run python -m velib.plots             # figures -> results/
```

Le rapport (`report/report.pdf`) et les slides (`slides/slides.pdf`) reprennent ces résultats.

## Protocole

Découpage chronologique en heure de Paris, aucun mélange aléatoire.

- Réglages : validation croisée temporelle à origine glissante sur trois semaines (8–14, 15–22,
  24–30 sept.), chaque semaine prédite par un modèle ajusté sur tout ce qui la précède, embargo aux
  frontières.
- Variables choisies par la même validation croisée : un taux historique station × heure, estimé sur
  les lignes mêmes de l'apprentissage, fuyait et a été retiré (`results/feature_selection.csv`).
- Seuils (F1 et coût, `c = 3`) choisis sur les prédictions hors pli.
- Modèle retenu réajusté sur toute la période avant le test, puis test du 1er au 8 oct. évalué une fois.

Modèles : Bayes naïf, LDA, k-PPV, CART élagué (règle d'un écart-type), bagging, forêt aléatoire,
Extra-Trees, AdaBoost, gradient boosting ; références : classe majoritaire et persistance.

## Structure

| Fichier | Rôle |
|---|---|
| `velib/data.py` | téléchargement, md5, audit, grille de 15 min |
| `velib/features.py` | cible et variables (passé seulement, par station) |
| `velib/select_features.py` | sélection des variables par validation croisée temporelle |
| `velib/experiment.py` | découpage, références, modèles, mesures, prédictions |
| `velib/run.py` | point d'entrée des expériences |
| `velib/plots.py` | toutes les figures |
| `results/` | résultats, prédictions et figures |
| `report/report.pdf`, `slides/slides.pdf` | rapport et présentation |

## Licence

Code sous licence MIT. Données Vélib' sous ODbL.
