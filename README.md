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
uv sync                      # Python 3.12, versions figées dans uv.lock
uv run python -m velib.run   # audit, figures, expériences 30 et 60 min -> results/
uv run python -m velib.compile   # rapport et slides PDF
```

## Protocole

Découpage chronologique en heure de Paris : apprentissage 25 août – 22 sept., validation
24 – 30 sept., test 1er – 8 oct. Les lignes dont la cible tombe dans l'ensemble suivant sont
retirées. Réglages et seuils choisis sur la validation ; le test n'est évalué qu'une fois.

## Structure

| Fichier | Rôle |
|---|---|
| `velib/data.py` | téléchargement, md5, audit, grille de 15 min |
| `velib/features.py` | cible et variables (passé seulement, par station) |
| `velib/experiment.py` | découpage, références, modèles, mesures, figures |
| `velib/run.py` | point d'entrée |
| `report/`, `slides/` | rapport et présentation (Typst) |

## Licence

Code sous licence MIT. Données Vélib' sous ODbL.
