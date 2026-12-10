<p align="center">
  <a href="https://youtu.be/pwCp96ZiOHc" target="_blank">
    <img src="https://img.youtube.com/vi/pwCp96ZiOHc/hqdefault.jpg"
         alt="Miniature vidéo YouTube OTTO"
         width="240">
  </a>
  <br>
  <a href="https://youtu.be/pwCp96ZiOHc">▶ Regarder la vidéo de présentation</a>
</p>

# OTTO – Multi-Objective Recommender System

Projet réalisé dans le cadre du module **Web Mining & LLMs**, encadré par **Pr. El Habib Nfaoui**, à la Faculté des Sciences Dhar El Mahraz (FSDM), Université Sidi Mohamed Ben Abdellah.

## Présentation du projet

Ce projet participe à la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

L'objectif est de prédire, pour chaque session utilisateur, les 20 produits les plus susceptibles de générer trois types d'interactions :

- `clicks` : clics sur les produits.
- `carts` : ajouts au panier.
- `orders` : achats.

### Capture du résultat Kaggle

![Kaggle Submission Score](docs/Score_scren.png)

## Résultats Kaggle

| Version | Public Score | Private Score |
|---|---:|---:|
| v2 – Co-visitation + Re-ranking | 0.57832 | 0.57758 |
| v3 – Version finale | **0.58689** | **0.58699** |

## Structure du projet

```text
.
├── OTTO_Kaggle_Yahia_Khroufi.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── validation.py
│   ├── covisit.py
│   ├── heuristic.py
│   ├── features.py
│   ├── ranker.py
│   ├── pipeline.py
│   └── run.py
├── docs/
│   ├── methodologie.md
│   └── Score_scren.png
├── requirements.txt
└── README.md
