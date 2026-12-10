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

**Projet académique | Web Mining & LLMs**

Projet réalisé sous l'encadrement de **Pr. El Habib Nfaoui**, dans le cadre du module *Web Mining & LLMs*, à la Faculté des Sciences Dhar El Mahraz (FSDM), Université Sidi Mohamed Ben Abdellah.

---

## 1. Présentation du projet

Ce projet consiste à développer un système de recommandation multi-objectifs dans le cadre de la compétition Kaggle **[OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)**.

L'objectif est de prédire, pour chaque session utilisateur, les **20 produits les plus susceptibles** de générer trois types d'interactions :

- **Clicks** : clics sur les produits.
- **Carts** : ajouts de produits au panier.
- **Orders** : achats de produits.

Le système exploite l'historique des interactions afin de générer des recommandations pertinentes et d'optimiser les prédictions pour chacun des trois objectifs.

## 2. Résultats de la compétition

Plusieurs versions du système ont été développées et évaluées sur Kaggle afin d'améliorer progressivement les performances du modèle.

| Version | Approche | Public Score | Private Score |
|:---|:---|---:|---:|
| v2 | Co-visitation + Re-ranking | 0.57832 | 0.57758 |
| **v3** | **Version finale** | **0.58689** | **0.58699** |

### Performance de la version finale

![Kaggle Submission Score](docs/Score_scren.png)

La version finale (v3) obtient un **Public Score de 0.58689** et un **Private Score de 0.58699**, améliorant les performances de la version précédente.

## 3. Architecture et organisation du projet

Le projet est organisé en modules indépendants afin de faciliter la maintenance, la compréhension et l'évolution du pipeline de recommandation.

```text
.
├── OTTO_Kaggle_Yahia_Khroufi.ipynb
│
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
│
├── docs/
│   ├── methodologie.md
│   └── Score_scren.png
│
├── requirements.txt
└── README.md
```

### Principaux modules

| Module | Responsabilité |
|:---|:---|
| `config.py` | Configuration des paramètres du projet. |
| `data.py` | Chargement et préparation des données. |
| `validation.py` | Validation et évaluation des prédictions. |
| `covisit.py` | Construction des relations de co-visitation entre produits. |
| `heuristic.py` | Génération des recommandations heuristiques. |
| `features.py` | Extraction et préparation des caractéristiques. |
| `ranker.py` | Classement et re-classement des recommandations. |
| `pipeline.py` | Orchestration des différentes étapes du système. |
| `run.py` | Point d'entrée pour l'exécution du pipeline. |

Pour plus de détails sur les choix techniques et les étapes de développement, consulter [`docs/methodologie.md`](docs/methodologie.md).

## 4. Installation et exécution

### Option 1 – Exécution sur Kaggle (recommandée)

1. Importer le notebook `OTTO_Kaggle_Yahia_Khroufi.ipynb` dans Kaggle.
2. Ajouter les données de la compétition via **Add Input → Competitions → OTTO**, après avoir rejoint la compétition.
3. Activer l'environnement **GPU T4 x2** et définir **Internet = On**.
4. Configurer `QUOTA_GPU_H` selon les heures GPU disponibles.
5. Exécuter l'ensemble des cellules avec **Run All**.
6. Récupérer le fichier `submission.csv` dans `/kaggle/working/`.
7. Soumettre le fichier sur la plateforme Kaggle.

### Option 2 – Exécution en local

**1. Installer les dépendances**

```bash
pip install -r requirements.txt
```

**2. Configurer les chemins des données**

Sous Linux/macOS :

```bash
export OTTO_DATA_DIR=/chemin/vers/otto
export OTTO_WORK=./output
```

**3. Lancer le pipeline**

```bash
python -m src.run
```

**4. Options disponibles**

| Option | Description |
|:---|:---|
| `--no-smoke` | Désactive le test rapide (*smoke test*). |
| `--no-rerank` | Utilise uniquement l'approche heuristique, sans re-classement. |
| `--n-valid N` | Définit le nombre de sessions utilisées pour la validation. |

> **Note :** Les données de la compétition OTTO représentent plusieurs gigaoctets. Une exécution complète nécessite une machine disposant de ressources mémoire et de calcul suffisantes.

## 5. Fichiers générés

Le pipeline produit plusieurs fichiers permettant de comparer les approches et de récupérer les résultats.

| Fichier | Description |
|:---|:---|
| `submission.csv` | Soumission finale destinée à Kaggle. |
| `submission_heuristique.csv` | Soumission de référence basée sur l'approche heuristique. |
| `submission_reclassement.csv` | Soumission issue de l'étape de re-classement. |
| `resultats.json` | Résultats de validation, méthode sélectionnée par objectif et temps d'exécution. |

## 6. Contexte académique

- **Module :** Web Mining & LLMs
- **Encadrant :** Pr. El Habib Nfaoui
- **Établissement :** Faculté des Sciences Dhar El Mahraz (FSDM)
- **Université :** Université Sidi Mohamed Ben Abdellah (USMBA)

---

**Projet académique – OTTO Multi-Objective Recommender System**

*FSDM – Université Sidi Mohamed Ben Abdellah*
