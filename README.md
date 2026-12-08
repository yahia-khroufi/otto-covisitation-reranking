
# OTTO – Multi-Objective Recommender System

Projet réalisé dans le cadre du module **Web Mining & LLMs**, encadré par **Pr. El Habib Nfaoui**, à la Faculté des Sciences Dhar El Mahraz (FSDM), Université Sidi Mohamed Ben Abdellah.

**Auteur : Yahia Khroufi**

## Présentation du projet

Ce projet participe à la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

L'objectif est de prédire, pour chaque session utilisateur, les 20 produits les plus susceptibles de générer trois types d'interactions :

- `clicks` : clics sur les produits.
- `carts` : ajouts au panier.
- `orders` : achats.

La métrique d'évaluation est le **Recall@20 pondéré** :

`0.10 × R_clicks + 0.30 × R_carts + 0.60 × R_orders`

## Résultats Kaggle

| Version | Public Score | Private Score |
|---|---:|---:|
| v2 – Co-visitation + Re-ranking | 0.57832 | 0.57758 |
| v3 – Version finale | **0.58689** | **0.58699** |

### Capture du résultat Kaggle

![Kaggle Submission Score](docs/Score_scren.png)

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
```

## Installation et exécution

### Sur Kaggle (recommandé)

1. Importer `OTTO_Kaggle_Yahia_Khroufi.ipynb`.
2. Ajouter la compétition OTTO depuis **Add Input → Competitions → OTTO** (après avoir rejoint la compétition).
3. Activer **GPU T4 x2** et **Internet = On**.
4. Configurer `QUOTA_GPU_H` selon les heures GPU disponibles.
5. Exécuter toutes les cellules avec **Run All**.
6. Récupérer le fichier `submission.csv` dans `/kaggle/working/` et le soumettre sur Kaggle.

### En local

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Configurer les chemins des données :

```bash
export OTTO_DATA_DIR=/chemin/vers/otto
export OTTO_WORK=./output
```

Lancer le pipeline :

```bash
python -m src.run
```

Options disponibles :

- `--no-smoke` : désactiver le test rapide.
- `--no-rerank` : utiliser uniquement l'approche heuristique.
- `--n-valid N` : définir le nombre de sessions utilisées pour la validation.

**Remarque :** les données OTTO représentent plusieurs Go. Le traitement complet nécessite une machine disposant de suffisamment de mémoire et de ressources de calcul.

## Fichiers générés

| Fichier | Description |
|---|---|
| `submission.csv` | Soumission finale pour Kaggle. |
| `submission_heuristique.csv` | Soumission de référence basée sur l'heuristique. |
| `submission_reclassement.csv` | Soumission issue du re-classement. |
| `resultats.json` | Scores de validation, méthode sélectionnée par objectif et temps d'exécution. |

---

**Projet académique – Web Mining & LLMs**  
FSDM – Université Sidi Mohamed Ben Abdellah
