<<<<<<< HEAD
# OTTO – Multi-Objective Recommender System

Projet du module **Web Mining & LLMs** (Pr. El Habib Nfaoui) – FSDM, Université Sidi Mohamed Ben Abdellah.
Auteur : **Yahia Khroufi**.

Compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system) :
pour chaque session, prédire 20 produits pour `clicks`, `carts` et `orders`.
Métrique : `0.10 · R_clicks + 0.30 · R_carts + 0.60 · R_orders` (Recall@20).

## Approche

**Génération de candidats + re-classement** :

1. 4 matrices de co-visitation (`clicks`, `carts_orders`, `buy2buy`, `click2buy`) fournissent les candidats.
2. Un modèle de classement par objectif (**XGBoost GPU**, ou LightGBM CPU) les ordonne à partir de caractéristiques (récence, type d'action, co-visitation, popularité, rang de l'heuristique).
3. Le re-classement n'est gardé, objectif par objectif, **que s'il bat l'heuristique** sur une moitié de validation jamais vue.

Détails : [`docs/methodologie.md`](docs/methodologie.md).

## Résultats Kaggle

| Version | Public | Private |
|---|---|---|
| v2 (co-visitation + re-classement) | 0,57832 | 0,57758 |

La v3 (4ᵉ matrice *click → achat*, 60 voisins par session, rang de l'heuristique, statistiques globales des produits, 450 000 sessions de validation) est celle de ce dépôt.

## Structure

```
.
├── OTTO_Kaggle_Yahia_Khroufi.ipynb   # notebook complet (à lancer sur Kaggle)
├── src/                              # même code, découpé en modules
│   ├── config.py                     # constantes, chemins, détection GPU
│   ├── data.py                       # jsonl -> parquet, chargement
│   ├── validation.py                 # validation locale + Recall@20
│   ├── covisit.py                    # matrices de co-visitation
│   ├── heuristic.py                  # méthode heuristique (v1)
│   ├── features.py                   # candidats + caractéristiques
│   ├── ranker.py                     # XGBoost GPU / LightGBM CPU
│   ├── pipeline.py                   # pipeline complet
│   └── run.py                        # point d'entrée
├── docs/methodologie.md
├── requirements.txt
└── README.md
```

## Exécution

### Sur Kaggle (recommandé)

1. Importer `OTTO_Kaggle_Yahia_Khroufi.ipynb`.
2. *Add Input → Competitions → OTTO* (après *Join Competition*). Optionnel : ajouter le dataset `otto-full-optimized-memory-footprint` (déjà en parquet, plus rapide).
3. **Accelerator = GPU T4 x2**, **Internet = On**.
4. Régler `QUOTA_GPU_H` (cellule 1) sur les heures GPU restantes : le notebook s'arrête 30 min avant.
5. *Run All*, puis soumettre `/kaggle/working/submission.csv`.

### En local

```bash
pip install -r requirements.txt
export OTTO_DATA_DIR=/chemin/vers/otto      # contient train.jsonl et test.jsonl
export OTTO_WORK=./output
python -m src.run                           # test rapide (2 %) puis calcul complet
```

Options : `--no-smoke` (saute le test rapide), `--no-rerank` (heuristique seule), `--n-valid N` (sessions de validation).
Les données OTTO pèsent plusieurs Go et le calcul complet demande beaucoup de mémoire : prévoir une machine adaptée.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `submission.csv` | soumission finale (à envoyer sur Kaggle) |
| `submission_heuristique.csv` | soumission de sécurité (v1), écrite avant le re-classement |
| `submission_reclassement.csv` | soumission re-classée |
| `resultats.json` | scores de validation, méthode choisie par objectif, temps |
=======
# otto-covisitation-reranking
>>>>>>> origin/main
