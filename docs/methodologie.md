# Méthodologie – OTTO Multi-Objective Recommender System

**Module :** Web Mining & LLMs – Pr. El Habib Nfaoui · **Auteur :** Yahia Khroufi · FSDM, USMBA

## Objectif
Pour chaque session de test, prédire 20 produits pour chacun des trois objectifs : `clicks`, `carts`, `orders`.

Métrique : `score = 0.10 · R_clicks + 0.30 · R_carts + 0.60 · R_orders` (Recall@20).

## Méthode en deux étapes
1. **Génération de candidats** : produits déjà vus dans la session + voisins dans 4 matrices de co-visitation.
2. **Re-classement** : un modèle de classement par objectif (XGBoost GPU, ou LightGBM CPU) ordonne les candidats.

## Matrices de co-visitation (`src/covisit.py`)
| Matrice | Fenêtre | Idée |
|---|---|---|
| `clicks` | 24 h | produits vus ensemble (poids plus fort pour les événements récents) |
| `carts_orders` | 24 h | produits vus avec des produits ajoutés au panier / achetés (poids 1 / 6 / 3) |
| `buy2buy` | 14 jours | produit acheté/ajouté → autre produit acheté/ajouté |
| `click2buy` (v3) | 24 h | produit vu → produit ajouté au panier ou acheté ensuite |

On garde 40 voisins par produit avec leur poids normalisé (le meilleur voisin vaut 1).

## Heuristique (version 1, `src/heuristic.py`)
Score de récence pondéré par le type d'action + voisins de co-visitation, complété par les produits populaires. Sert de base et de filet de sécurité.

## Candidats et caractéristiques (`src/features.py`)
- Candidats `clicks` : 30 derniers produits vus + 60 meilleurs voisins *clicks* + les 20 produits de l'heuristique.
- Candidats `carts` / `orders` : 30 derniers vus + 60 meilleurs voisins *carts_orders*, *buy2buy*, *click2buy* + les 20 de l'heuristique.

| Groupe | Caractéristiques |
|---|---|
| Historique de session | score de récence pondéré, nombre de clicks / carts / orders sur le produit, position depuis la fin, temps depuis la dernière action, déjà vu |
| Co-visitation | somme des poids, nombre de produits menant au candidat, meilleur rang (pour chaque matrice) |
| Session | longueur, produits distincts, nombre de carts et d'orders, durée |
| Popularité | taux de clicks / carts / orders sur la semaine à prédire ; totaux et conversion sur 4 semaines (v3) |
| Heuristique | rang dans la liste de la v1 (99 si absent) (v3) |

## Validation locale (`src/validation.py`)
La dernière semaine du train joue le rôle du test ; chaque session est coupée à un point aléatoire (début = entrée, suite = réponses). 450 000 sessions de validation en v3.

## Choix objectif par objectif (`src/pipeline.py`)
Le re-classement est entraîné sur une moitié des sessions de validation et évalué sur l'autre ; il n'est utilisé pour un objectif **que s'il bat l'heuristique** (Recall@20). Les modèles retenus sont ré-entraînés sur toutes les sessions de validation.

## Sécurité
- La soumission heuristique est écrite avant le re-classement (`submission_heuristique.csv`).
- Un test rapide sur 2 % des sessions vérifie tout le code avant le long calcul.
- Une limite de temps arrête le re-classement avant la fin de la session Kaggle ; les sessions restantes gardent l'heuristique.
