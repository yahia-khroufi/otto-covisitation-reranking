"""Configuration : chemins, constantes, détection du GPU et du modèle de classement.

Les chemins peuvent être changés par variables d'environnement :
    OTTO_DATA_DIR  dossier contenant train.jsonl / test.jsonl (ou train.parquet / test.parquet)
    OTTO_WORK      dossier de sortie (soumission, resultats.json)
"""
import os, time, subprocess

T0 = time.time()
KAGGLE = os.path.isdir('/kaggle/input')
DATA_DIR = os.environ.get('OTTO_DATA_DIR', '/kaggle/input/otto-recommender-system' if KAGGLE else './data')
RADEK = '/kaggle/input/otto-full-optimized-memory-footprint'      # optionnel (parquet déjà converti)
WORK = os.environ.get('OTTO_WORK', '/kaggle/working' if KAGGLE else './output')

N_VALID_SESSIONS = 450_000   # sessions de validation (entraînement + évaluation du re-classement)
RUN_SMOKE = True             # test rapide sur 2 % des sessions avant le vrai calcul
RUN_RERANK = True            # False = heuristique seule (version 1)
TIME_LIMIT_H = 11.3          # limite de sécurité (session Kaggle : 12 h)

TYPE_MAP = {'clicks': 0, 'carts': 1, 'orders': 2}
TYPE_WEIGHT = {0: 1, 1: 6, 2: 3}
COVISIT = {   # fenêtre de temps, nombre de voisins gardés par produit
    'clicks':       dict(window=24 * 3600,      topk=40),
    'carts_orders': dict(window=24 * 3600,      topk=40),
    'buy2buy':      dict(window=14 * 24 * 3600, topk=40),
    'click2buy':    dict(window=24 * 3600,      topk=40),   # v3 : produit vu -> produit acheté ensuite
}
HEUR_TOPK = {'clicks': 20, 'carts_orders': 15, 'buy2buy': 15, 'click2buy': 15}   # voisins utilisés par l'heuristique (comme la v1)
N_HIST, N_COV_CAND = 30, 60   # candidats : 30 derniers produits vus + 60 voisins + les 20 de l'heuristique
def hours():
    return (time.time() - T0) / 3600
GPU = subprocess.run('nvidia-smi -L', shell=True, capture_output=True).returncode == 0
QUOTA_GPU_H = float(os.environ.get('OTTO_QUOTA_GPU_H', 8.0))           # heures GPU restantes sur le compte Kaggle (la session s'arrête si le quota est épuisé)
if GPU:
    TIME_LIMIT_H = min(TIME_LIMIT_H, QUOTA_GPU_H - 0.5)
RANKER = None
if GPU:
    try:
        import xgboost as xgb; RANKER = 'xgboost-gpu'; print('xgboost', xgb.__version__, '(GPU)')
    except ImportError:
        pass
if RANKER is None:
    try:
        import lightgbm as lgb; RANKER = 'lightgbm-cpu'; print('lightgbm', lgb.__version__, '(CPU)')
    except ImportError:
        RUN_RERANK = False; print('ni xgboost ni lightgbm : heuristique seule')
print('GPU :', GPU, '| modèle de classement :', RANKER, '| limite de temps :', TIME_LIMIT_H, 'h')
