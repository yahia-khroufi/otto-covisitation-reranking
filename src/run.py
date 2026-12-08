"""Point d'entrée : python -m src.run [--no-smoke] [--no-rerank] [--n-valid N]"""
import argparse, gc, shutil
import polars as pl
from . import config as cfg
from .data import load_data
from .pipeline import run_all
from .validation import show


def main():
    ap = argparse.ArgumentParser(description='OTTO – Multi-Objective Recommender System (co-visitation + re-classement)')
    ap.add_argument('--no-smoke', action='store_true', help='saute le test rapide sur 2 %% des sessions')
    ap.add_argument('--no-rerank', action='store_true', help='heuristique seule (version 1)')
    ap.add_argument('--n-valid', type=int, default=cfg.N_VALID_SESSIONS, help='nombre de sessions de validation')
    a = ap.parse_args()
    if a.no_rerank:
        cfg.RUN_RERANK = False
    train, test = load_data()
    if cfg.RUN_SMOKE and not a.no_smoke:
        import time
        t0 = time.time()
        small_tr = train.filter(pl.col('session') % 50 == 0); small_te = test.filter(pl.col('session') % 50 == 0)
        R_smoke = run_all(small_tr, small_te, 5_000, f'{cfg.WORK}/smoke', smoke=True)
        n_sub = pl.read_csv(f'{cfg.WORK}/smoke/submission.csv').height
        assert n_sub == 3 * small_te['session'].n_unique(), 'fichier de soumission du test rapide incomplet'
        print(f'TEST RAPIDE OK en {(time.time() - t0) / 60:.1f} min | choix :', R_smoke['choix'])
        del small_tr, small_te; gc.collect()
        shutil.rmtree(f'{cfg.WORK}/smoke')
    R = run_all(train, test, a.n_valid, cfg.WORK)
    sub = pl.read_csv(f'{cfg.WORK}/submission.csv')
    assert sub.height == 3 * test['session'].n_unique(), f'soumission incomplète : {sub.height}'
    print(sub.head())
    rows = [('Heuristique v1 (toutes les sessions de validation)', R['heuristique_valid'])]
    if 'heuristique_B' in R:
        rows += [('Heuristique v1 (moitié B)', R['heuristique_B']), (f'Re-classement {cfg.RANKER} (moitié B)', R['reclassement_B'])]
    for name, sc in rows:
        show(name, sc)
    print('\nMéthode utilisée par objectif :', R['choix'])
    print('Temps (h) :', R['temps_h'])
    print(f"\nSoumettre {cfg.WORK}/submission.csv sur Kaggle, puis noter le Public et le Private Score.")


if __name__ == '__main__':
    main()
