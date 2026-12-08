"""Pipeline complet : validation -> re-classement -> soumission."""
import os, gc, json, time, traceback
import polars as pl
from . import config as cfg
from .config import hours
from .validation import make_validation, evaluate, show
from .covisit import build_all_covisit, covisit_lists
from .heuristic import popular, predict_heuristic
from .features import build_candidates, add_label, global_stats, popularity
from .ranker import train_ranker, rank_top20, merge, write_submission


def run_all(train, test, n_valid, out_dir, smoke=False):
    os.makedirs(out_dir, exist_ok=True); R = {'temps_h': {}}
    n_est = 30 if smoke else 500
    # ---- 1. validation
    train_part, valid_input, labels, labf = make_validation(train, n_valid)
    ev = pl.concat([train_part, valid_input]); del train_part; gc.collect()
    cov_v = build_all_covisit(ev); gst_v = global_stats(ev); del ev; gc.collect()
    tc, to = popular(valid_input)
    heur_v = predict_heuristic(valid_input, covisit_lists(cov_v), tc, to)
    R['heuristique_valid'] = evaluate(heur_v, labels); show('Heuristique (v1)', R['heuristique_valid'])
    R['temps_h']['validation_heuristique'] = round(hours(), 2)
    # ---- 2. re-classement
    models, use = {}, {'clicks': False, 'carts': False, 'orders': False}
    if cfg.RUN_RERANK:
        try:
            cand = build_candidates(valid_input, cov_v, popularity(valid_input), gst_v,
                                    {'clicks': heur_v['clicks'], 'buys': heur_v['carts']})
            data = {'clicks': add_label(cand['clicks'], labf['clicks']), 'carts': add_label(cand['buys'], labf['carts']),
                    'orders': add_label(cand['buys'], labf['orders'])}
            del cand; gc.collect()
            for t, d in data.items():
                cover = d.group_by('session').agg(pl.col('y').max())['y'].sum() / max(len(labels[t]), 1)
                print(f'  {t} : {d.height:,} candidats | sessions dont la réponse est dans les candidats : {cover:.1%}')
            sessA = set(s for s in valid_input['session'].unique().to_list() if s % 2 == 0)
            sessB = set(valid_input['session'].unique().to_list()) - sessA
            rr_B = {}
            for t, d in data.items():
                m = train_ranker(d.filter(pl.col('session') % 2 == 0), n_est)
                top = rank_top20(m, d.filter(pl.col('session') % 2 == 1)) if m is not None else {}
                rr_B[t] = {s: merge(top.get(s, []), heur_v[t].get(s, [])) for s in sessB}
            hB, rB = evaluate(heur_v, labels, sessB), evaluate(rr_B, labels, sessB)
            show('Heuristique (moitié B)', hB); show('Re-classement (moitié B)', rB)
            R['heuristique_B'], R['reclassement_B'] = hB, rB
            for t in use: use[t] = rB[t] > hB[t] + 1e-4
            print('re-classement utilisé pour :', [t for t in use if use[t]])
            for t, d in data.items():
                if use[t]: models[t] = train_ranker(d, n_est, max_sessions=400_000)
            del data; gc.collect()
        except Exception:
            traceback.print_exc(); print('Re-classement abandonné : on garde l\'heuristique.')
    R['choix'] = {t: ('re-classement' if use[t] and t in models else 'heuristique') for t in use}
    R['temps_h']['reclassement_valid'] = round(hours(), 2)
    del cov_v; gc.collect()
    if not smoke and hours() > cfg.TIME_LIMIT_H - 3:
        print('Attention : peu de temps restant')
    # ---- 3. test
    ev = pl.concat([train, test]); cov_f = build_all_covisit(ev); gst_f = global_stats(ev); del ev; gc.collect()
    tc, to = popular(test)
    heur_t = predict_heuristic(test, covisit_lists(cov_f), tc, to)
    write_submission(heur_t, f'{out_dir}/submission_heuristique.csv')
    final = {t: dict(heur_t[t]) for t in heur_t}
    if any(t in models for t in final) and hours() < cfg.TIME_LIMIT_H - 0.3:
        try:
            pop = popularity(test); sess = test['session'].unique().sort().to_numpy(); step = 20_000 if smoke else 250_000
            for i in range(0, len(sess), step):
                lo, hi = int(sess[i]), int(sess[min(i + step, len(sess)) - 1])
                cand = build_candidates(test.filter(pl.col('session').is_between(lo, hi)), cov_f, pop, gst_f,
                                        {'clicks': heur_t['clicks'], 'buys': heur_t['carts']})
                for t in models:
                    top = rank_top20(models[t], cand['clicks' if t == 'clicks' else 'buys'])
                    for s, lst in top.items(): final[t][s] = merge(lst, heur_t[t].get(s, []))
                del cand; gc.collect()
                if hours() > cfg.TIME_LIMIT_H - 0.2: print('limite de temps : arrêt, le reste garde l\'heuristique'); break
            write_submission(final, f'{out_dir}/submission_reclassement.csv')
        except Exception:
            traceback.print_exc(); final = heur_t; print('Prédiction re-classée abandonnée : soumission heuristique.')
    write_submission(final, f'{out_dir}/submission.csv')
    R['temps_h']['fin'] = round(hours(), 2)
    json.dump(R, open(f'{out_dir}/resultats.json', 'w'), indent=2, default=str)
    return R
