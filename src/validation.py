"""Validation locale : la dernière semaine du train joue le rôle du test ; métrique Recall@20 pondérée."""
import numpy as np
import polars as pl


def make_validation(train, n_sessions, seed=42):
    ts_max = train['ts'].max(); cutoff = ts_max - 7 * 24 * 3600
    bounds = train.group_by('session').agg(pl.col('ts').min().alias('t0'), pl.col('ts').max().alias('t1'))
    tr_sess = bounds.filter(pl.col('t1') < cutoff).select('session')
    va_sess = bounds.filter(pl.col('t0') >= cutoff).select('session')
    va_sess = va_sess.sample(n=min(n_sessions, va_sess.height), seed=seed)
    train_part = train.join(tr_sess, on='session', how='semi')
    va = (train.join(va_sess, on='session', how='semi').sort(['session', 'ts'])
               .with_columns(pl.int_range(pl.len()).over('session').alias('i'), pl.len().over('session').alias('n'))
               .filter(pl.col('n') >= 2))
    cuts = va.group_by('session').agg(pl.len().alias('n'))
    rng = np.random.default_rng(seed)
    cuts = cuts.with_columns(pl.Series('cut', rng.integers(1, cuts['n'].to_numpy())))
    va = va.join(cuts.select('session', 'cut'), on='session')
    cols = ['session', 'aid', 'ts', 'type']
    valid_input = va.filter(pl.col('i') < pl.col('cut')).select(cols)
    future = va.filter(pl.col('i') >= pl.col('cut')).select(cols)
    labf = {'clicks': future.filter(pl.col('type') == 0).sort('ts').group_by('session').agg(pl.col('aid').first())}
    for name, t in [('carts', 1), ('orders', 2)]:
        labf[name] = future.filter(pl.col('type') == t).select('session', 'aid').unique()
    labels = {}
    for name, f in labf.items():
        g = f.group_by('session').agg(pl.col('aid'))
        labels[name] = {s: set(a) for s, a in zip(g['session'].to_list(), g['aid'].to_list())}
    print(f'train_part : {train_part.height:,} évènements | valid_input : {valid_input.height:,}',
          {k: len(v) for k, v in labels.items()})
    return train_part, valid_input, labels, labf

def evaluate(preds, labels, sessions=None):
    sc = {}
    for t in ['clicks', 'carts', 'orders']:
        hits = total = 0
        for s, lab in labels[t].items():
            if sessions is not None and s not in sessions: continue
            hits += len(set(preds[t].get(s, [])[:20]) & lab); total += min(20, len(lab))
        sc[t] = hits / max(total, 1)
    sc['total'] = 0.1 * sc['clicks'] + 0.3 * sc['carts'] + 0.6 * sc['orders']
    return sc

def show(name, sc):
    print(f"{name:<26} clicks={sc['clicks']:.4f}  carts={sc['carts']:.4f}  orders={sc['orders']:.4f}  ->  SCORE={sc['total']:.4f}")
