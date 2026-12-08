"""Matrices de co-visitation (clicks, carts_orders, buy2buy, click2buy) avec poids normalisés."""
import gc, time
import polars as pl
from .config import COVISIT, HEUR_TOPK


def prep_events(events, mode):
    e = events.filter(pl.col('type') > 0) if mode == 'buy2buy' else events
    return (e.sort(['session', 'ts'], descending=[False, True])
             .with_columns(pl.int_range(pl.len()).over('session').alias('n')).filter(pl.col('n') < 30).drop('n'))

def make_pairs(left, right, mode, window, ts_min, ts_max):
    p = left.join(right, on='session', suffix='_y')
    p = p.filter((pl.col('aid') != pl.col('aid_y')) & ((pl.col('ts') - pl.col('ts_y')).abs() < window))
    if mode == 'carts_orders':
        p = p.unique(subset=['session', 'aid', 'aid_y', 'type_y'])
        w = pl.when(pl.col('type_y') == 0).then(pl.lit(1.0)).when(pl.col('type_y') == 1).then(pl.lit(6.0)).otherwise(pl.lit(3.0))
    elif mode == 'clicks':
        p = p.unique(subset=['session', 'aid', 'aid_y'])
        w = 1.0 + 3.0 * (pl.col('ts').cast(pl.Int64) - ts_min).cast(pl.Float64) / float(max(ts_max - ts_min, 1))
    elif mode == 'click2buy':
        p = p.filter((pl.col('type_y') > 0) & (pl.col('ts_y') >= pl.col('ts'))).unique(subset=['session', 'aid', 'aid_y'])
        w = pl.lit(1.0)
    else:
        p = p.unique(subset=['session', 'aid', 'aid_y']); w = pl.lit(1.0)
    return p.select(pl.col('aid').alias('aid_x'), 'aid_y', w.cast(pl.Float32).alias('w'))

def build_covisit(events, mode, parts=4, sess_chunk=500_000):
    cfg = COVISIT[mode]
    ts_min, ts_max = int(events['ts'].min()), int(events['ts'].max())
    e = prep_events(events, mode)
    sessions = e['session'].unique().sort().to_numpy(); chunks = []
    for i in range(0, len(sessions), sess_chunk):
        lo, hi = int(sessions[i]), int(sessions[min(i + sess_chunk, len(sessions)) - 1])
        chunks.append(e.filter(pl.col('session').is_between(lo, hi)))
    del e; gc.collect()
    aid_max = int(events['aid'].max()) + 1; tops = []
    for p in range(parts):
        a_lo, a_hi = aid_max * p // parts, aid_max * (p + 1) // parts
        aggs, acc = [], None
        for ch in chunks:
            left = ch.filter(pl.col('aid').is_between(a_lo, a_hi, closed='left'))
            aggs.append(make_pairs(left, ch, mode, cfg['window'], ts_min, ts_max).group_by(['aid_x', 'aid_y']).agg(pl.col('w').sum()))
            if len(aggs) >= 7:
                acc = pl.concat(([acc] if acc is not None else []) + aggs).group_by(['aid_x', 'aid_y']).agg(pl.col('w').sum()); aggs = []
        acc = pl.concat(([acc] if acc is not None else []) + aggs).group_by(['aid_x', 'aid_y']).agg(pl.col('w').sum())
        top = (acc.sort(['aid_x', 'w'], descending=[False, True]).group_by('aid_x', maintain_order=True).head(cfg['topk'])
                  .with_columns(pl.int_range(pl.len()).over('aid_x').cast(pl.Int16).alias('rank'),
                                (pl.col('w') / pl.col('w').max().over('aid_x')).cast(pl.Float32).alias('w')))
        tops.append(top.select('aid_x', 'aid_y', 'w', 'rank')); del acc, aggs; gc.collect()
    return pl.concat(tops)

def build_all_covisit(events):
    cov = {}
    for mode in COVISIT:
        t0 = time.time(); cov[mode] = build_covisit(events, mode)
        print(f'  {mode} : {cov[mode].height:,} paires ({time.time() - t0:.0f}s)')
    return cov

def covisit_lists(cov):
    out = {}
    for mode, df in cov.items():
        d = df.filter(pl.col('rank') < HEUR_TOPK[mode]).sort(['aid_x', 'rank']).group_by('aid_x', maintain_order=True).agg(pl.col('aid_y'))
        out[mode] = dict(zip(d['aid_x'].to_list(), d['aid_y'].to_list()))
    return out
