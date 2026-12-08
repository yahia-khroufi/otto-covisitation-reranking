"""Génération de candidats et caractéristiques pour le re-classement."""
import polars as pl
from .config import TYPE_MAP, N_HIST, N_COV_CAND


FEATS = ['h_score', 'h_clicks', 'h_carts', 'h_orders', 'h_pos', 'h_since', 'in_hist',
         'clk_w', 'clk_n', 'clk_r', 'co_w', 'co_n', 'co_r', 'b2b_w', 'b2b_n', 'b2b_r', 'c2b_w', 'c2b_n', 'c2b_r',
         's_len', 's_nuniq', 's_carts', 's_orders', 's_dur', 'p_clicks', 'p_carts', 'p_orders',
         'heur_r', 'g_clicks', 'g_carts', 'g_orders', 'g_conv']

def global_stats(events):
    """Statistiques des produits sur toutes les semaines disponibles (v3)."""
    g = events.group_by('aid').agg([(pl.col('type') == t).sum().alias(k) for k, t in TYPE_MAP.items()])
    return g.select('aid', *[pl.col(k).cast(pl.Float32).log1p().alias(f'g_{k}') for k in TYPE_MAP],
                    ((pl.col('carts') + pl.col('orders')) / (pl.col('clicks') + 1)).cast(pl.Float32).alias('g_conv'))

def heur_frame(hd, sessions):
    """Les 20 produits proposés par l'heuristique, avec leur rang (v3)."""
    ss, aa, rr = [], [], []
    for s in sessions:
        lst = hd.get(s, [])
        ss += [s] * len(lst); aa += lst; rr += range(len(lst))
    return pl.DataFrame({'session': pl.Series(ss, dtype=pl.Int32), 'aid': pl.Series(aa, dtype=pl.Int32),
                         'heur_r': pl.Series(rr, dtype=pl.Int16)})

def popularity(I):
    n = max(I['session'].n_unique(), 1)
    return I.group_by('aid').agg([((pl.col('type') == t).sum().cast(pl.Float32) * (1e5 / n)).alias(f'p_{k}')
                                  for k, t in TYPE_MAP.items()])

def hist_and_session(I):
    I = (I.sort(['session', 'ts'])
          .with_columns(pl.int_range(pl.len()).over('session').cast(pl.Float64).alias('i'),
                        pl.len().over('session').cast(pl.Float64).alias('L'),
                        pl.col('ts').max().over('session').alias('ts_end')))
    rw = pl.when(pl.col('L') > 1).then(pl.lit(2.0).pow(0.1 + 0.9 * pl.col('i') / (pl.col('L') - 1)) - 1).otherwise(pl.lit(2.0 ** 0.1 - 1))
    tw = pl.when(pl.col('type') == 0).then(1.0).when(pl.col('type') == 1).then(6.0).otherwise(3.0)
    H = (I.with_columns((rw * tw).alias('rw'), (pl.col('L') - 1 - pl.col('i')).alias('pos'))
          .group_by(['session', 'aid']).agg(
              pl.col('rw').sum().alias('h_score'), (pl.col('type') == 0).sum().alias('h_clicks'),
              (pl.col('type') == 1).sum().alias('h_carts'), (pl.col('type') == 2).sum().alias('h_orders'),
              pl.col('pos').min().alias('h_pos'), (pl.col('ts_end').first() - pl.col('ts').max()).alias('h_since'))
          .with_columns(pl.col('h_pos').rank('ordinal').over('session').alias('hrank')))
    S = I.group_by('session').agg(pl.len().alias('s_len'), pl.col('aid').n_unique().alias('s_nuniq'),
                                  (pl.col('type') == 1).sum().alias('s_carts'), (pl.col('type') == 2).sum().alias('s_orders'),
                                  (pl.col('ts').max() - pl.col('ts').min()).alias('s_dur'))
    return H, S

def cov_feats(src, cov_df, name):
    return (src.join(cov_df, left_on='aid', right_on='aid_x')
               .group_by(['session', 'aid_y']).agg(pl.col('w').sum().alias(f'{name}_w'), pl.len().alias(f'{name}_n'),
                                                    pl.col('rank').min().alias(f'{name}_r'))
               .rename({'aid_y': 'aid'}))

def build_candidates(I, cov, pop, gst, heur):
    """Renvoie {'clicks': df, 'buys': df} : une ligne par (session, produit candidat) avec ses caractéristiques."""
    H, S = hist_and_session(I)
    src = H.filter(pl.col('hrank') <= N_HIST).select('session', 'aid')
    src_buy = H.filter((pl.col('hrank') <= N_HIST) & ((pl.col('h_carts') + pl.col('h_orders')) > 0)).select('session', 'aid')
    C = {'clk': cov_feats(src, cov['clicks'], 'clk'), 'co': cov_feats(src, cov['carts_orders'], 'co'),
         'b2b': cov_feats(src_buy, cov['buy2buy'], 'b2b'), 'c2b': cov_feats(src, cov['click2buy'], 'c2b')}
    sess = I['session'].unique().to_list()
    HF = {'clicks': heur_frame(heur['clicks'], sess), 'buys': heur_frame(heur['buys'], sess)}
    def top(df, score):
        return (df.with_columns(score.alias('_s')).sort(['session', '_s'], descending=[False, True])
                  .group_by('session', maintain_order=True).head(N_COV_CAND).select('session', 'aid'))
    buy_cov = (C['co'].join(C['b2b'], on=['session', 'aid'], how='full', coalesce=True)
                      .join(C['c2b'], on=['session', 'aid'], how='full', coalesce=True))
    buy_score = pl.col('co_w').fill_null(0) + pl.col('b2b_w').fill_null(0) + pl.col('c2b_w').fill_null(0)
    cands = {'clicks': pl.concat([src, top(C['clk'], pl.col('clk_w')), HF['clicks'].select('session', 'aid')]).unique(),
             'buys': pl.concat([src, top(buy_cov, buy_score), HF['buys'].select('session', 'aid')]).unique()}
    out = {}
    for k, cd in cands.items():
        d = cd.join(H.drop('hrank'), on=['session', 'aid'], how='left').with_columns(pl.col('h_score').is_not_null().cast(pl.Int8).alias('in_hist'))
        for name in ('clk', 'co', 'b2b', 'c2b'):
            d = d.join(C[name], on=['session', 'aid'], how='left')
        d = (d.join(S, on='session', how='left').join(pop, on='aid', how='left').join(gst, on='aid', how='left')
              .join(HF[k], on=['session', 'aid'], how='left'))
        fills = {'h_pos': 999, 'h_since': 10 ** 7, 'clk_r': 99, 'co_r': 99, 'b2b_r': 99, 'c2b_r': 99, 'heur_r': 99}
        d = d.with_columns([pl.col(c).cast(pl.Float32).fill_null(fills.get(c, 0)) for c in FEATS])
        out[k] = d.select(['session', 'aid'] + FEATS).sort('session')
    return out

def add_label(d, lab):
    return d.join(lab.select('session', 'aid', pl.lit(1, dtype=pl.Int8).alias('y')), on=['session', 'aid'], how='left').with_columns(pl.col('y').fill_null(0))
