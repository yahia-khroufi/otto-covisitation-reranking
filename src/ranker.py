"""Modèle de classement par objectif (XGBoost GPU, sinon LightGBM CPU)."""
import polars as pl
from . import config as cfg
from .features import FEATS


def train_ranker(d, n_estimators=500, max_sessions=250_000, seed=0):
    pos = d.group_by('session').agg(pl.col('y').max()).filter(pl.col('y') > 0).select('session')
    if pos.height > max_sessions: pos = pos.sample(n=max_sessions, seed=seed)
    d = d.join(pos, on='session', how='semi').sort('session')
    if pos.height < 20: return None
    groups = d.group_by('session', maintain_order=True).len()['len'].to_numpy()
    X, y = d.select(FEATS).to_numpy(), d['y'].to_numpy()
    if cfg.RANKER == 'xgboost-gpu':
        m = cfg.xgb.XGBRanker(objective='rank:pairwise', tree_method='hist', device='cuda', n_estimators=n_estimators,
                          learning_rate=0.05, max_depth=8, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                          random_state=seed)
    else:
        m = cfg.lgb.LGBMRanker(objective='lambdarank', n_estimators=n_estimators, learning_rate=0.05, num_leaves=63,
                           min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(X, y, group=groups)
    return m

def rank_top20(m, d):
    d = d.with_columns(pl.Series('score', m.predict(d.select(FEATS).to_numpy())))
    g = d.sort(['session', 'score'], descending=[False, True]).group_by('session', maintain_order=True).agg(pl.col('aid').head(20))
    return dict(zip(g['session'].to_list(), g['aid'].to_list()))

def merge(r, h):
    if len(r) >= 20: return r[:20]
    s = set(r); return r + [a for a in h if a not in s][:20 - len(r)]

def write_submission(preds, path):
    st, lb = [], []
    for t in ['clicks', 'carts', 'orders']:
        for s, lst in preds[t].items():
            st.append(f'{s}_{t}'); lb.append(' '.join(map(str, lst[:20])))
    pl.DataFrame({'session_type': st, 'labels': lb}).write_csv(path); print('écrit :', path, len(st), 'lignes')
