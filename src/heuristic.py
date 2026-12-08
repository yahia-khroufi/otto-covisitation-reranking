"""Méthode heuristique (version 1) : récence + co-visitation + produits populaires."""
from collections import Counter
import numpy as np
import polars as pl
from .config import TYPE_WEIGHT


def popular(df, k=40):
    def top(t):
        return (df.filter(pl.col('type') == t).group_by('aid').agg(pl.len().alias('c'))
                  .sort('c', descending=True).head(k)['aid'].to_list())
    return top(0), top(2)

def session_lists(df):
    g = df.sort(['session', 'ts']).group_by('session', maintain_order=True).agg(pl.col('aid'), pl.col('type'))
    return g['session'].to_list(), g['aid'].to_list(), g['type'].to_list()

def fill(result, pop):
    if len(result) < 20:
        s = set(result); result = result + [a for a in pop if a not in s][:20 - len(result)]
    return result

def recency_scores(aids, types):
    weights = np.logspace(0.1, 1, len(aids), base=2, endpoint=True) - 1
    cnt = Counter()
    for a, w, t in zip(aids, weights, types): cnt[a] += w * TYPE_WEIGHT[t]
    return cnt

def suggest_clicks(aids, types, cov_clicks, top_clicks):
    unique_aids = list(dict.fromkeys(aids[::-1]))
    if len(unique_aids) >= 20:
        return [a for a, _ in recency_scores(aids, types).most_common(20)]
    cands = Counter()
    for a in unique_aids:
        for b in cov_clicks.get(a, []): cands[b] += 1
    seen = set(unique_aids)
    top = [b for b, _ in cands.most_common(40) if b not in seen]
    return fill(unique_aids + top[:20 - len(unique_aids)], top_clicks)

def suggest_buys(aids, types, cov_co, cov_b2b, top_orders):
    unique_aids = list(dict.fromkeys(aids[::-1]))
    buys = [a for a, t in zip(aids, types) if t > 0]; unique_buys = list(dict.fromkeys(buys[::-1]))
    if len(unique_aids) >= 20:
        cnt = recency_scores(aids, types)
        for a in unique_buys:
            for b in cov_b2b.get(a, []): cnt[b] += 0.1
        return [a for a, _ in cnt.most_common(20)]
    cands = Counter()
    for a in unique_aids:
        for b in cov_co.get(a, []): cands[b] += 1
    for a in unique_buys:
        for b in cov_b2b.get(a, []): cands[b] += 1
    seen = set(unique_aids)
    top = [b for b, _ in cands.most_common(40) if b not in seen]
    return fill(unique_aids + top[:20 - len(unique_aids)], top_orders)

def predict_heuristic(df, lists, top_clicks, top_orders):
    sessions, aids_l, types_l = session_lists(df); pc, pb = {}, {}
    for s, a, t in zip(sessions, aids_l, types_l):
        pc[s] = suggest_clicks(a, t, lists['clicks'], top_clicks)
        pb[s] = suggest_buys(a, t, lists['carts_orders'], lists['buy2buy'], top_orders)
    return {'clicks': pc, 'carts': pb, 'orders': pb}
