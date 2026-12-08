"""Chargement des données OTTO (jsonl -> parquet, ou parquet déjà converti)."""
import os, glob, json, time
import numpy as np
import polars as pl
from . import config as cfg
from .config import TYPE_MAP, WORK, hours


def jsonl_to_parquet(src, out_dir, flush_every=500_000):
    os.makedirs(out_dir, exist_ok=True)
    if glob.glob(f'{out_dir}/*.parquet'):
        print('déjà converti :', out_dir); return
    buf = {'session': [], 'aid': [], 'ts': [], 'type': []}; part = 0
    def flush():
        nonlocal part
        if not buf['session']: return
        pl.DataFrame({'session': np.array(buf['session'], dtype=np.int32), 'aid': np.array(buf['aid'], dtype=np.int32),
                      'ts': np.array(buf['ts'], dtype=np.int32), 'type': np.array(buf['type'], dtype=np.int8)}
                     ).write_parquet(f'{out_dir}/part_{part:03d}.parquet')
        part += 1
        for v in buf.values(): v.clear()
    t0 = time.time()
    with open(src) as f:
        for n, line in enumerate(f, 1):
            d = json.loads(line); s = d['session']
            for e in d['events']:
                buf['session'].append(s); buf['aid'].append(e['aid'])
                buf['ts'].append(e['ts'] // 1000); buf['type'].append(TYPE_MAP[e['type']])
            if n % flush_every == 0:
                flush(); print(f'{n:,} sessions ({time.time() - t0:.0f}s)')
    flush()

def norm(d):
    d = d.select(pl.col('session').cast(pl.Int32), pl.col('aid').cast(pl.Int32),
                 pl.col('ts').cast(pl.Int64), pl.col('type').cast(pl.Int8))
    if d['ts'].max() > 10 ** 11:                       # millisecondes -> secondes
        d = d.with_columns(pl.col('ts') // 1000)
    return d.with_columns(pl.col('ts').cast(pl.Int32))

def find(name):
    hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'{cfg.DATA_DIR}/**/{name}', recursive=True))
    return os.path.dirname(hits[0]) if hits else None


def load_data():
    """Renvoie (train, test) normalisés : session, aid, ts (secondes), type."""
    radek = find('train.parquet') or cfg.RADEK
    data_dir = find('train.jsonl') or cfg.DATA_DIR
    if not os.path.exists(f'{radek}/train.parquet') and not os.path.exists(f'{data_dir}/train.jsonl'):
        raise FileNotFoundError(
            "Données OTTO introuvables. Sur Kaggle : Add Input -> Competitions -> "
            "'OTTO – Multi-Objective Recommender System' (après 'Join Competition' / 'Late Submission'). "
            "En local : définir OTTO_DATA_DIR vers le dossier contenant train.jsonl et test.jsonl.")
    if os.path.exists(f'{radek}/train.parquet'):
        print('données parquet déjà converties :', radek)
        train, test = norm(pl.read_parquet(f'{radek}/train.parquet')), norm(pl.read_parquet(f'{radek}/test.parquet'))
    else:
        jsonl_to_parquet(f'{data_dir}/train.jsonl', f'{WORK}/train_pq')
        jsonl_to_parquet(f'{data_dir}/test.jsonl', f'{WORK}/test_pq')
        train, test = norm(pl.read_parquet(f'{WORK}/train_pq/*.parquet')), norm(pl.read_parquet(f'{WORK}/test_pq/*.parquet'))
    print('train :', train.shape, '| sessions :', train['session'].n_unique())
    print('test  :', test.shape, '| sessions :', test['session'].n_unique())
    print(f'{hours():.2f} h')
    return train, test
