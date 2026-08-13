"""
Downstream XGBoost regression on FT-ESM protein + MoleBERT drug features.

Two evaluation protocols are supported:
  --protocol nested_cv : 10-fold stratified nested CV on log-clearance bins
                          (matches paper's internal CV table)
  --protocol loao      : Protein leave-one-allele-out (mutants only; *1 always
                          in outer train) — 8 outer folds, 7 inner folds

Inner-ensemble outer prediction (both protocols): within each outer fold, K
inner models are trained (leaving one inner fold out each time), then averaged
on the outer test set.

BayesOpt for XGB hyperparameters is done ONCE on the first outer's inner splits
and reused across all outer folds (same protocol as the paper).

Usage
-----
python downstream/train_xgb.py --protocol nested_cv \\
    --pairs_csv     data/cyp2d6_variant_drug_291pairs.csv \\
    --protein_pkl   data/ftesm_variant_embeddings.pkl \\
    --drug_pkl      data/molebert_drug_embeddings.pkl \\
    --out_dir       runs/downstream_nested_cv

python downstream/train_xgb.py --protocol loao \\
    --pairs_csv     data/cyp2d6_variant_drug_291pairs.csv \\
    --protein_pkl   data/ftesm_variant_embeddings.pkl \\
    --drug_pkl      data/molebert_drug_embeddings.pkl \\
    --out_dir       runs/downstream_loao
"""

import os
import json
import pickle
import argparse
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
from bayes_opt import BayesianOptimization

SEED = 42


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--protocol', choices=['nested_cv', 'loao'], required=True)
    p.add_argument('--pairs_csv', required=True,
                   help='CSV with columns Allele, Substrate, cl (log-clearance target)')
    p.add_argument('--protein_pkl', required=True,
                   help='Pickle: dict {allele -> per-residue FT-ESM embedding (L, 300)}')
    p.add_argument('--drug_pkl', required=True,
                   help='Pickle: dict {substrate -> per-atom MoleBERT embedding (N, 300)}')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--n_outer', type=int, default=10,
                   help='nested_cv outer folds (ignored for loao)')
    p.add_argument('--n_inner', type=int, default=9,
                   help='nested_cv inner folds (ignored for loao)')
    p.add_argument('--bayesopt_iter', type=int, default=30)
    p.add_argument('--bayesopt_init', type=int, default=5)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------
def load_features(pairs_csv, protein_pkl, drug_pkl):
    df   = pd.read_csv(pairs_csv).reset_index(drop=True)
    prot = pickle.load(open(protein_pkl, 'rb'))
    drug = pickle.load(open(drug_pkl, 'rb'))

    X, y, allele, sub = [], [], [], []
    for _, r in df.iterrows():
        if r['Allele'] in prot and r['Substrate'] in drug and pd.notna(r['cl']):
            p = np.mean(prot[r['Allele']],  axis=0)   # (300,)
            d = np.mean(drug[r['Substrate']], axis=0) # (300,)
            X.append(np.concatenate([p, d]))
            y.append(r['cl'])
            allele.append(r['Allele'])
            sub.append(r['Substrate'])
    return (np.asarray(X, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
            np.array(allele, dtype=object),
            np.array(sub,    dtype=object))


# ---------------------------------------------------------------------------
# Split generators
# ---------------------------------------------------------------------------
def outer_nested_cv(y, n_outer):
    bins = pd.qcut(y, q=10, labels=False, duplicates='drop')
    skf  = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=SEED)
    return [(tr, te, f'fold_{i}')
            for i, (tr, te) in enumerate(skf.split(np.zeros(len(y)), bins))]


def outer_loao(allele):
    mutants = sorted(a for a in set(allele) if a != '*1')
    return [(np.where(allele != m)[0], np.where(allele == m)[0], m) for m in mutants]


def inner_nested_cv(tr_outer, y, n_inner):
    """Return inner splits as ABSOLUTE indices into the full X/y arrays.

    StratifiedKFold operates on the outer-train subset (relative indices
    0..len(tr_outer)-1); we then remap through tr_outer so the returned
    (tr, vl) pairs never leak samples from the outer test fold.
    """
    y_tr = y[tr_outer]
    bins = pd.qcut(y_tr, q=10, labels=False, duplicates='drop')
    skf  = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=SEED)
    return [(tr_outer[t], tr_outer[v])
            for t, v in skf.split(np.zeros(len(y_tr)), bins)]


def inner_loao(tr_outer, allele):
    inner_alleles = allele[tr_outer]
    inner_mutants = sorted(a for a in set(inner_alleles) if a != '*1')
    splits = []
    for m in inner_mutants:
        vl = np.where(inner_alleles == m)[0]
        tr = np.where(inner_alleles != m)[0]
        splits.append((tr_outer[tr], tr_outer[vl]))
    return splits


# ---------------------------------------------------------------------------
# XGB factory + BayesOpt
# ---------------------------------------------------------------------------
def make_xgb(n_estimators, max_depth, min_child_weight):
    return xgb.XGBRegressor(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_child_weight=int(min_child_weight),
        colsample_bytree=1.0,
        subsample=1.0,
        random_state=SEED,
        nthread=1,
    )


def composite(y_true, y_pred):
    if not np.all(np.isfinite(y_pred)) or np.std(y_pred) < 1e-10:
        return -1.0
    r2 = r2_score(y_true, y_pred)
    pr = stats.pearsonr(y_true, y_pred)[0]
    sp = stats.spearmanr(y_true, y_pred)[0]
    if np.isnan(pr): pr = 0
    if np.isnan(sp): sp = 0
    if np.isnan(r2): r2 = -1
    return (pr + sp) / 2 + np.tanh(r2)


def cv_composite(factory, X, y, splits):
    return np.mean([
        composite(y[vl], factory().fit(X[tr], y[tr]).predict(X[vl]))
        for tr, vl in splits
    ])


def bayesopt_xgb(X, y, splits, n_iter, init_points):
    def obj(n_estimators, max_depth, min_child_weight):
        return cv_composite(lambda: make_xgb(n_estimators, max_depth, min_child_weight),
                            X, y, splits)
    bo = BayesianOptimization(
        obj,
        {'n_estimators': (100, 500), 'max_depth': (3, 10), 'min_child_weight': (1, 10)},
        random_state=SEED, verbose=0,
    )
    bo.maximize(init_points=init_points, n_iter=n_iter)
    return {
        'n_estimators':     int(bo.max['params']['n_estimators']),
        'max_depth':        int(bo.max['params']['max_depth']),
        'min_child_weight': int(bo.max['params']['min_child_weight']),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def cindex(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if len(yt) < 2:
        return float('nan')
    yi, yj = np.meshgrid(yt, yt, indexing='ij')
    pi, pj = np.meshgrid(yp, yp, indexing='ij')
    comp = yi > yj
    if comp.sum() == 0:
        return float('nan')
    return float((((pi > pj) & comp).sum() + 0.5 * ((pi == pj) & comp).sum()) / comp.sum())


def per_fold_metrics(y_true, y_pred):
    return {
        'r2':       float(r2_score(y_true, y_pred)),
        'pearson':  float(stats.pearsonr(y_true, y_pred)[0])  if np.std(y_pred) > 1e-9 else float('nan'),
        'spearman': float(stats.spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else float('nan'),
        'cindex':   cindex(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    X, y, allele, sub = load_features(args.pairs_csv, args.protein_pkl, args.drug_pkl)
    print(f'Loaded {len(X)} variant-drug pairs, feature dim = {X.shape[1]}', flush=True)

    if args.protocol == 'nested_cv':
        outer_splits = outer_nested_cv(y, args.n_outer)
        get_inner    = lambda tr_outer: inner_nested_cv(tr_outer, y, args.n_inner)
    else:  # loao
        outer_splits = outer_loao(allele)
        get_inner    = lambda tr_outer: inner_loao(tr_outer, allele)

    print(f'Protocol={args.protocol}   outer_folds={len(outer_splits)}', flush=True)

    # BayesOpt on first outer's inner splits (reused across all outer folds)
    tr0    = outer_splits[0][0]
    inner0 = get_inner(tr0)
    print(f'BayesOpt XGB on {len(inner0)} inner folds '
          f'(n_est 100-500, depth 3-10, min_child_weight 1-10)', flush=True)
    params = bayesopt_xgb(X, y, inner0, args.bayesopt_iter, args.bayesopt_init)
    print(f'Best XGB params: {params}', flush=True)

    per_fold = []
    print(f'\nTraining nested CV → {args.out_dir}', flush=True)
    for o_idx, (tr_outer, te_outer, fold_id) in enumerate(outer_splits):
        inner = get_inner(tr_outer)
        preds = []
        for i_idx, (tr_inner, _) in enumerate(inner):
            m = make_xgb(**params)
            m.fit(X[tr_inner], y[tr_inner])
            pickle.dump(m, open(f'{args.out_dir}/XGB_o{o_idx}_i{i_idx}.pkl', 'wb'))
            preds.append(m.predict(X[te_outer]))
        ens = np.mean(np.stack(preds), axis=0)
        rec = {'outer_idx': o_idx, 'outer_fold_id': fold_id}
        rec.update(per_fold_metrics(y[te_outer], ens))
        per_fold.append(rec)
        print(f'  outer {o_idx+1}/{len(outer_splits)}  '
              f'R²={rec["r2"]:+.4f}  P={rec["pearson"]:+.4f}  S={rec["spearman"]:+.4f}',
              flush=True)

    r2s = [d['r2'] for d in per_fold]
    prs = [d['pearson']  for d in per_fold if not np.isnan(d['pearson'])]
    sps = [d['spearman'] for d in per_fold if not np.isnan(d['spearman'])]
    cis = [d['cindex']   for d in per_fold if not np.isnan(d['cindex'])]
    summary = {
        'r2_mean':       float(np.mean(r2s)),
        'r2_std':        float(np.std(r2s)),
        'pearson_mean':  float(np.mean(prs)) if prs else float('nan'),
        'spearman_mean': float(np.mean(sps)) if sps else float('nan'),
        'cindex_mean':   float(np.mean(cis)) if cis else float('nan'),
    }
    result = {'protocol': args.protocol, 'params': params,
              'per_fold': per_fold, 'summary': summary}
    json.dump(result, open(f'{args.out_dir}/summary.json', 'w'), indent=2)

    print(f'\n=== {args.protocol.upper()}  XGB ===')
    print(f'  R²={summary["r2_mean"]:+.4f}±{summary["r2_std"]:.4f}  '
          f'P={summary["pearson_mean"]:+.4f}  S={summary["spearman_mean"]:+.4f}  '
          f'C={summary["cindex_mean"]:+.4f}')


if __name__ == '__main__':
    main()
