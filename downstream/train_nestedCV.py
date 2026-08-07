"""LOAO outer + inner LOAO (7-fold), OR LOSO outer + inner LOSO (34-fold).
All 4 algos (XGB/RF/MLP/SVR) with BayesOpt (or grid for MLP).
Usage: python train_innerloXo_all.py {loao|loso} {ft|raw}"""
import os, sys, json, pickle, warnings, time, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/jovyan/hyunho/project')
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
from scipy import stats
import xgboost as xgb
from bayes_opt import BayesianOptimization

DATA = '/home/jovyan/hyunho/project/data'
SEED = 42

PROTOCOL = sys.argv[1]   # 'loao' | 'loso'
MODE = sys.argv[2]       # 'ft' | 'raw'

AF_PKL = f'{DATA}/CYP2D6_variant_FAM_reg_ep200_SWA5_KIT.pkl' if MODE == 'ft' else f'{DATA}/CYP2D6_variant_RAW_ESM_AutoModel_KIT.pkl'
DIR_OUT = f'/home/jovyan/hyunho/project/models_{PROTOCOL}_inner{PROTOCOL}_{MODE}_v5'
os.makedirs(DIR_OUT, exist_ok=True)

tr_df = pd.read_csv(f'{DATA}/cyp2d6_final_ours_preprocessed_250408.csv').reset_index(drop=True)
sf_tr = pickle.load(open(f'{DATA}/MoleBERT_Substrate_NoPreMoleBERT_KIT_0624.pkl', 'rb'))
for k in sf_tr: sf_tr[k] = np.concatenate([np.expand_dims(np.mean(sf_tr[k], 0), 0), sf_tr[k]], 0)
af = pickle.load(open(AF_PKL, 'rb'))

X, y, allele, sub = [], [], [], []
for _, r in tr_df.iterrows():
    if r['Allele'] in af and r['Substrate'] in sf_tr and pd.notna(r['cl']):
        X.append(np.concatenate([np.mean(af[r['Allele']], 0), np.mean(sf_tr[r['Substrate']], 0)]))
        y.append(r['cl']); allele.append(r['Allele']); sub.append(r['Substrate'])
X = np.array(X); y = np.array(y)
allele = np.array(allele, dtype=object); sub = np.array(sub, dtype=object)

# ==== Outer + Inner splits ====
if PROTOCOL == 'loao':
    mutants = sorted([a for a in set(allele) if a != '*1'])
    outer_splits = [(np.where(allele != m)[0], np.where(allele == m)[0], m) for m in mutants]
    def get_inner(tr_outer):
        # inner LOAO: each inner fold leaves one mutant out (*1 stays in inner train)
        inner_alleles = allele[tr_outer]
        inner_mutants = sorted([a for a in set(inner_alleles) if a != '*1'])
        splits = []
        for mi in inner_mutants:
            vl_local = np.where(inner_alleles == mi)[0]
            tr_local = np.where(inner_alleles != mi)[0]
            splits.append((tr_outer[tr_local], tr_outer[vl_local]))
        return splits
elif PROTOCOL == 'loso':
    substrates = sorted(set(sub))
    outer_splits = []
    for s in substrates:
        te = np.where(sub == s)[0]
        if len(te) < 2: continue
        tr = np.where(sub != s)[0]
        outer_splits.append((tr, te, s))
    def get_inner(tr_outer):
        inner_subs = sub[tr_outer]
        inner_substrates = sorted(set(inner_subs))
        splits = []
        for si in inner_substrates:
            vl_local = np.where(inner_subs == si)[0]
            tr_local = np.where(inner_subs != si)[0]
            if len(vl_local) >= 2:
                splits.append((tr_outer[tr_local], tr_outer[vl_local]))
        return splits

print(f'PROTOCOL={PROTOCOL} MODE={MODE} outers={len(outer_splits)}', flush=True)

# Model factories
def make_xgb(n_estimators, max_depth, min_child_weight):
    return xgb.XGBRegressor(n_estimators=int(n_estimators), max_depth=int(max_depth),
                              min_child_weight=int(min_child_weight),
                              colsample_bytree=1.0, subsample=1.0,
                              random_state=42, nthread=1)

def make_rf(n_estimators, max_depth, min_samples_split, min_samples_leaf):
    return RandomForestRegressor(n_estimators=int(n_estimators), max_depth=int(max_depth),
                                   min_samples_split=int(min_samples_split),
                                   min_samples_leaf=int(min_samples_leaf),
                                   max_features=1.0, random_state=42, n_jobs=4)

def make_svr(C, gamma):
    return Pipeline([('s', StandardScaler()),
                     ('svr', SVR(kernel='rbf', C=C, gamma=gamma))])

def make_mlp(batch_size, alpha, lr_init):
    return Pipeline([('s', StandardScaler()),
                     ('mlp', MLPRegressor(hidden_layer_sizes=(64,),
                                            activation='relu', solver='adam',
                                            batch_size=int(batch_size), alpha=float(alpha),
                                            learning_rate_init=float(lr_init),
                                            max_iter=200, early_stopping=True,
                                            validation_fraction=0.1, n_iter_no_change=10,
                                            random_state=SEED))])

def composite(yt, yp):
    if not np.all(np.isfinite(yp)) or np.std(yp) < 1e-10: return -1.0
    r2 = r2_score(yt, yp); pr = stats.pearsonr(yt, yp)[0]; sp = stats.spearmanr(yt, yp)[0]
    if np.isnan(pr): pr=0
    if np.isnan(sp): sp=0
    if np.isnan(r2): r2=-1
    return (pr + sp) / 2 + np.tanh(r2)

def cv_comp(make_fn, X, y, splits):
    return np.mean([composite(y[vl], make_fn().fit(X[tr], y[tr]).predict(X[vl])) for tr, vl in splits])

# === BayesOpt on first outer's inner ===
tr0, _, _ = outer_splits[0]
inner0 = get_inner(tr0)
print(f'BayesOpt inner = {len(inner0)} folds', flush=True)

# XGB
t0 = time.time()
print('[XGB] BayesOpt n_est(100,500) depth(3,10) mcw(1,10)...', flush=True)
def obj(n_estimators, max_depth, min_child_weight):
    return cv_comp(lambda: make_xgb(n_estimators, max_depth, min_child_weight), X, y, inner0)
o = BayesianOptimization(obj, {'n_estimators': (100,500), 'max_depth': (3,10), 'min_child_weight': (1,10)}, random_state=SEED, verbose=0)
o.maximize(init_points=5, n_iter=30)
p_xgb = {'n_estimators': int(o.max['params']['n_estimators']), 'max_depth': int(o.max['params']['max_depth']),
         'min_child_weight': int(o.max['params']['min_child_weight'])}
print(f'  best: {p_xgb}  [{time.time()-t0:.0f}s]', flush=True)

# RF
t0 = time.time()
print('[RF] BayesOpt n_est(100,500) depth(3,10) split(2,10) leaf(1,10)...', flush=True)
def obj(n_estimators, max_depth, min_samples_split, min_samples_leaf):
    return cv_comp(lambda: make_rf(n_estimators, max_depth, min_samples_split, min_samples_leaf), X, y, inner0)
o = BayesianOptimization(obj, {'n_estimators': (100,500), 'max_depth': (3,10),
                                'min_samples_split': (2,10), 'min_samples_leaf': (1,10)}, random_state=SEED, verbose=0)
o.maximize(init_points=5, n_iter=30)
p_rf = {'n_estimators': int(o.max['params']['n_estimators']), 'max_depth': int(o.max['params']['max_depth']),
        'min_samples_split': int(o.max['params']['min_samples_split']),
        'min_samples_leaf': int(o.max['params']['min_samples_leaf'])}
print(f'  best: {p_rf}  [{time.time()-t0:.0f}s]', flush=True)

# SVR
t0 = time.time()
print('[SVR] BayesOpt C log10(0,2) γ log10(-5,0)...', flush=True)
def obj(C, gamma):
    return cv_comp(lambda: make_svr(10**C, 10**gamma), X, y, inner0)
o = BayesianOptimization(obj, {'C': (0,2), 'gamma': (-5,0)}, random_state=SEED, verbose=0)
o.maximize(init_points=5, n_iter=30)
p_svr = {'C': float(10**o.max['params']['C']), 'gamma': float(10**o.max['params']['gamma'])}
print(f'  best: {p_svr}  [{time.time()-t0:.0f}s]', flush=True)

# MLP grid 60 combos
t0 = time.time()
print('[MLP] Grid 60 combos...', flush=True)
ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2]; BATCHES = [8, 16, 32]; LRS = [5e-5, 1e-4, 5e-4, 1e-3, 5e-3]
best_score = -np.inf; p_mlp = None
for a in ALPHAS:
    for b in BATCHES:
        for lr in LRS:
            s = cv_comp(lambda: make_mlp(b, a, lr), X, y, inner0)
            if s > best_score: best_score = s; p_mlp = {'batch_size': b, 'alpha': a, 'lr_init': lr}
print(f'  best: {p_mlp}  composite={best_score:.4f}  [{time.time()-t0:.0f}s]', flush=True)

def cindex(yt, yp):
    yt=np.asarray(yt); yp=np.asarray(yp)
    if len(yt) < 2: return float('nan')
    yi,yj=np.meshgrid(yt,yt,indexing='ij'); pi,pj=np.meshgrid(yp,yp,indexing='ij')
    comp=yi>yj
    if comp.sum() == 0: return float('nan')
    return float((((pi>pj)&comp).sum()+0.5*((pi==pj)&comp).sum())/comp.sum())

def per_fold_metrics(y_true, y_pred):
    return {'r2': float(r2_score(y_true, y_pred)),
            'pearson': float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else float('nan'),
            'spearman': float(stats.spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else float('nan'),
            'cindex': cindex(y_true, y_pred)}

ALGOS = {
    'XGB': lambda: make_xgb(**p_xgb),
    'RF':  lambda: make_rf(**p_rf),
    'SVR': lambda: make_svr(**p_svr),
    'MLP': lambda: make_mlp(**p_mlp),
}
per_fold = {n: [] for n in ALGOS}
print(f'\nTraining nested CV → {DIR_OUT}', flush=True)
for o_idx, (tr_outer, te_outer, fold_id) in enumerate(outer_splits):
    inner = get_inner(tr_outer)
    for name in ALGOS:
        preds_outer = []
        for i_idx, (tr_inner, _) in enumerate(inner):
            m = ALGOS[name](); m.fit(X[tr_inner], y[tr_inner])
            pickle.dump(m, open(f'{DIR_OUT}/{name}_o{o_idx}_i{i_idx}.pkl', 'wb'))
            preds_outer.append(m.predict(X[te_outer]))
        ens = np.mean(np.stack(preds_outer), axis=0)
        rec = {'outer_idx': o_idx}
        if PROTOCOL == 'loao': rec['outer_mutant'] = fold_id
        else: rec['outer_sub'] = fold_id
        rec.update(per_fold_metrics(y[te_outer], ens))
        per_fold[name].append(rec)
    if (o_idx + 1) % 5 == 0 or o_idx + 1 == len(outer_splits):
        print(f'  outer {o_idx+1}/{len(outer_splits)} done', flush=True)

summary = {}
for n in ALGOS:
    r2s = [d['r2'] for d in per_fold[n]]
    prs = [d['pearson'] for d in per_fold[n] if not np.isnan(d['pearson'])]
    sps = [d['spearman'] for d in per_fold[n] if not np.isnan(d['spearman'])]
    cis = [d['cindex'] for d in per_fold[n] if not np.isnan(d['cindex'])]
    summary[n] = {'r2_mean': float(np.mean(r2s)), 'r2_std': float(np.std(r2s)),
                  'pearson_mean': float(np.mean(prs)) if prs else float('nan'),
                  'spearman_mean': float(np.mean(sps)) if sps else float('nan'),
                  'cindex_mean': float(np.mean(cis)) if cis else float('nan')}

pickle.dump({'per_fold': per_fold, 'summary': summary,
             'params': {'XGB': p_xgb, 'RF': p_rf, 'SVR': p_svr, 'MLP': p_mlp}},
            open(f'{DIR_OUT}/_internal.pkl', 'wb'))

print(f'\n=== {PROTOCOL.upper()} {MODE} ===')
for n in ALGOS:
    s = summary[n]
    print(f'  {n}: R²={s["r2_mean"]:+.4f}±{s["r2_std"]:.4f}  P={s["pearson_mean"]:+.4f}  S={s["spearman_mean"]:+.4f}  C={s["cindex_mean"]:+.4f}')
