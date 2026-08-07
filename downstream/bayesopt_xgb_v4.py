"""XGB BayesOpt mapping user's RF-style pbounds.
pbounds (XGB equivalent):
  n_estimators: (100, 500)
  max_depth: (3, 10)
  min_child_weight: (1, 10)       # = min_samples_leaf analog
  colsample_bytree = 1.0 fixed     # = max_features analog
  learning_rate = 0.3 (default)
  subsample = 1.0
"""
import os, sys, json, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/jovyan/hyunho/project')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score
from scipy import stats
import xgboost as xgb
from bayes_opt import BayesianOptimization

DATA = '/home/jovyan/hyunho/project/data'
SEED = 42; N_OUTER = 10; N_INNER = 9

MODE = sys.argv[1] if len(sys.argv) > 1 else 'ft'
assert MODE in ('ft', 'raw')
if MODE == 'ft':
    AF_PKL = f'{DATA}/CYP2D6_variant_FAM_reg_ep200_SWA5_KIT.pkl'
    V2_JSON = '/home/jovyan/hyunho/project/nestedv2_A_v2_xgbrf.json'
    MODELS_DIR = '/home/jovyan/hyunho/project/models_90ens_ft_v2'
else:
    AF_PKL = f'{DATA}/CYP2D6_variant_RAW_ESM_AutoModel_KIT.pkl'
    V2_JSON = '/home/jovyan/hyunho/project/nestedv2_B_v2_xgbrf.json'
    MODELS_DIR = '/home/jovyan/hyunho/project/models_90ens_raw_v2'

tr_df = pd.read_csv(f'{DATA}/cyp2d6_final_ours_preprocessed_250408.csv').reset_index(drop=True)
sf_tr = pickle.load(open(f'{DATA}/MoleBERT_Substrate_NoPreMoleBERT_KIT_0624.pkl', 'rb'))
for k in sf_tr: sf_tr[k] = np.concatenate([np.expand_dims(np.mean(sf_tr[k], 0), 0), sf_tr[k]], 0)
af = pickle.load(open(AF_PKL, 'rb'))

X, y, idx_in_X = [], [], []
for i, r in tr_df.iterrows():
    if r['Allele'] in af and r['Substrate'] in sf_tr and pd.notna(r['cl']):
        X.append(np.concatenate([np.mean(af[r['Allele']], 0), np.mean(sf_tr[r['Substrate']], 0)]))
        y.append(r['cl']); idx_in_X.append(i)
X = np.array(X); y = np.array(y); idx_in_X = np.array(idx_in_X)

train_dfs, test_dfs = pickle.load(open(f'{DATA}/cyp2d6_nested_STCV_split_250727.pkl', 'rb'))
pos_map = {(tr_df.iloc[p]['Allele'], tr_df.iloc[p]['Substrate']): pi for pi, p in enumerate(idx_in_X)}
rand_outer = []
for tr_df_o, te_df_o in zip(train_dfs, test_dfs):
    tr_pos = [pos_map[(r['Allele'], r['Substrate'])] for _, r in tr_df_o.iterrows() if (r['Allele'], r['Substrate']) in pos_map]
    te_pos = [pos_map[(r['Allele'], r['Substrate'])] for _, r in te_df_o.iterrows() if (r['Allele'], r['Substrate']) in pos_map]
    rand_outer.append((np.array(tr_pos), np.array(te_pos)))

def get_inner_random(y_tr_local, n_splits=9):
    bins = pd.qcut(y_tr_local, q=10, labels=False, duplicates='drop')
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y_tr_local)), bins))

def composite_score(y_true, y_pred):
    if not np.all(np.isfinite(y_pred)) or np.std(y_pred) < 1e-10: return -1.0
    r2 = r2_score(y_true, y_pred)
    pr = stats.pearsonr(y_true, y_pred)[0]; sp = stats.spearmanr(y_true, y_pred)[0]
    return (pr + sp) / 2 + np.tanh(r2)

def cv_composite(factory, X, y, splits):
    return np.mean([composite_score(y[vl], factory().fit(X[tr], y[tr]).predict(X[vl])) for tr, vl in splits])

tr0, _ = rand_outer[0]
inner0 = get_inner_random(y[tr0], n_splits=9)
inner0_abs = [(tr0[a], tr0[b]) for a, b in inner0]

print('[BayesOpt XGB v4] n_est(100,500) depth(3,10) min_child_weight(1,10) colsample=1.0 lr=0.3 default...', flush=True)
def obj_xgb(n_estimators, max_depth, min_child_weight):
    return cv_composite(lambda: xgb.XGBRegressor(
        n_estimators=int(n_estimators), max_depth=int(max_depth),
        min_child_weight=int(min_child_weight),
        colsample_bytree=1.0, subsample=1.0,
        random_state=42, nthread=1), X, y, inner0_abs)
opt = BayesianOptimization(obj_xgb,
    {'n_estimators': (100, 500), 'max_depth': (3, 10), 'min_child_weight': (1, 10)},
    random_state=SEED, verbose=0)
opt.maximize(init_points=5, n_iter=30)
p_xgb = {'n_estimators': int(opt.max['params']['n_estimators']),
         'max_depth': int(opt.max['params']['max_depth']),
         'min_child_weight': int(opt.max['params']['min_child_weight']),
         'colsample_bytree': 1.0, 'subsample': 1.0,
         'random_state': 0, 'nthread': 1}
print(f'  best: {p_xgb}  composite={opt.max["target"]:.4f}', flush=True)

v2 = json.load(open(V2_JSON))
v2['params_random_v2']['XGB'] = p_xgb
v2['pbounds_v4_xgb'] = {'n_estimators': [100,500], 'max_depth': [3,10], 'min_child_weight': [1,10],
                        'colsample_bytree': 1.0, 'subsample': 1.0}
json.dump(v2, open(V2_JSON, 'w'), indent=2)

def cindex(yt, yp):
    yt=np.asarray(yt); yp=np.asarray(yp)
    yi,yj=np.meshgrid(yt,yt,indexing='ij'); pi,pj=np.meshgrid(yp,yp,indexing='ij')
    comp=yi>yj
    return float((((pi>pj)&comp).sum()+0.5*((pi==pj)&comp).sum())/comp.sum())

per_fold=[]
print(f'\nTraining 90 XGB → {MODELS_DIR}', flush=True)
for o_idx, (tr_outer, te_outer) in enumerate(rand_outer):
    inner_i = get_inner_random(y[tr_outer], n_splits=N_INNER)
    preds_outer=[]
    for i_idx, (ainner_local, _) in enumerate(inner_i):
        tr_inner = tr_outer[ainner_local]
        m = xgb.XGBRegressor(**p_xgb); m.fit(X[tr_inner], y[tr_inner])
        pickle.dump(m, open(f'{MODELS_DIR}/XGB_o{o_idx}_i{i_idx}.pkl', 'wb'))
        preds_outer.append(m.predict(X[te_outer]))
    ens = np.mean(np.stack(preds_outer), axis=0)
    per_fold.append({'fold': o_idx, 'r2': float(r2_score(y[te_outer], ens)),
                     'pearson': float(stats.pearsonr(y[te_outer], ens)[0]),
                     'spearman': float(stats.spearmanr(y[te_outer], ens)[0]),
                     'cindex': cindex(y[te_outer], ens)})
    print(f'  outer {o_idx+1}/10 done', flush=True)

internal = pickle.load(open(f'{MODELS_DIR}/_internal.pkl', 'rb'))
internal['per_fold']['XGB'] = per_fold
r2s=[d['r2'] for d in per_fold]; prs=[d['pearson'] for d in per_fold]
sps=[d['spearman'] for d in per_fold]; cis=[d['cindex'] for d in per_fold]
internal['summary']['XGB'] = {'r2_mean': float(np.mean(r2s)), 'r2_std': float(np.std(r2s)),
                               'pearson_mean': float(np.mean(prs)), 'spearman_mean': float(np.mean(sps)),
                               'cindex_mean': float(np.mean(cis))}
pickle.dump(internal, open(f'{MODELS_DIR}/_internal.pkl', 'wb'))
s = internal['summary']['XGB']
print(f'\nXGB v4 Internal: R²={s["r2_mean"]:+.4f}±{s["r2_std"]:.4f}  Pearson={s["pearson_mean"]:+.4f}  S={s["spearman_mean"]:+.4f}  C={s["cindex_mean"]:+.4f}')
