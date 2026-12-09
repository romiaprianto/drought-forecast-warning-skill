# Memory-lean RF retraining: same models and seeds as REV6, but each forest predicts every
# cell's test windows right after fitting and is then discarded (identical forecasts,
# about one-third of the peak memory). Original REV6 kept all three forests in memory.
import gc, hashlib, numpy as np
exec(open('/root/claude-science-work/claude-042486f3/.cache/rhelp.py').read())
from sklearn.ensemble import RandomForestRegressor
def _key(X): X=np.ascontiguousarray(X); return (X.shape, hashlib.sha1(X.view(np.uint8)).hexdigest())
class Lookup:
    def __init__(s,d): s.d=d
    def predict(s,X): return s.d[_key(X)]
def fit_models_lean(cells, ids, z, h, cfg, models, dkey, n_trees=None):
    Xs,Ys=[],[]
    for cid in ids:
        Xw,Yw,_=R.windows(cells[cid][dkey],z[cid],h,cfg,"train"); Xs.append(Xw); Ys.append(Yw)
    Xflat=np.concatenate(Xs).reshape(-1, Xs[0].shape[1]*Xs[0].shape[2]).astype(np.float32); Ytr=np.concatenate(Ys)
    del Xs,Ys; gc.collect()
    tests={cid:R.windows(cells[cid][dkey],z[cid],h,cfg,"test")[0] for cid in ids}
    out=[]
    for s in cfg["seeds"]:
        rf=RandomForestRegressor(n_estimators=n_trees or cfg["rf_trees"],max_features=cfg.get("rf_max_features","sqrt"),random_state=s,n_jobs=-1)
        rf.fit(Xflat,Ytr); d={}
        for cid,Xte in tests.items():
            Xf=Xte.reshape(len(Xte),-1); d[_key(Xf)]=rf.predict(Xf.astype(np.float32))
        del rf; gc.collect(); out.append(("rf",Lookup(d))); print(' seed',s,'done',flush=True)
    return {"RandomForest":out}
R.fit_models=fit_models_lean
W='/root/claude-science-work/claude-042486f3/.cache'
for h in (14,7):
    for tag in ('orig','bilinear'):
        cfg=dict(R.CONFIG_R6,data_dir=f'{W}/ds_{tag}',out_dir=f'{W}/rf_{tag}',only_horizons=[h],learned=['RandomForest'],phase='indomain')
        meta,cl,cfg=R.prepare(cfg); print(tag,'h',h,flush=True); R.run_indomain(cl,cfg); del cl; gc.collect()
