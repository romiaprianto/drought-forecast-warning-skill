
import os, sys, numpy as np, pandas as pd
U='/mnt/user-data/uploads/drought-forecast-warning-skill'
sys.path.insert(0, U+'/code')
import tcn_drought_rev6 as R
import tcn_drought_pipeline_v2 as P2
BH=P2.benjamini_hochberg
EP=dict(gap=10,dur=7,tol=7)
GRID=np.round(np.arange(-0.5,1.5001,0.05),2)
MODELS=['RandomForest','TCN','LSTM','Transformer']; ALLM=['Persistence','Climatology']+MODELS
LEADS=[1,7,14,30]
def load_values():
    VT={};VV={}
    for h in LEADS:
        VT[h]=pd.read_csv(f'{U}/results_rev6/parts/values_indomain__h{h}.csv.gz',parse_dates=['date','issue_date']).sort_values(['cell_id','date']).reset_index(drop=True)
        VV[h]=pd.read_csv(f'{U}/results_rev6/parts/valvalues_indomain__h{h}.csv.gz',parse_dates=['date','issue_date']).sort_values(['cell_id','date']).reset_index(drop=True)
    return VT,VV
def alert(spei,ssi,T,d=0.0): return (spei<=T+d)|(ssi<=T+d)
def csi(h,f,m): return h/(h+f+m) if h+f+m>0 else np.nan
def fit_delta(Vv,m,T,cols=('spei','ssi')):
    o=alert(Vv['obs_'+cols[0]].values,Vv['obs_'+cols[1]].values,T); best=(-1,0.0)
    for d in GRID:
        f=alert(Vv[f'{m}__{cols[0]}'].values,Vv[f'{m}__{cols[1]}'].values,T,d)
        c=csi((o&f).sum(),(~o&f).sum(),(o&~f).sum())
        if c>best[0]+1e-12: best=(c,d)
    return best[1]
def fc(V,m,pp,T,dl=0.0):
    if pp in('QM','VI'): return alert(V[f'{m}__spei__{pp}'].values,V[f'{m}__ssi__{pp}'].values,T)
    return alert(V[f'{m}__spei'].values,V[f'{m}__ssi'].values,T,dl if pp=='THR' else 0.0)
def onsets(ev): return [s for s,_ in R.runs(ev,EP['gap'],EP['dur']) if s>0]
def scores(o,f,below,cells_col):
    H,F,M=(o&f).sum(),(~o&f).sum(),(o&~f).sum()
    Ho,Fo,Mo=(o&f&below).sum(),(~o&f&below).sum(),(o&~f&below).sum()
    eh=em=ef=0; dts=[]
    for cid,idx in cells_col.items():
        a,b,c,d=R.match_onsets(onsets(o[idx]),onsets(f[idx]),EP['tol']); eh+=a;em+=b;ef+=c;dts+=d
    return dict(day_CSI=csi(H,F,M),day_FAR=F/max(H+F,1),day_bias=(H+F)/max(H+M,1),on_CSI=csi(Ho,Fo,Mo),
                ep_hits=eh,ep_obs=eh+em,ep_false=ef,ep_CSI=csi(eh,ef,em))
