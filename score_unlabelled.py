"""Score one preprocessed, label-free metric matrix with an approved mapping.
The shared mursa_predict function must derive n from d['X'], not d['y'].
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from MURSA import mursa_predict, VIEW_ORDER

ap=argparse.ArgumentParser()
ap.add_argument('--metrics',required=True)
ap.add_argument('--mapping',required=True,help='Approved mapping for this project, using generated mapping column names')
ap.add_argument('--out',default='module_risk.csv')
args=ap.parse_args()
data=pd.read_csv(args.metrics)
ids=data.pop('module_id')
assert ids.is_unique and not ids.isna().any()
assert len(data)>=2 and data.shape[1]>=1
X=data.to_numpy(float)
assert np.isfinite(X).all() and (X.var(axis=0)>0).all(), 'Supply preprocessed nonconstant numeric metrics'
mapdf=pd.read_csv(args.mapping)
assert mapdf.metric.is_unique and set(mapdf.metric)==set(data.columns)
mapdf=mapdf.set_index('metric').loc[data.columns]
assert mapdf.view.isin(VIEW_ORDER).all()
assert mapdf.graph_metric.eq(1).all() and mapdf.direct_risk_metric.isin([0,1]).all()
views={}
for view in VIEW_ORDER:
    idx=np.flatnonzero(mapdf.view.eq(view)).tolist()
    risk=[j for j in idx if mapdf.iloc[j].direct_risk_metric==1]
    if not risk:
        continue
    orient={j:int(mapdf.iloc[j].orientation) for j in risk}
    assert all(mapdf.iloc[j].orientation in [-1,0,1] for j in risk)
    views[view]=dict(graph_indices=idx,risk_indices=risk,orientations=orient,
                    metrics=[data.columns[j] for j in idx])
assert views, 'At least one risk-oriented metric is required'
d=dict(X=X,names=list(data.columns),views=views)
result=mursa_predict(d,beta=0.5,tol=1e-10,max_iter=1000,chunk_size=256)
assert np.max(np.abs(result['phi_refined'].sum(axis=1)-result['s']))<=1e-7
out=pd.DataFrame({'module_id':ids,'risk_score':result['s'],'binary_prediction':result['pred']})
for i,view in enumerate(result['phi_keys']):
    out['attribution_'+view]=result['phi_refined'][:,i]
out.to_csv(args.out,index=False)
print('Scores saved to',args.out)
