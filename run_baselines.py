"""Baseline orchestration for author-supplied adapters and recorded seeds.
Each adapter must implement predict(X, feature_names, seed) -> (score, prediction).
The adapter must not read evaluation labels or external labelled data.
"""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, matthews_corrcoef

ROOT=Path.cwd()
METHODS=['CLA','CLAMI','K-means','K-medoids','ManualDown','MUSDP','TCL','TCLP']
config_path=ROOT/'Baseline_Implementations/baseline_config.json'
if not config_path.exists():
    raise SystemExit('Missing original baseline implementations and seed configuration. See Baseline_Implementations/README.md.')
config=json.loads(config_path.read_text())
assert set(config)==set(METHODS), 'Configure all eight manuscript baselines'
projects=sorted((ROOT/'Results/Prepared').glob('*/*/metrics.csv'))
assert len(projects)==27, 'Expected 27 prepared projects'
out=ROOT/'Results/Baselines'
out.mkdir(parents=True,exist_ok=True)
rows=[]
for method in METHODS:
    setting=config[method]
    seeds=setting['seeds']
    assert len(seeds)==(30 if setting['stochastic'] else 1)
    assert len(set(seeds))==len(seeds)
    spec=importlib.util.spec_from_file_location('adapter_'+method.replace('-','_'),ROOT/setting['adapter'])
    adapter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    for file in projects:
        dataset,project=file.parent.parent.name,file.parent.name
        data=pd.read_csv(file)
        features=data.drop(columns='module_id')
        X=features.to_numpy(float)
        for i,seed in enumerate(seeds,1):
            score,pred=adapter.predict(X.copy(),list(features.columns),seed)
            score,pred=np.asarray(score,float).ravel(),np.asarray(pred).ravel()
            assert score.shape==pred.shape==(len(X),)
            assert np.isfinite(score).all() and np.isin(pred,[0,1]).all()
            # Evaluation labels are read after prediction and never passed to the adapter.
            truth=pd.read_csv(file.parent/'labels_evaluation_only.csv')
            assert truth.module_id.equals(data.module_id)
            y=truth.label.to_numpy()
            rows.append(dict(dataset=dataset,project=project,method=method,run=i,seed=seed,
                roc_auc=roc_auc_score(y,score),mcc=matthews_corrcoef(y,pred)))
            dest=out/'predictions'/method/dataset/project
            dest.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(dict(module_id=data.module_id,score=score,prediction=pred)).to_csv(dest/f'run_{i:02d}.csv',index=False)
results=pd.DataFrame(rows)
results.to_csv(out/'baseline_runs.csv',index=False)
results.groupby(['dataset','project','method'],as_index=False)[['roc_auc','mcc']].mean().to_csv(out/'baseline_project_means.csv',index=False)
print('Baseline results saved to',out)
