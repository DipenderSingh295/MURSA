"""Export the exact cleaned inputs and mappings from the supplied runner."""
from pathlib import Path
import sys
import pandas as pd
ROOT = Path.cwd()
from run_experiments import discover_projects, make_project, VIEW_ORDER

source = ROOT/'Datasets'
out = ROOT/'Results/Prepared'
mapdir = ROOT/'Metric_Mapping'
out.mkdir(parents=True, exist_ok=True)
mapdir.mkdir(parents=True, exist_ok=True)
manifest, mapping = [], []
files = discover_projects(source)
if len(files)!=27:
    raise RuntimeError(f'Expected 27 project files, found {len(files)}')
for path in files:
    d=make_project(path)
    if d is None:
        raise RuntimeError(f'Cannot preprocess {path}')
    folder=out/d['dataset']/d['project']
    folder.mkdir(parents=True, exist_ok=True)
    x=d['Xdf'].copy()
    x.insert(0,'module_id',d['module'])
    x.to_csv(folder/'metrics.csv',index=False)
    pd.DataFrame({'module_id':d['module'],'label':d['y']}).to_csv(folder/'labels_evaluation_only.csv',index=False)
    active=[v for v in VIEW_ORDER if v in d['views']]
    expected={"jira":{"structural_burden","evolutionary_instability","coordination_complexity"},
              "relink":{"structural_burden","dependency_exposure"},
              "promise":{"structural_burden","dependency_exposure"},
              "aeeem":{"structural_burden","evolutionary_instability"}}
    if set(active)!=expected[d['dataset']]:
        print('RELEASE BLOCKER: active-view discrepancy for',d['dataset'],d['project'],active)
    manifest.append(dict(dataset=d['dataset'],project=d['project'],source_file=str(path.relative_to(ROOT)),
        n_modules=len(x),n_retained_metrics=len(d['names']),evaluation_label=d['label'],
        active_views=','.join(active),n_active_views=len(active),
        excluded_fields='|'.join(d['dropped_leakage_columns'])))
    for row in d['mapping_rows']:
        mapping.append(dict(dataset=d['dataset'],project=d['project'],**row))
pd.DataFrame(manifest).to_csv(mapdir/'Project_Active_Views_generated.csv',index=False)
pd.DataFrame(mapping).to_csv(mapdir/'Metric_Mapping_generated.csv',index=False)
print('Exported',len(manifest),'projects. Review generated mappings against approved definitions before release.')
