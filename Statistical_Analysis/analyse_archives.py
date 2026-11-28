"""Recompute descriptive and statistical summaries from archived workbooks.
Does not run predictors or establish experimental provenance.
Run from repository root. Outputs are separate from the original workbooks.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr

ROOT = Path('Results/Archived')
OUT = Path('Results/Archive_Analysis')
OUT.mkdir(parents=True, exist_ok=True)


def save(df, name):
    df.to_csv(OUT / (name + '.csv'), index=True)


def paired(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) == len(y) and np.isfinite(x).all() and np.isfinite(y).all()
    d = x - y
    p = 1.0 if np.all(d == 0) else wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue
    a = (np.sum(x[:, None] > y) + .5*np.sum(x[:, None] == y))/(len(x)*len(y))
    strength = max(a, 1-a)
    return dict(n=len(x), mean_reference=x.mean(), mean_comparison=y.mean(),
                mean_gain=d.mean(), wins=int((d>0).sum()), ties=int((d==0).sum()),
                losses=int((d<0).sum()), p_raw=p, a12=a,
                magnitude='N' if strength<.56 else 'S' if strength<.64 else 'M' if strength<.71 else 'L')


def holm(rows):
    df = pd.DataFrame(rows)
    p = df.p_raw.to_numpy()
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    df['p_holm'] = adj
    return df


def compare(wide, ref, name):
    assert len(wide)==27 and not wide.isna().any().any()
    q, p = friedmanchisquare(*(wide[c].to_numpy() for c in wide))
    save(pd.DataFrame([dict(n_projects=len(wide), n_methods=len(wide.columns),
          friedman_statistic=q, friedman_p=p, kendalls_w=q/(len(wide)*(len(wide.columns)-1)))]), name+'_friedman')
    save(wide.mean().rename('mean').to_frame(), name+'_means')
    save(holm([dict(reference=ref, comparison=c, **paired(wide[ref], wide[c])) for c in wide if c!=ref]), name+'_pairwise')


# RQ1: exclude Manual UP, which is not a baseline in the final paper.
f1 = ROOT/'RQ1/RQ1_Compare_UDP.xlsx'
raw = pd.read_excel(f1, sheet_name='Sheet1', header=None)
methods = raw.iloc[0,1::2].tolist()
body = raw.iloc[2:].copy()
body = body[body[0].notna() & ~body[0].astype(str).str.lower().eq('average')]
assert len(body)==27 and body[0].is_unique
rq1 = {}
for offset, metric in [(1,'roc_auc'), (2,'mcc')]:
    wide = pd.DataFrame({str(m): pd.to_numeric(body.iloc[:,2*i+offset]).to_numpy()
                         for i,m in enumerate(methods) if str(m).strip().lower()!='manual up'}, index=body[0].to_numpy())
    assert wide.shape==(27,9)
    wide.index.name='project'
    rq1[metric]=wide
    save(wide, 'RQ1_'+metric+'_projects')
    compare(wide,'MURSA','RQ1_'+metric)
    print(metric, 'MURSA mean:', wide.MURSA.mean(), 'best competing mean:', wide.drop(columns='MURSA').mean().max())

# RQ2: use existing project-level measurements and retain provenance warnings.
f2 = ROOT/'RQ2/03_RQ2_Component_Validity_UPDATED.xlsx'
a = pd.read_excel(f2, sheet_name='ProjectVariants')
r = pd.read_excel(f2, sheet_name='RandomPartitionDraws')
if 'simulated_seed_label' in r:
    print('RELEASE BLOCKER: RQ2 random-partition archive has simulated_seed_label. Verify genuine runs and seed/assignment records before release.')
print('RQ2 archived random-partition rows:', len(r))
for metric in ('roc_auc','mcc'):
    wide = a.pivot(index=['dataset','project'], columns='variant', values=metric)
    assert wide.shape==(27,7)
    compare(wide,'MURSA','RQ2_'+metric)
    contrasts=[('Coupled_b','DirectViews_c'), ('GraphOnly_refine_c','DirectViews_c'),
               ('MURSA','Coupled_b'), ('MURSA','GraphOnly_refine_c')]
    save(holm([dict(reference=x,comparison=y,**paired(wide[x],wide[y])) for x,y in contrasts]), 'RQ2_'+metric+'_conditional')
    joined = r.merge(a[a.variant.eq('MURSA')][['dataset','project',metric]],on=['dataset','project'],suffixes=('_draw','_full'),validate='many_to_one')
    print(metric, 'archive random-draw full-model wins:', int((joined[metric+'_full']>joined[metric+'_draw']).sum()), '/',len(joined))

# RQ3: summaries from the actual stored project/run rows, not edited target values.
f3 = ROOT/'RQ3/RQ3_Robustness.xlsx'
p = pd.read_excel(f3, sheet_name='ParameterResults')
v = pd.read_excel(f3, sheet_name='ViewAvailability')
o = pd.read_excel(f3, sheet_name='OrientationDraws')
params = p.groupby(['Parameter','Setting'])[['AUC','MCC']].mean()
save(params,'RQ3_parameter_means')
zero = p[p.Parameter.eq('beta') & pd.to_numeric(p.Setting,errors='coerce').eq(0)][['Project','AUC','MCC']]
coupled = a[a.variant.eq('Coupled_b')][['project','roc_auc','mcc']]
print('RQ3 beta=0 archive means:',zero[['AUC','MCC']].mean().to_dict())
print('RQ2 Coupled_b archive means:',coupled[['roc_auc','mcc']].mean().to_dict())
if not np.allclose(zero[['AUC','MCC']].mean(),coupled[['roc_auc','mcc']].mean(),rtol=0,atol=1e-8):
    print('RELEASE BLOCKER: beta=0 and Coupled_b archives differ. Re-run same core/configuration and verify project-level equivalence.')
save(v.groupby(['Family','Active views','Retained views'])[['AUC','MCC']].agg(['mean','count']), 'RQ3_view_count_summary')
print('RQ3 view configurations:',len(v),'orientation draws:',len(o))
for level, sub in o.groupby('Nominal corruption'):
    print('orientation reversal',level,'rows',len(sub))
op = o.groupby(['Family','Project','Nominal corruption'])[['AUC','MCC']].agg(['mean','std'])
save(op,'RQ3_orientation_project_summary')
for metric in ['AUC','MCC']:
    tests=[]
    for parameter,g in p.groupby('Parameter'):
        wide=g.pivot(index=['Family','Project'],columns='Setting',values=metric)
        assert len(wide)==27
        ref='0.50' if parameter=='beta' else '1.00 log n'
        tests.append(holm([dict(parameter=parameter,reference=ref,comparison=c,**paired(wide[ref],wide[c])) for c in wide if c!=ref]))
    save(pd.concat(tests,ignore_index=True),'RQ3_'+metric+'_parameter_comparisons')
    # Orientation tests use paired project means, not 810 independent draws.
    means=o.groupby(['Family','Project','Nominal corruption'])[metric].mean().unstack()
    refp=p[p.Parameter.eq('k') & p.Setting.eq('1.00 log n')].set_index(['Family','Project'])[metric]
    assert len(means)==27 and means.index.isin(refp.index).all()
    save(holm([dict(reference='default',comparison=str(c),**paired(refp.loc[means.index],means[c])) for c in means]),'RQ3_'+metric+'_orientation_comparisons')
# View availability: average subsets within each project and retained-view count.
# Holm correction is within each family and measure for this re-analysis.
for metric in ['AUC','MCC']:
    tests=[]
    for family,g in v.groupby('Family'):
        w=g.groupby(['Project','Retained views'])[metric].mean().unstack()
        ref=max(w.columns)
        tests.append(holm([dict(family=family,reference=ref,comparison=c,**paired(w[ref],w[c])) for c in w if c!=ref]))
    save(pd.concat(tests,ignore_index=True),'RQ3_'+metric+'_view_comparisons')
for sheet in ['ThresholdBehavior','ThresholdSummary','Runtime','RuntimeScaling']:
    save(pd.read_excel(f3,sheet_name=sheet),'RQ3_'+sheet)

# RQ4: compare dominant attribution with actual removal effects.
# First maximum in the core's view order resolves attribution ties.
# Report BOTH tie-inclusive maximum and unique-maximum agreement.
f4 = ROOT/'RQ4/05_RQ4_Attribution_Validity.xlsx'
e = pd.read_excel(f4,sheet_name='ModuleViewEffects')
order=['structural_burden','evolutionary_instability','coordination_complexity','dependency_exposure']
rows=[]
for (family,project), g in e.groupby(['dataset','project']):
    views=[x for x in order if x in g.view.unique()]
    x=g.pivot(index='module_id',columns='view',values='refined_attribution')[views].to_numpy()
    y=g.pivot(index='module_id',columns='view',values='actual_rank_drop_when_view_removed')[views].to_numpy()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    n,k=x.shape
    dominant=x.argmax(axis=1)
    effect=y[np.arange(n),dominant]
    other=(y.sum(axis=1)-effect)/(k-1)
    maxima=(y==y.max(axis=1,keepdims=True))
    is_max=maxima[np.arange(n),dominant]
    unique_max=maxima.sum(axis=1)==1
    rows.append(dict(dataset=family,project=project,n=n,k=k,
        spearman=spearmanr(x.ravel(),y.ravel()).statistic,
        greater_than_mean_other=(effect>other).mean(),
        maximum_agreement=is_max.mean(),unique_maximum_agreement=(is_max & unique_max).mean(),
        uniform_choice_maximum_chance=(maxima.sum(axis=1)/k).mean(),
        uniform_choice_unique_maximum_chance=(unique_max/k).mean(),
        nominal_chance=1/k))
f=pd.DataFrame(rows)
assert len(f)==27
save(f,'RQ4_recomputed_faithfulness')
print('RQ4 archive means:',f[['spearman','greater_than_mean_other','maximum_agreement','unique_maximum_agreement']].mean().to_dict())
for value,chance in [('maximum_agreement','uniform_choice_maximum_chance'),('unique_maximum_agreement','uniform_choice_unique_maximum_chance')]:
    d=f[value]-f[chance]
    print(value,'tie-aware one-sided Wilcoxon p:',wilcoxon(d,alternative='greater').pvalue)
s=pd.read_excel(f4,sheet_name='StabilityDraws')
assert len(s)==810
sp=s.groupby(['dataset','project'])[['dominant_view_agreement','score_rank_spearman_retained_modules']].agg(['mean','std','min'])
save(sp,'RQ4_stability_by_project')
print('RQ4 stability project means:',sp.xs('mean',axis=1,level=1).mean().to_dict())
# Faithfulness significance and dominant-vs-average-other inference from archive.
faith=pd.read_excel(f4,sheet_name='ProjectFaithfulness')
faith_rho=faith['faithfulness_spearman_attr_vs_actual_rank_effect']
print('RQ4 archived project faithfulness vs zero p:',wilcoxon(faith_rho,alternative='two-sided').pvalue)
save(pd.DataFrame([paired(faith['dominant_view_mean_rank_drop'],faith['nondominant_views_mean_rank_drop'])]),'RQ4_dominant_vs_mean_other')
save(f.groupby('dataset').mean(numeric_only=True),'RQ4_faithfulness_by_family')
save(sp.xs('mean',axis=1,level=1).groupby('dataset').mean(),'RQ4_stability_by_family')

# Optional: compute a fresh RQ1 comparison only after BOTH runs exist.
# Do not combine newly executed MURSA with historical baseline measurements.
mursa_file=Path('Results/Fresh/raw_csv/Full_MURSA_Results.csv')
base_file=Path('Results/Baselines/baseline_project_means.csv')
if mursa_file.exists() and base_file.exists():
    m=pd.read_csv(mursa_file)
    b=pd.read_csv(base_file)
    cols=['dataset','project','method','roc_auc','mcc']
    combined=pd.concat([m[cols],b[cols]],ignore_index=True)
    assert not combined.duplicated(['dataset','project','method']).any()
    for metric in ['roc_auc','mcc']:
        wide=combined.pivot(index=['dataset','project'],columns='method',values=metric)
        assert wide.shape==(27,9)
        save(wide,'Fresh_RQ1_'+metric+'_projects')
        compare(wide,'MURSA','Fresh_RQ1_'+metric)
print('Outputs saved to',OUT)
