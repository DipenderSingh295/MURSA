"""Analyse fresh experimental outputs. Never substitutes archived scores."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiments import paired_variant_statistics, safe_wilcoxon, vargha_delaney_a12, holm_adjust

KEY = ['dataset', 'project']
METRICS = ['roc_auc', 'mcc']

def compare(df, group, ref, dest, name):
    f, p = paired_variant_statistics(df, group, ref)
    f.to_csv(dest / f'{name}_friedman.csv', index=False)
    p.to_csv(dest / f'{name}_paired.csv', index=False)
    df.groupby(group)[METRICS].agg(['mean','std']).to_csv(dest / f'{name}_summary.csv')

def paired_contrasts(df, group, contrasts, dest, name):
    rows = []
    for metric in METRICS:
        wide = df.pivot(index=KEY, columns=group, values=metric)
        batch = []
        for a, b in contrasts:
            if a not in wide or b not in wide:
                continue
            pair = wide[[a,b]].dropna()
            if not len(pair):
                continue
            x, y = pair[a], pair[b]
            batch.append(dict(metric=metric, reference=a, comparison=b, n=len(pair),
                              gain=float((x-y).mean()), p=safe_wilcoxon(x,y),
                              a12=vargha_delaney_a12(x,y), wins=int((x>y).sum()),
                              ties=int((x==y).sum()), losses=int((x<y).sum())))
        for row, p in zip(batch, holm_adjust([r['p'] for r in batch])):
            rows.append(dict(row, p_holm=p))
    pd.DataFrame(rows).to_csv(dest / f'{name}.csv', index=False)

def bars(df, group, columns, dest, stem):
    means = df.groupby(group)[columns].mean()
    for col in columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        means[col].plot.bar(ax=ax)
        ax.set_ylabel(col.replace('_',' '))
        ax.set_xlabel('')
        fig.tight_layout()
        fig.savefig(dest / f'{stem}_{col}.png', dpi=300)
        plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fresh', type=Path, default=Path('Results/Fresh/raw_csv'))
    ap.add_argument('--baselines', type=Path, default=Path('Results/Baselines/baseline_project_means.csv'))
    ap.add_argument('--out', type=Path, default=Path('Results/Fresh_Analysis'))
    args = ap.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    def read(name):
        path = args.fresh / (name+'.csv')
        return pd.read_csv(path) if path.exists() else None
    full = read('Full_MURSA_Results')
    if full is None:
        raise SystemExit('Run experiments first')
    full[METRICS].mean().to_csv(dest/'MURSA_means.csv')
    if args.baselines.exists():
        base = pd.read_csv(args.baselines)
        cols = KEY + ['method'] + METRICS
        all_scores = pd.concat([full[cols],base[cols]],ignore_index=True)
        for m in METRICS:
            wide = all_scores.pivot(index=KEY,columns='method',values=m)
            if wide.shape != (27,9) or wide.isna().any().any():
                raise ValueError('RQ1 comparison requires exactly 27 projects and nine complete methods')
            wide.to_csv(dest/f'RQ1_{m}_projects.csv')
        compare(all_scores,'method','MURSA',dest,'RQ1')
    else:
        print('RQ1 comparative analysis skipped: original baseline runs not present')
    a = read('RQ2_Ablation')
    if a is not None:
        compare(a,'variant','MURSA',dest,'RQ2')
        paired_contrasts(a,'variant',[('Coupled_b','DirectViews_c'),('GraphOnly_refine_c','DirectViews_c'),('MURSA','Coupled_b'),('MURSA','GraphOnly_refine_c')],dest,'RQ2_component_contrasts')
        bars(a,'variant',METRICS,dest,'RQ2')
    p = read('RQ3_ParameterSensitivity')
    if p is not None:
        for parameter, g in p.groupby('parameter'):
            g = g.copy(); g['setting'] = g.value_label.astype(str)
            ref = str(g.loc[g.is_default.eq(1),'setting'].iloc[0])
            paired_contrasts(g,'setting',[(ref,v) for v in g.setting.unique() if v!=ref],dest,f'RQ3_{parameter}')
            bars(g,'setting',METRICS,dest,f'RQ3_{parameter}')
        if a is not None:
            b = p.loc[(p.parameter=='beta') & np.isclose(p.value,0),KEY+METRICS]
            c = a.loc[a.variant.eq('Coupled_b'),KEY+METRICS]
            merged = b.merge(c,on=KEY,suffixes=('_beta0','_coupled'),validate='one_to_one')
            for m in METRICS:
                if len(merged)!=len(full) or not np.allclose(merged[m+'_beta0'],merged[m+'_coupled'],atol=1e-12,rtol=0):
                    raise ValueError('Fresh beta=0 and Coupled_b results differ')
    v = read('RQ3_ViewAvailability')
    if v is not None:
        by = v.groupby(KEY+['view_count'],as_index=False)[METRICS].mean()
        by.to_csv(dest/'RQ3_view_count_project_means.csv',index=False)
        for family,g in by.groupby('dataset'):
            ref=g.view_count.max()
            paired_contrasts(g,'view_count',[(ref,i) for i in sorted(g.view_count.unique()) if i<ref],dest,f'RQ3_views_{family}')
    o = read('RQ3_OrientationProject')
    if o is not None:
        o=o.rename(columns={'roc_auc_mean':'roc_auc','mcc_mean':'mcc'})
        baseline=full[KEY+METRICS].assign(requested_flip_fraction=0.0)
        o=pd.concat([baseline,o[KEY+METRICS+['requested_flip_fraction']]],ignore_index=True)
        paired_contrasts(o,'requested_flip_fraction',[(0.0,0.1),(0.0,0.2)],dest,'RQ3_orientation')
        bars(o,'requested_flip_fraction',METRICS,dest,'RQ3_orientation')
    f = read('RQ4_ProjectFaithfulness')
    if f is not None:
        f.to_csv(dest/'RQ4_faithfulness.csv',index=False)
        d=f.dominant_maximum_agreement-f.uniform_choice_maximum_chance
        p=1.0 if np.all(d==0) else wilcoxon(d,alternative='greater').pvalue
        pd.DataFrame([{'tie_aware_p':p,'n_projects':len(f)}]).to_csv(dest/'RQ4_maximum_chance_test.csv',index=False)
        bars(f,'dataset',['faithfulness_spearman_attr_vs_actual_rank_effect','dominant_maximum_agreement'],dest,'RQ4')
    s=read('RQ4_StabilityProject')
    if s is not None:
        bars(s,'dataset',['dominant_view_agreement_mean','score_rank_spearman_mean'],dest,'RQ4_stability')
    print('Fresh summaries and diagnostic figures saved in',dest)

if __name__=='__main__':
    main()
