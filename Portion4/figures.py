"""Generate report-ready figures and tables from committed logs and optional score analyses."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'lgbm_features':'LightGBM features','lgbm_embeddings':'LightGBM + embeddings','finetune':'Fine-tuned encoder','rules':'Rules','isolation_forest':'Isolation Forest','reconstruction_raw':'Reconstruction (raw)','reconstruction_normalized':'Reconstruction (normalized)'}
METRICS=['test_f1','test_ap','test_precision_at_0.5pct','test_recall_at_0.5pct','test_precision_at_1pct','test_recall_at_1pct','runtime_s']

def summarize(x,keys):
    return x.groupby(keys,dropna=False)[METRICS].agg(['mean','std','count']).pipe(lambda z:z.set_axis(['_'.join(c) for c in z.columns],axis=1)).reset_index()

def save(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=200,bbox_inches='tight'); fig.savefig(path.with_suffix('.svg'),bbox_inches='tight'); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=Path,default=Path('results/runs.csv')); p.add_argument('--out',type=Path,default=Path('Portion4/outputs')); a=p.parse_args(); o=a.out; o.mkdir(parents=True,exist_ok=True)
    x=pd.read_csv(a.runs); b=o/'experiment_b_runs.csv'
    if b.exists(): x=pd.concat([x,pd.read_csv(b)],ignore_index=True).drop_duplicates('run_id',keep='last')
    pre=x.pretrain_run.fillna(''); main=x[x.label_fraction.notna()&~pre.str.startswith('abl_')].copy(); abl=x[x.label_fraction.eq(.05)&x.method.isin(['finetune','lgbm_embeddings'])].copy(); abl['variant']=np.where(abl.pretrain_run.str.startswith('abl_'),abl.pretrain_run,'main')
    summary=summarize(main,['method','label_fraction']); summary.to_csv(o/'table1_label_efficiency.csv',index=False); summarize(abl,['method','variant']).to_csv(o/'table2_ablations.csv',index=False)
    z=x[x.label_fraction.isna()]; summarize(z,['method']).to_csv(o/'table_experiment_b.csv',index=False)
    ci=o/'bootstrap_ci.csv'
    if ci.exists():
        c=pd.read_csv(ci); wide=c.pivot(index='run_id',columns='metric',values=['lower','upper']); wide.columns=[f'{m}_{bound}' for bound,m in wide.columns]; x.merge(wide.reset_index(),on='run_id',how='left').to_csv(o/'table_per_run_with_ci.csv',index=False)
    for metric,filename,label in [('test_f1','figure1_label_efficiency','Minority-class F1'),('test_ap','figure1b_label_efficiency_ap','Average precision')]:
        fig,ax=plt.subplots(figsize=(7.6,4.6))
        for method in ['lgbm_features','lgbm_embeddings','finetune']:
            s=summary[summary.method.eq(method)].sort_values('label_fraction'); ax.errorbar(s.label_fraction*100,s[metric+'_mean'],yerr=s[metric+'_std'].fillna(0),marker='o',capsize=3,label=NAMES[method])
        ax.set(xscale='log',xlabel='Training labels available (%)',ylabel=label,ylim=(0,None)); ax.set_xticks([1,2,5,20,100],labels=['1','2','5','20','100']); ax.grid(alpha=.25); ax.legend(); save(fig,o/(filename+'.png'))
    if (o/'pr_curves.csv').exists():
        c=pd.read_csv(o/'pr_curves.csv'); fig,ax=plt.subplots(figsize=(7.6,4.6))
        for method,g in c.groupby('method'):
            s=g.groupby('recall').precision.agg(['mean','std']).reset_index(); ax.plot(s.recall,s['mean'],label=NAMES.get(method,method)); ax.fill_between(s.recall.to_numpy(),(s['mean']-s['std']).clip(0,1).to_numpy(),(s['mean']+s['std']).clip(0,1).to_numpy(),alpha=.15)
        if len(c):
            ax.axhline(956/862792,linestyle=':',label='Test prevalence'); ax.set(xlabel='Recall',ylabel='Precision',ylim=(0,1)); ax.legend(); save(fig,o/'figure2_pr_5pct.png')
        else: plt.close(fig)
    typ=[]
    for row in z.itertuples():
        if pd.isna(row.per_typology_recall_at_1pct): continue
        for name,v in json.loads(row.per_typology_recall_at_1pct).items(): typ.append(dict(method=row.method,seed=row.seed,typology=name,**v))
    t=pd.DataFrame(typ); t.to_csv(o/'typology_per_run.csv',index=False)
    if len(t):
        keep=t[t.method.isin(['isolation_forest','reconstruction_normalized'])]; s=keep.groupby(['method','typology']).recall.mean().unstack(0)
        if {'isolation_forest','reconstruction_normalized'}.issubset(s.columns):
            ax=s.rename(columns=NAMES).plot.bar(figsize=(9,4.7)); ax.set(ylabel='Recall at 1% alert budget',xlabel='',ylim=(0,1)); ax.legend(); save(ax.figure,o/'figure3_typology.png')
    refs=[('GIN',28.70,1.13,'Altman et al. 2023'),('GIN + edge updates',47.73,7.86,'Altman et al. 2023'),('PNA',56.77,2.41,'Altman et al. 2023'),('GFP + LightGBM',62.86,.25,'Altman et al. 2023'),('GFP + XGBoost',63.23,.17,'Altman et al. 2023'),('Multi-GIN',64.79,1.22,'Egressy et al. 2024'),('Multi-PNA',68.16,2.65,'Egressy et al. 2024')]
    pd.DataFrame(refs,columns=['method','f1_percent','sd_percent','source']).to_csv(o/'table3_external_not_directly_comparable.csv',index=False)
if __name__=='__main__': main()
