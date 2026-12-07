"""Reproduce Experiment B, transaction bootstrap, PR curves and error-review samples."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from Portion4.evaluation import align_scores, normalize_activity, bootstrap, evaluate_scores
from Portion3.portion3_metrics import git_revision, utc_now, append_result, run_exists


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed',type=Path,default=Path('Portion1/processed'))
    p.add_argument('--recon-root',type=Path,required=True,help='portion2_runs folder')
    p.add_argument('--tabular-scores',type=Path,required=True,help='Portion3 outputs/scores folder')
    p.add_argument('--finetune-root',type=Path,help='portion2_runs/finetune folder')
    p.add_argument('--runs',type=Path,default=Path('results/runs.csv'))
    p.add_argument('--out',type=Path,default=Path('Portion4/outputs'))
    p.add_argument('--bootstrap',type=int,default=1000,help='0 skips CIs; otherwise IID resamples per run')
    p.add_argument('--only-b',action='store_true',help='only reconstruction and Isolation Forest')
    p.add_argument('--log-to-shared',action='store_true',help='append Experiment B runs to shared log')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    targets=pd.read_csv(a.processed/'window_index.csv.gz',usecols=['transaction_id','split','is_laundering','typology'],keep_default_na=False)
    features=pd.read_csv(a.processed/'engineered_features.csv.gz',usecols=['transaction_id','split','prior_events_total','current_amount_paid','current_payment_currency','current_payment_format','events_1h','events_24h','distinct_counterparties_24h','previous_event_gap_min'])
    train_activity=features.loc[features.split.eq('train'),'prior_events_total'].to_numpy()
    eval_features=features[features.split.isin(['valid','test'])].drop(columns='split'); del features
    targets=targets[targets.split.isin(['valid','test'])].merge(eval_features,on='transaction_id',how='left',validate='one_to_one',sort=False)
    if targets.prior_events_total.isna().any(): raise ValueError('missing activity features')
    # Secondary account view: sender's scored transactions only, aggregate separately by split.
    clean=a.processed/'transactions_clean.csv.gz'
    accounts=pd.read_csv(clean,usecols=['transaction_id','from_account_key'])
    targets=targets.merge(accounts,on='transaction_id',how='left',validate='one_to_one',sort=False)
    if targets.from_account_key.isna().any(): raise ValueError('missing sender account')
    del accounts
    logs=pd.read_csv(a.runs); cis=[]; rows=[]; curves=[]; missing=[]; audit=[]; account_rows=[]; error_rows=[]
    def process(run_id, method, frame, seed, checkpoint='', new=False, runtime=None):
        v=frame[frame.split.eq('valid')]; t=frame[frame.split.eq('test')]; y=t.is_laundering.to_numpy(); s=t.score.to_numpy()
        result=evaluate_scores(v.is_laundering,v.score,y,s,t.typology)
        # Report untagged separately; keep canonical historical JSON unchanged for existing runs.
        rank=np.argsort(-s,kind='stable'); flagged=np.zeros(len(t),bool); flagged[rank[:int(np.ceil(.01*len(t)))]]=True
        untagged=(y==1)&t.typology.str.strip().eq('').to_numpy()
        audit.append(dict(run_id=run_id,untagged_positives=int(untagged.sum()),untagged_hits=int((untagged&flagged).sum())))
        if new:
            row=dict(run_id=run_id,portion=4,method=method,seed=seed,pretrain_run=checkpoint,**result,runtime_s=runtime,git_commit=git_revision(Path.cwd()),created_at=utc_now(),notes='Validation F1 threshold uses labels; ranking is label-free. Runtime analysis only, excludes score export.')
            rows.append(row)
            if a.log_to_shared and not run_exists(a.runs,run_id): append_result(a.runs,row)
        else:
            old=logs.loc[logs.run_id.eq(run_id)].iloc[0]
            for key in ['test_ap','test_f1','test_precision_at_1pct','test_recall_at_1pct']:
                if not np.isclose(result[key],old[key],atol=1e-6,rtol=1e-4): raise ValueError(f'{run_id} {key}: recomputed {result[key]} != logged {old[key]}')
        account=frame.groupby(['split','from_account_key'],sort=False).agg(is_laundering=('is_laundering','max'),score=('score','max')).reset_index()
        av=account[account.split.eq('valid')]; at=account[account.split.eq('test')]
        account_rows.append(dict(run_id=run_id,n_test_accounts=len(at),n_positive_accounts=int(at.is_laundering.sum()),**evaluate_scores(av.is_laundering,av.score,at.is_laundering,at.score)))
        print(f'{run_id}: AP={result["test_ap"]:.6f}; F1={result["test_f1"]:.6f}',flush=True)
        if a.bootstrap:
            cache=a.out/'ci_cache'; cache.mkdir(exist_ok=True)
            # Avoid stale cache by regenerating; per-run files preserve partial progress.
            ci=bootstrap(y,s,result['threshold'],a.bootstrap)
            records=[dict(run_id=run_id,metric=k,n_boot=a.bootstrap,**val) for k,val in ci.items()]
            cis.extend(records); pd.DataFrame(records).to_csv(cache/f'{run_id}.csv',index=False)
        is5=not new and pd.notna(old.label_fraction) and old.label_fraction==.05 and not str(old.pretrain_run).startswith('abl_')
        if is5:
            precision,recall,_=precision_recall_curve(y,s)
            # Fixed recall grid for compact per-seed plots, rightmost maximum at duplicate recall.
            grid=np.linspace(0,1,1001); r=recall[::-1]; pr=precision[::-1]; idx=np.searchsorted(r,grid,side='left').clip(0,len(r)-1)
            curves.extend(dict(run_id=run_id,method=method,seed=seed,recall=x,precision=z) for x,z in zip(grid,pr[idx]))
        if (new and method=='reconstruction_normalized') or method=='isolation_forest' or (is5 and method=='finetune'):
            cols=['transaction_id','typology','score','current_amount_paid','current_payment_currency','current_payment_format','prior_events_total','events_1h','events_24h','distinct_counterparties_24h','previous_event_gap_min']
            for name,mask in [('false_positives',y==0),('missed_positives',(y==1)&~flagged)]:
                chosen=rank[mask[rank]][:50] if name=='false_positives' else rank[::-1][mask[rank[::-1]]]
                t.iloc[chosen][cols].to_csv(a.out/f'{run_id}_{name}.csv',index=False)
                for col in ['prior_events_total','events_1h','events_24h','distinct_counterparties_24h','previous_event_gap_min']:
                    values=t.iloc[chosen][col]
                    error_rows.append(dict(run_id=run_id,group=name,feature=col,n=len(values),median=values.median(),p90=values.quantile(.9)))
                for col in ['current_payment_format','current_payment_currency','typology']:
                    for value,count in t.iloc[chosen][col].value_counts(dropna=False).items():
                        error_rows.append(dict(run_id=run_id,group=name,feature=col,category=value,n=int(count)))
    for seed in [42,43,44]:
        ck=f'main_seed{seed}'; path=a.recon_root/ck/f'recon_{ck}.csv'
        if not path.exists(): missing.append(str(path)); continue
        start=time.perf_counter(); frame=align_scores(targets,pd.read_csv(path,usecols=['transaction_id','split','nll_sum']),'nll_sum')
        raw=frame.rename(columns={'nll_sum':'score'}); process(f'recon_raw_seed{seed}','reconstruction_raw',raw,seed,ck,True,time.perf_counter()-start)
        start=time.perf_counter(); norm,cal=normalize_activity(frame,train_activity)
        (a.out/f'activity_seed{seed}.json').write_text(json.dumps(cal,indent=2))
        norm['score']=norm.normalized_score
        process(f'recon_normalized_seed{seed}','reconstruction_normalized',norm,seed,ck,True,time.perf_counter()-start)
    for old in logs.itertuples():
        if old.method.startswith('reconstruction'): continue
        if a.only_b and old.method!='isolation_forest': continue
        path=(a.finetune_root/old.run_id/'scores.csv' if a.finetune_root else None) if old.method=='finetune' else a.tabular_scores/f'{old.run_id}.csv.gz'
        if path is None or not path.exists(): missing.append(str(path or old.run_id)); continue
        process(
            old.run_id,
            old.method,
            align_scores(
                targets,
                pd.read_csv(
                    path,
                    usecols=["transaction_id", "split", "score"],
                    float_precision="round_trip"
                )
            ),
            old.seed
        )
    from Portion3.portion3_metrics import RESULT_COLUMNS
    pd.DataFrame(rows,columns=RESULT_COLUMNS).to_csv(a.out/'experiment_b_runs.csv',index=False)
    pd.DataFrame(cis,columns=['run_id','metric','n_boot','lower','upper']).to_csv(a.out/'bootstrap_ci.csv',index=False)
    pd.DataFrame(curves,columns=['run_id','method','seed','recall','precision']).to_csv(a.out/'pr_curves.csv',index=False)
    pd.DataFrame(audit).to_csv(a.out/'untagged_audit.csv',index=False)
    pd.DataFrame(account_rows).to_csv(a.out/'account_metrics.csv',index=False)
    pd.DataFrame(error_rows).to_csv(a.out/'error_profiles.csv',index=False)
    (a.out/'missing_scores.json').write_text(json.dumps(missing,indent=2))
    print(f'Missing score files: {len(missing)}. See missing_scores.json; do not treat missing runs as zeros.')

if __name__=='__main__': main()
