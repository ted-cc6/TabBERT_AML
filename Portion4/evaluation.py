"""Portion 4 extensions to the team's canonical metrics; no change to historical scoring."""
from Portion3.portion3_metrics import (evaluate_scores, best_f1_threshold, pr_auc,
    f1_at, precision_recall_at_budget, per_typology_recall, append_result, BUDGETS)
import numpy as np
import pandas as pd


def align_scores(targets, scores, column='score'):
    """Preserve window-index order for stable budget ties; require full valid/test coverage."""
    t = targets[targets.split.isin(['valid','test'])].copy()
    s = scores[scores.split.isin(['valid','test'])][['transaction_id','split',column]]
    if t.transaction_id.duplicated().any() or s.transaction_id.duplicated().any():
        raise ValueError('duplicate transaction IDs')
    if len(t) != len(s):
        raise ValueError(f'coverage mismatch: expected {len(t)}, got {len(s)}')
    out = t.merge(s, on=['transaction_id','split'], how='left', validate='one_to_one', sort=False)
    if not np.isfinite(out[column]).all():
        raise ValueError('missing, nonfinite or split-mismatched scores')
    if not out.is_laundering.isin([0,1]).all():
        raise ValueError('nonbinary labels')
    return out


def normalize_activity(frame, train_activity, score='nll_sum'):
    """Train-only activity cutpoints; validation-only, label-free mean/std calibration."""
    out = frame.copy()
    train = np.asarray(train_activity, float)
    if not len(train) or not np.isfinite(train).all() or (train < 0).any():
        raise ValueError('invalid train activity')
    cuts = np.quantile(train, [1/3,2/3])
    out['activity_group'] = np.searchsorted(cuts, out.prior_events_total, side='left')
    if not np.isfinite(out.prior_events_total).all() or (out.prior_events_total < 0).any():
        raise ValueError('invalid activity')
    valid = out[out.split.eq('valid')]
    global_mean, global_std = valid[score].mean(), valid[score].std(ddof=0)
    if not len(valid) or not np.isfinite(global_mean):
        raise ValueError('no validation calibration rows')
    global_std = global_std if global_std > 0 else 1.0
    stats = {}
    for group in range(3):
        sample = valid.loc[valid.activity_group.eq(group),score]
        mean, std = sample.mean(), sample.std(ddof=0)
        fallback = len(sample)<2 or not np.isfinite(std) or std<=0
        if fallback: mean,std = global_mean,global_std
        mask = out.activity_group.eq(group)
        out.loc[mask,'normalized_score'] = (out.loc[mask,score]-mean)/std
        stats[str(group)] = dict(n_valid=len(sample),mean=float(mean),std=float(std),fallback=bool(fallback))
    return out, {'cutpoints':cuts.tolist(),'groups':stats}


def bootstrap(y, score, threshold, n_boot=1000, seed=2026):
    """IID transaction bootstrap, frozen validation threshold; AP handles tied scores.
    Sort once; multinomial counts from resampled indices are equivalent to resampling
    rows. Budget ties retain original row order, including repeated copies.
    """
    y, score = np.asarray(y), np.asarray(score,float)
    if len(y)!=len(score) or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(score).all() or n_boot<1:
        raise ValueError('invalid bootstrap input')
    order=np.argsort(-score,kind='stable'); y=y[order]; score=score[order]
    ends=np.r_[np.flatnonzero(score[:-1]!=score[1:]),len(y)-1]
    selected=score>=threshold; n=len(y); rng=np.random.default_rng(seed)
    keys=['test_ap','test_f1']+[f'test_{metric}_at_{f*100:g}pct' for f in BUDGETS for metric in ['precision','recall']]
    samples=np.empty((n_boot,len(keys)))
    for i in range(n_boot):
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        cumulative=np.cumsum(w); positives=np.cumsum(w*y); p=positives[-1]
        tp=positives[ends]; total=cumulative[ends]; delta=np.diff(tp,prepend=0)
        ap=np.sum(delta*np.divide(tp,total,out=np.zeros(len(tp)),where=total>0))/p if p else 0.
        hits=np.dot(w[selected],y[selected]); denom=w[selected].sum()+p
        row=[ap,2*hits/denom if denom else 0.]
        for f in BUDGETS:
            k=max(1,int(np.ceil(n*f))); j=np.searchsorted(cumulative,k)
            before=cumulative[j-1] if j else 0
            h=(positives[j-1] if j else 0)+(k-before)*y[j]
            row.extend([h/k,h/p if p else 0.])
        samples[i]=row
    return {k:{'lower':float(lo),'upper':float(hi)} for k,(lo,hi) in zip(keys,np.quantile(samples,[.025,.975],axis=0).T)}
