import numpy as np
import pandas as pd
import pytest
from Portion4.evaluation import align_scores, normalize_activity, bootstrap, evaluate_scores

def test_alignment():
    t=pd.DataFrame({'transaction_id':[2,1],'split':['valid','test'],'is_laundering':[0,1]})
    s=pd.DataFrame({'transaction_id':[1,2],'split':['test','valid'],'score':[.9,.1]})
    assert align_scores(t,s).score.tolist()==[.1,.9]
    with pytest.raises(ValueError): align_scores(t,s.iloc[:1])
    with pytest.raises(ValueError): align_scores(t,s.assign(split=['valid','test']))

def test_normalization_no_test_leakage():
    f=pd.DataFrame({'split':['valid']*6+['test']*2,'prior_events_total':[0,1,5,6,10,11,0,10],'nll_sum':[1,3,2,6,3,9,2,6]})
    a,cal=normalize_activity(f,[0,0,1,5,6,10,11,12]); f.loc[6:,'nll_sum']=1000; b,other=normalize_activity(f,[0,0,1,5,6,10,11,12]); assert cal==other; np.testing.assert_allclose(a.normalized_score[:6],b.normalized_score[:6])

def test_bootstrap_perfect():
    y=np.array([0]*100+[1]*100); s=y.astype(float); c=bootstrap(y,s,.5,30); assert c['test_ap']=={'lower':1.,'upper':1.}; assert c['test_f1']=={'lower':1.,'upper':1.}

def test_bootstrap_reproducible_and_ties():
    y=[1,0,1,0,0,1]; s=[1,1,.5,.5,.2,.1]; a=bootstrap(y,s,.5,30); assert a==bootstrap(y,s,.5,30); assert all(0<=v['lower']<=v['upper']<=1 for v in a.values())

def test_frozen_threshold():
    r=evaluate_scores([0,1],[.1,.8],[0,1],[.2,.6]); assert r['threshold']==.8 and r['test_f1']==0
