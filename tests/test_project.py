import numpy as np
import pandas as pd
import pytest
from src.core import *
from src.models import fit,predict

def test_inputs():
    train,test,sample=load()
    assert train.weather.isna().sum()==116
    assert test.weather.isna().sum()==39
    assert set(train.multiple_deliveries)=={0,1,2}
    assert train.low_rating.sum()==1445
    assert not set(FEATURES)&set(TARGETS+['id'])

def test_unseen():
    t,_,_=load()
    prep=preprocess()
    a=prep.fit_transform(t.iloc[:240][FEATURES])
    x=pd.DataFrame([{**DEMO,'weather':'Hail','rider_rating':np.nan}])
    b=prep.transform(x)
    assert b.shape==(1,a.shape[1]) and np.isfinite(b).all()
    assert engineer(x).road_km.iloc[0]==24

def test_negative_scores():
    assert leaderboard(-.1,.3)==0
    assert leaderboard(.86,.90)==pytest.approx(83)

def test_submission(tmp_path):
    _,test,sample=load()
    path=tmp_path/'t.csv'
    submit(sample,test.id,np.ones(len(test)),np.full(len(test),.55),path)
    for m,q,ids in [(1,2,test.id),(1,.2,test.id[::-1]),(-1,.2,test.id),(np.nan,.2,test.id)]:
        with pytest.raises(ValueError):
            submit(sample,ids,m,q,path)

def test_saved_models():
    if not (MOD/'ready.txt').exists():
        pytest.skip('Run full training for artifact checks')
    import joblib
    t,test,sample=load()
    for k in TARGETS+['promise']:
        model=joblib.load(MOD/(k+'.joblib'))
        x=pd.DataFrame([DEMO,{**DEMO,'vehicle':'motorbike'}])
        p=predict(model,x,k=='low_rating')
        assert np.isfinite(p).all() and (p>=0).all()
        assert p[0]==pytest.approx(predict(model,x.iloc[:1],k=='low_rating')[0],abs=1e-4)
        if k=='low_rating':
            assert (p<=1).all()
    sub=pd.read_csv(SUB/'submission.csv')
    assert sub.id.equals(sample.id) and list(sub)==list(sample)
    assert sub.low_rating.between(0,1).all()
    folds=pd.read_csv(REP/'folds.csv')
    assert folds.groupby(['task','model']).size().eq(5).all()
