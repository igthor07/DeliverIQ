"""Fit one candidate using only the training rows of its outer fold."""
import os, warnings
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet,LogisticRegression
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import (BaggingClassifier,BaggingRegressor,RandomForestClassifier,
    RandomForestRegressor,AdaBoostClassifier,AdaBoostRegressor,GradientBoostingRegressor)
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import roc_auc_score,r2_score
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier,XGBRegressor
from src.core import preprocess,SEED

JOBS=max(1,int(os.getenv('IQ_THREADS','2')))
LINEAR=['Linear','Polynomial','Ridge','Lasso','ElasticNet']
BOTH=['Tree','Bagging','Forest','AdaBoost','XGBoost','ANN']

def families(cls):
    if cls:
        return ['Dummy','Logistic','Risk interactions','Logistic L1']+BOTH
    return ['Dummy']+LINEAR+[name+' log' for name in LINEAR]+BOTH+['Promise 90']

def val_score(y,p,cls):
    return roc_auc_score(y,p) if cls else r2_score(y,p)

def predict(pipe,X,cls):
    return pipe.predict_proba(X)[:,1] if cls else np.maximum(pipe.predict(X),0)

def tune_iter(name,X,y,cls):
    # Inner holdout for learning curves and stopping. The outer fold is untouched.
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y if cls else None)
    prep=preprocess(scale=name=='ANN')
    A=prep.fit_transform(a,c)
    B=prep.transform(b)
    curves=[]
    if name=='ANN':
        constructor=MLPClassifier if cls else MLPRegressor
        net=constructor(hidden_layer_sizes=(64,32,16),alpha=.003,random_state=SEED,batch_size=128,learning_rate_init=.002)
        center,spread=(0,1) if cls else (float(c.mean()),float(c.std(ddof=0)))
        target=c if cls else (c-center)/spread
        best=-np.inf
        for epoch in range(1,121):
            if cls:
                net.partial_fit(A,target,classes=[0,1])
            else:
                net.partial_fit(A,target)
            def score(Z,t):
                pred=net.predict_proba(Z)[:,1] if cls else center+spread*net.predict(Z)
                return val_score(t,pred,cls)
            val=score(B,d)
            curves.append(dict(step=epoch,train=score(A,c),valid=val,loss=net.loss_))
            if val>best+.0001:
                best,steps=val,epoch
            if epoch-steps>=12:
                break
        model=clone(net).set_params(max_iter=steps,tol=0,n_iter_no_change=steps+1)
        if not cls:
            model=TransformedTargetRegressor(regressor=model,transformer=StandardScaler())
        return model,curves,{'epochs':steps}
    constructor=XGBClassifier if cls else XGBRegressor
    options=dict(n_estimators=360,learning_rate=.065,tree_method='hist',subsample=.9,
        colsample_bytree=.85,min_child_weight=4,reg_lambda=4,reg_alpha=.05,gamma=0,
        n_jobs=JOBS,random_state=SEED,eval_metric='auc' if cls else 'rmse')
    # The candidate depth is selected by inner CV first, then iterations on a holdout.
    grid=GridSearchCV(Pipeline([('prep',preprocess(scale=False)),('model',constructor(**{**options,'n_estimators':100}))]),
        {'model__max_depth':[2,4]},scoring='roc_auc' if cls else 'r2',cv=3,n_jobs=1,refit=False,error_score='raise')
    grid.fit(a,c)
    depth=grid.best_params_['model__max_depth']
    trial=constructor(**options,max_depth=depth,early_stopping_rounds=20)
    trial.fit(A,c,eval_set=[(A,c),(B,d)],verbose=False)
    ev=trial.evals_result()
    key=options['eval_metric']
    steps=trial.best_iteration+1
    for j,(u,v) in enumerate(zip(ev['validation_0'][key],ev['validation_1'][key])):
        curves.append(dict(step=j+1,train=u,valid=v))
    options.update(n_estimators=steps,max_depth=depth)
    return constructor(**options),curves,{'iterations':steps,'depth':depth,'cv':grid.best_score_}

def fit(name,X,y,cls=False):
    base=name.removesuffix(' log')
    rich=base not in ['Dummy','Linear','Logistic','Polynomial']
    scale=base not in BOTH+['Promise 90'] or base=='ANN'
    prep=preprocess(rich,scale,base=='Polynomial')
    grid={}
    info={}
    curves=[]
    if base=='Dummy':
        model=DummyClassifier(strategy='prior') if cls else DummyRegressor()
    elif base in LINEAR:
        model={'Linear':LinearRegression(),'Polynomial':Ridge(alpha=10),
               'Ridge':Ridge(alpha=10),'Lasso':Lasso(alpha=.015,max_iter=15000),
               'ElasticNet':ElasticNet(alpha=.015,l1_ratio=.4,max_iter=15000)}[base]
        if base in ['Ridge','Lasso','ElasticNet']:
            grid={'alpha':[1.,10.,50.] if base=='Ridge' else ([.0005,.002] if name.endswith(' log') else [.01,.05])}
    elif base in ['Logistic','Risk interactions','Logistic L1']:
        model=LogisticRegression(penalty='l1' if base=='Logistic L1' else 'l2',
            solver='liblinear',random_state=SEED,max_iter=1500)
        if rich:
            grid={'C':[.05,.2,1.]}
    elif base=='Tree':
        model=(DecisionTreeClassifier if cls else DecisionTreeRegressor)(min_samples_leaf=10,random_state=SEED)
        grid={'max_depth':[3,5,8,12]}
    elif base in ['Bagging','Forest']:
        constructor=(BaggingClassifier if cls else BaggingRegressor) if base=='Bagging' else (RandomForestClassifier if cls else RandomForestRegressor)
        kwargs={} if base=='Bagging' else {'min_samples_leaf':4,'max_features':.8}
        model=constructor(n_estimators=85,bootstrap=True,oob_score=True,random_state=SEED,n_jobs=JOBS,**kwargs)
    elif base=='AdaBoost':
        tree=(DecisionTreeClassifier if cls else DecisionTreeRegressor)(max_depth=1 if cls else 4,min_samples_leaf=8,random_state=SEED)
        model=(AdaBoostClassifier if cls else AdaBoostRegressor)(estimator=tree,learning_rate=.12,random_state=SEED)
        grid={'n_estimators':[35,80,140]}
    elif base in ['ANN','XGBoost']:
        model,curves,info=tune_iter(base,X,y,cls)
    elif base=='Promise 90':
        model=GradientBoostingRegressor(loss='quantile',alpha=.90,n_estimators=230,min_samples_leaf=12,
                   learning_rate=.05,max_depth=3,random_state=SEED)
    else:
        raise ValueError(base)
    if name.endswith(' log'):
        model=TransformedTargetRegressor(regressor=model,func=np.log1p,inverse_func=np.expm1)
        grid={'regressor__'+k:v for k,v in grid.items()}
    pipe=Pipeline([('prep',prep),('model',model)])
    if grid:
        search=GridSearchCV(pipe,{'model__'+k:v for k,v in grid.items()},cv=3,
            scoring='roc_auc' if cls else 'r2',n_jobs=1,return_train_score=True,error_score='raise')
        search.fit(X,y)
        pipe=search.best_estimator_
        info.update(search.best_params_)
        info['cv']=search.best_score_
        curves=[dict(step=next(iter(p.values())),train=u,valid=v) for p,u,v in zip(
            search.cv_results_['params'],search.cv_results_['mean_train_score'],search.cv_results_['mean_test_score'])]
    else:
        with warnings.catch_warnings():
            if base=='ANN':
                warnings.simplefilter('ignore',ConvergenceWarning)
            pipe.fit(X,y)
    return pipe,info,curves
