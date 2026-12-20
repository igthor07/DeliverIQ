"""Run with auto, baseline or full. All model selection uses the training file only."""
import sys, io, json, time, platform
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import joblib, sklearn
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
    mean_absolute_error,root_mean_squared_error,r2_score,average_precision_score,brier_score_loss,
    mean_pinball_loss,ConfusionMatrixDisplay,RocCurveDisplay,PrecisionRecallDisplay)
from sklearn.calibration import CalibrationDisplay
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.tree import plot_tree
from src.core import *
from src.models import fit,families,predict
from src.analysis import report

def metrics(y,p,cls):
    if not cls:
        return dict(R2=r2_score(y,p),RMSE=root_mean_squared_error(y,p),MAE=mean_absolute_error(y,p))
    z=p>=.5
    return dict(AUC=roc_auc_score(y,p),accuracy=accuracy_score(y,z),precision=precision_score(y,z,zero_division=0),
        recall=recall_score(y,z,zero_division=0),F1=f1_score(y,z,zero_division=0),
        AP=average_precision_score(y,p),Brier=brier_score_loss(y,p))

def diagnostics(t,m,q,cut):
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    a,b,c,d,e,g=axes.ravel()
    a.scatter(t.delivery_min,m,s=4,alpha=.35)
    a.plot([0,t.delivery_min.max()],[0,t.delivery_min.max()],'k--')
    a.set(xlabel='Observed minutes',ylabel='Predicted minutes')
    b.scatter(m,t.delivery_min-m,s=4,alpha=.3)
    b.axhline(0,c='k')
    b.set(xlabel='Fitted minutes',ylabel='Actual minus predicted')
    c.hist(t.delivery_min-m,bins=45)
    c.set(xlabel='Residual minutes',ylabel='Orders')
    ConfusionMatrixDisplay.from_predictions(t.low_rating,q>=cut,ax=d,colorbar=False)
    RocCurveDisplay.from_predictions(t.low_rating,q,ax=e)
    PrecisionRecallDisplay.from_predictions(t.low_rating,q,ax=g)
    fig.savefig(REP/'diagnostics.png')
    plt.close(fig)
    CalibrationDisplay.from_predictions(t.low_rating,q,n_bins=10,strategy='quantile')
    plt.savefig(REP/'calibration.png',bbox_inches='tight')
    plt.close()

def run(mode):
    if mode not in ['baseline','auto','full']:
        raise ValueError('Use baseline, auto or full')
    for directory in [REP,SUB,MOD]:
        directory.mkdir(exist_ok=True,parents=True)
    sig=fingerprint()
    marker=MOD/'ready.txt'
    if mode=='auto' and marker.exists() and marker.read_text()==sig and all((MOD/(k+'.joblib')).exists() for k in TARGETS+['promise']) and all((REP/p).exists() for p in ['metrics.csv','oof.csv','model_card.md','curves.csv','importance.csv','report.json','diagnostics.png','segments.csv','tests.csv','folds.csv','errors.csv','all_predictions.csv','business_insights.md','quality.csv','calibration.png','delivery_min_tree.png','low_rating_tree.png']) and (SUB/'submission.csv').exists():
        print('Reusing fitted pipelines')
        return
    t,test,sample=load()
    X=t[FEATURES]
    Z=test[FEATURES]
    base=[predict(fit(name,X,t[y],bool(i))[0],Z,bool(i)) for i,(name,y) in enumerate(zip(['Linear','Logistic'],TARGETS))]
    submit(sample,test.id,*base,SUB/'baseline.csv')
    print('Baseline CSV ready',flush=True)
    if mode=='baseline':
        return
    marker.unlink(missing_ok=True)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,t.low_rating))
    raw=[]; curves=[]; pooled=[]; importance=[]; estimates={}; predictions={}; chosen={}
    for task,cls in zip(TARGETS,[False,True]):
        y=t[task]
        main='AUC' if cls else 'R2'
        for name in families(cls):
            print(task,name,flush=True)
            p=np.zeros(len(X))
            for fold,(a,b) in enumerate(folds,1):
                tick=time.perf_counter()
                pipe,params,hist=fit(name,X.iloc[a],y.iloc[a],cls)
                elapsed=time.perf_counter()-tick
                tick=time.perf_counter()
                p[b]=predict(pipe,X.iloc[b],cls)
                latency=(time.perf_counter()-tick)*1e6/len(b)
                train_score=metrics(y.iloc[a],predict(pipe,X.iloc[a],cls),cls)[main]
                model=pipe[-1]
                result=metrics(y.iloc[b],p[b],cls)
                buf=io.BytesIO()
                joblib.dump(pipe,buf)
                meta=dict(task=task,model=name,fold=fold)
                raw.append(dict(**meta,**result,train=train_score,gap=train_score-result[main],seconds=elapsed,
                    us_per_row=latency,KiB=buf.tell()/1024,OOB=getattr(model,'oob_score_',np.nan),parameters=str(params)))
                curves.extend([{**meta,**row} for row in hist])
                if name in ['Forest','Tree','Linear','Logistic','Ridge','Lasso','ElasticNet','Risk interactions']:
                    names=pipe[0][-1].get_feature_names_out()
                    values=model.feature_importances_ if hasattr(model,'feature_importances_') else model.coef_.ravel()
                    importance.extend([{**meta,'feature':k,'weight':v,'method':'split' if hasattr(model,'feature_importances_') else 'coefficient'} for k,v in zip(names,values)])
                    if name=='Tree' and fold==1:
                        plt.figure(figsize=(21,8))
                        plot_tree(model,feature_names=list(names),max_depth=3,filled=True,fontsize=8)
                        plt.savefig(REP/(task+'_tree.png'),bbox_inches='tight')
                        plt.close()
                if name=='Forest':
                    imp=permutation_importance(pipe,X.iloc[b],y.iloc[b],scoring='roc_auc' if cls else 'r2',n_repeats=3,random_state=SEED)
                    importance.extend([{**meta,'feature':k,'weight':v,'method':'permutation'} for k,v in zip(FEATURES,imp.importances_mean)])
            scores=metrics(y,p,cls)
            pooled.append(dict(task=task,model=name,**scores,contribution=50*max(0,2*scores[main]-1 if cls else scores[main])))
            estimates[(task,name)]=p
            pd.DataFrame(raw).to_csv(REP/'folds.csv',index=False)
        winner=max([r for r in pooled if r['task']==task and r['model'] not in ['Promise 90','Dummy']],key=lambda r:r[main])
        chosen[task]=winner['model']
    params={}
    for task in TARGETS+['promise']:
        cls=task=='low_rating'
        pipe,info,_=fit(chosen.get(task,'Promise 90'),X,t.low_rating if cls else t.delivery_min,cls)
        params[task]=str(info)
        joblib.dump(pipe,MOD/(task+'.joblib'))
        predictions[task]=predict(joblib.load(MOD/(task+'.joblib')),Z,cls)
    submit(sample,test.id,predictions['delivery_min'],predictions['low_rating'],SUB/'submission.csv')
    table=pd.DataFrame(raw).groupby(['task','model']).agg({k:['mean','std'] for k in pd.DataFrame(raw).select_dtypes('number') if k!='fold'})
    table.columns=['_'.join(x) for x in table.columns]
    table.reset_index().merge(pd.DataFrame(pooled),on=['task','model']).to_csv(REP/'metrics.csv',index=False)
    pd.DataFrame(importance).to_csv(REP/'importance.csv',index=False)
    pd.DataFrame(curves).to_csv(REP/'curves.csv',index=False)
    pd.DataFrame({task+'__'+name:p for (task,name),p in estimates.items()}).assign(id=t.id).to_csv(REP/'all_predictions.csv',index=False)
    m,q=[estimates[(k,chosen[k])] for k in TARGETS]
    promise=np.ceil(np.maximum(m,estimates[('delivery_min','Promise 90')]))
    oof=t.assign(expected=m,probability=q,promise=promise,residual=t.delivery_min-m,covered=t.delivery_min<=promise,buffer=promise-m)
    oof.to_csv(REP/'oof.csv',index=False)
    cut=max(np.arange(.05,.96,.01),key=lambda v:f1_score(t.low_rating,q>=v))
    regress=metrics(t.delivery_min,m,False); risk=metrics(t.low_rating,q,True)
    info=dict(chosen=chosen,tuning=params,threshold=round(float(cut),2),score=leaderboard(regress['R2'],risk['AUC']),
        regression=regress,classification=risk,coverage=float(oof.covered.mean()),buffer=float(oof.buffer.mean()),
        pinball=float(mean_pinball_loss(t.delivery_min,promise,alpha=.9)),training_utc=datetime.now(timezone.utc).isoformat(),
        version=sig[:12],fingerprint=sig,python=platform.python_version(),sklearn=sklearn.__version__,seed=SEED)
    (REP/'report.json').write_text(json.dumps(info,indent=2,default=float))
    diagnostics(t,m,q,info['threshold'])
    report(oof,info)
    pd.DataFrame([dict(time=info['training_utc'],**chosen,local=info['score'],public='',notes='Local run only. Enter portal score after upload.')]).to_csv(SUB/'history.csv',mode='a',index=False,header=not (SUB/'history.csv').exists())
    marker.write_text(sig)
    print('Pipelines saved. Local estimate:',info['score'])

if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'full')
