"""Repeat the two portable reference fits using NumPy and compare all predictions."""
import json
import numpy as np
import pandas as pd
from src.core import ROOT,load,leaderboard,submit
from sklearn.metrics import roc_auc_score,r2_score,mean_absolute_error,root_mean_squared_error
from scipy.special import expit
from threadpoolctl import threadpool_limits

def design(df,extended):
    r=df.fillna({'weather':'Unknown'})
    columns=[np.ones(len(df))]
    for k in 'distance_km restaurant_prep_min items order_hour rider_rating rider_experience_months festival_day multiple_deliveries restaurant_rating'.split():
        columns.append(r[k].values)
    def indicators(k,levels):
        return [(r[k]==v).values.astype(float) for v in levels.split()]
    road=indicators('traffic','Medium High Jam')
    vehicles=indicators('vehicle','scooter e-bike bicycle')
    sky=indicators('weather','Cloudy Rain Storm Fog Unknown')
    columns+=indicators('city','Delhi Hyderabad Bengaluru Pune')+indicators('weekday','Tue Wed Thu Fri Sat Sun')+road+vehicles+sky
    if extended:
        columns.append(r.order_hour.isin([12,13,14,20,21,22]))
        columns+=[r.distance_km*z for z in road+vehicles+sky]
        x=r.rider_experience_months
        columns += [x.clip(upper=12),x<6,x>=24]
        columns += [r.distance_km*u*v for u in road for v in vehicles]
    return np.column_stack(columns).astype(float)

def reference_fit(X,y,c,Z,extended):
    I=np.eye(X.shape[1])
    I[0,0]=0
    coef=np.linalg.solve(X.T@X+(5 if extended else 0)*I,X.T@y)
    w=np.zeros(len(coef))
    L=(6 if extended else 1)*I
    for _ in range(25):
        p=expit(np.clip(X@w,-35,35))
        step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+L,X.T@(c-p)-L@w)
        w+=step
        if max(abs(step))<1e-8:
            break
    return np.maximum(0,Z@coef),expit(Z@w)

def run():
    t,test,sample=load()
    path=ROOT/'reference/results'
    path.mkdir(parents=True,exist_ok=True)
    fold=t.groupby('low_rating').cumcount().to_numpy()%5
    y,c=t.delivery_min.to_numpy(),t.low_rating.to_numpy()
    for ext,file in [(False,'baseline'),(True,'submission')]:
        X,Z=design(t,ext),design(test,ext)
        m,q=np.empty(len(t)),np.empty(len(t))
        for j in range(5):
            a=fold!=j
            m[~a],q[~a]=reference_fit(X[a],y[a],c[a],X[~a],ext)
        r2,auc=r2_score(y,m),roc_auc_score(c,q)
        score=leaderboard(r2,auc)
        print(file,'R2',r2,'AUC',auc,'MAE',mean_absolute_error(y,m),'RMSE',root_mean_squared_error(y,m),'local',score)
        assert abs(score-(79.83951491 if ext else 76.48973105))<.00001
        pred,prob=reference_fit(X,y,c,Z,ext)
        original=path/(file+'.csv')
        if original.exists():
            saved=pd.read_csv(original)
            assert np.allclose(saved.delivery_min,pred,rtol=0,atol=.00001)
            assert np.allclose(saved.low_rating,prob,rtol=0,atol=.000001)
        submit(sample,test.id,pred,prob,path/(file+'_replayed.csv'))

if __name__=='__main__':
    with threadpool_limits(1):
        run()
