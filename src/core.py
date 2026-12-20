"""Shared input contract. No outcome data is used to transform a new order."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, PolynomialFeatures

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/'data/raw'
REP = ROOT/'reports'
MOD = ROOT/'models'
SUB = ROOT/'submissions'
FEATURES = 'city distance_km restaurant_prep_min items order_hour weekday weather traffic rider_rating rider_experience_months vehicle festival_day multiple_deliveries restaurant_rating'.split()
TARGETS = ['delivery_min','low_rating']
CATS = 'city weekday weather traffic vehicle'.split()
NUM = [c for c in FEATURES if c not in CATS]
SEED = 42
DEMO = dict(zip(FEATURES,['Bengaluru',6.,15,3,21,'Fri','Rain','Jam',4.4,30,'bicycle',0,0,4.]))
TRAFFIC = ['Low','Medium','High','Jam']
EXTRA = ['peak','bad_weather','road_km','early_months','weekend','festival_peak','hour_sin','hour_cos','prep_per_item']
LEVELS = {'traffic':TRAFFIC[1:], 'vehicle':['bicycle','e-bike','scooter'], 'weather':['Cloudy','Fog','Storm','Rain','Unknown']}
for column, values in LEVELS.items():
    EXTRA.extend('km_'+value for value in values)
EXTRA += ['stress_km','bike_jam_km']

def paths():
    result = []
    for name in ['train','test','sample_submission']:
        candidates = [RAW/(p+name+'.csv') for p in ['deliveriq_','']]
        matches = [f for f in candidates if f.exists()]
        if len(matches)!=1:
            raise FileNotFoundError(f'Place exactly one {name}.csv or deliveriq_{name}.csv inside data/raw')
        result.append(matches[0])
    return result

def fingerprint():
    h = hashlib.sha256()
    for path in paths()+[ROOT/'train.py',ROOT/'requirements.txt']+sorted((ROOT/'src').glob('*.py')):
        h.update(path.read_bytes())
    return h.hexdigest()

def load():
    train,test,sample = [pd.read_csv(f) for f in paths()]
    for df,n,cols in [(train,4000,['id']+FEATURES+TARGETS),(test,1500,['id']+FEATURES),(sample,1500,['id']+TARGETS)]:
        if len(df)!=n or set(df)!=set(cols) or not df.id.is_unique or df.id.isna().any():
            raise ValueError(f'Unexpected shape, IDs or columns: {df.shape}')
    if not test.id.equals(sample.id) or set(train.id)&set(test.id):
        raise ValueError('ID mismatch between official files')
    if not train.low_rating.isin([0,1]).all() or not train.delivery_min.ge(0).all():
        raise ValueError('Invalid labels')
    return train,test,sample

def clean(df):
    d = df[FEATURES].copy()
    for k in CATS:
        d[k]=d[k].str.strip().replace('',np.nan)
    for k in NUM:
        d[k]=pd.to_numeric(d[k],errors='coerce').replace([np.inf,-np.inf],np.nan)
        d.loc[d[k]<0,k]=np.nan
    for k,lo,hi in [('order_hour',0,23),('rider_rating',1,5),('restaurant_rating',1,5),('items',1,np.inf)]:
        d.loc[~d[k].between(lo,hi),k]=np.nan
    return d

def engineer(df):
    d=clean(df)
    d['weather']=d.weather.fillna('Unknown')
    d['peak']=d.order_hour.isin([12,13,14,20,21,22]).astype(int)
    d['bad_weather']=d.weather.isin(['Storm','Rain','Fog']).astype(int)
    d['road_km']=d.distance_km*d.traffic.map(dict(zip(TRAFFIC,range(1,5))))
    d['early_months']=d.rider_experience_months.clip(upper=12)
    d['band']=pd.cut(d.rider_experience_months,[-1,5,11,23,np.inf],labels=['new','junior','regular','senior']).astype(object)
    d['weekend']=d.weekday.isin(['Sat','Sun']).astype(int)
    d['festival_peak']=d.peak*d.festival_day
    d['hour_sin']=np.sin(d.order_hour*np.pi/12)
    d['hour_cos']=np.cos(d.order_hour*np.pi/12)
    d['prep_per_item']=d.restaurant_prep_min/d['items']
    for k,levels in LEVELS.items():
        for value in levels:
            d['km_'+value]=d.distance_km*d[k].eq(value)
    d['stress_km']=d.road_km*d.bad_weather
    d['bike_jam_km']=d.km_bicycle*d.traffic.eq('Jam')
    return d

def preprocess(rich=True,scale=True,poly=False):
    numerical=[SimpleImputer(strategy='median')]
    if scale:
        numerical.append(StandardScaler())
    if poly:
        numerical.extend([PolynomialFeatures(degree=2,include_bias=False),StandardScaler()])
    categorical=make_pipeline(SimpleImputer(strategy='constant',fill_value='Unknown'),
        OneHotEncoder(handle_unknown='ignore',sparse_output=False,drop='first' if scale else None))
    ct=ColumnTransformer([('num',make_pipeline(*numerical),NUM+(EXTRA if rich else [])),
                          ('cat',categorical,CATS+(['band'] if rich else []))],
                         verbose_feature_names_out=False)
    return make_pipeline(FunctionTransformer(engineer if rich else clean,validate=False),ct)

def submit(sample,ids,m,q,path):
    out=pd.DataFrame({'id':np.asarray(ids),'delivery_min':m,'low_rating':q})
    if list(out)!=['id']+TARGETS or len(out)!=1500 or not out.id.is_unique or not out.id.equals(sample.id):
        raise ValueError('Incorrect ID order, number of rows or header')
    if not np.isfinite(out.to_numpy()).all() or not out.delivery_min.ge(0).all() or not out.low_rating.between(0,1).all():
        raise ValueError('Invalid predictions')
    out.to_csv(path,index=False,float_format='%.10g')
    return out

def leaderboard(r2,auc):
    return 50*max(0,r2)+50*max(0,2*auc-1)
