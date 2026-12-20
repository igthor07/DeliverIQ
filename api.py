"""Local, read-only FastAPI service for the production React build."""
import json
from pathlib import Path
from functools import lru_cache
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from src.core import ROOT, MOD, REP, SUB, FEATURES, DEMO, TARGETS, NUM, CATS, load, fingerprint
from src.models import predict as score
from src.analysis import PAIRS

app=FastAPI(title='DeliverIQ',version='2.0',docs_url=None,redoc_url=None)
app.add_middleware(GZipMiddleware,minimum_size=1024)

class Order(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    city: Literal['Mumbai','Delhi','Hyderabad','Bengaluru','Pune']
    distance_km: float = Field(gt=0,le=50)
    restaurant_prep_min: int = Field(ge=1,le=120)
    items: int = Field(ge=1,le=50)
    order_hour: int = Field(ge=0,le=23)
    weekday: Literal['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    weather: Literal['Clear','Rain','Cloudy','Fog','Storm','Unknown']
    traffic: Literal['Low','Medium','High','Jam']
    rider_rating: float = Field(ge=1,le=5)
    rider_experience_months: int = Field(ge=0,le=240)
    vehicle: Literal['motorbike','scooter','e-bike','bicycle']
    festival_day: Literal[0,1]
    multiple_deliveries: Literal[0,1,2]
    restaurant_rating: float = Field(ge=1,le=5)

def records(df):
    # Pandas maps missing numeric cells to JSON null. No NaN reaches the browser.
    return json.loads(df.to_json(orient='records',double_precision=12))

@lru_cache(maxsize=1)
def state():
    if not (MOD/'ready.txt').is_file() or (MOD/'ready.txt').read_text().strip()!=fingerprint():
        raise HTTPException(503,'Run docker compose up --build after training or data changes.')
    raw,test,_=load()
    oof=pd.read_csv(REP/'oof.csv')
    if not oof.id.equals(raw.id):
        raise HTTPException(503,'Validation order IDs do not match training data')
    oof['weather']=oof.weather.fillna('Unknown')
    meta=json.loads((REP/'report.json').read_text())
    reports={name:records(pd.read_csv(REP/(name+'.csv'))) for name in
        ['metrics','folds','curves','importance','segments','quality']}
    tests=records(pd.read_csv(REP/'tests.csv',float_precision='round_trip'))
    for testrow in tests:
        key,u,v=PAIRS[testrow['comparison']]
        testrow.update(field=key,first=u,second=v)
        for k in ['p','holm_p']:
            testrow[k]=float(testrow[k])
    limits={k:[float(raw[k].min()),float(raw[k].max())] for k in NUM}
    body=dict(meta=meta,orders=records(oof),tests=tests,limits=limits,demo=DEMO,
        missing={k:[int(raw[k].isna().sum()),int(test[k].isna().sum())] for k in FEATURES},
        card=(REP/'model_card.md').read_text(encoding='utf-8'),**reports)
    pipes=[joblib.load(MOD/(k+'.joblib')) for k in TARGETS+['promise']]
    return body,pipes

@app.get('/api/health')
def health():
    body,_=state()
    return {'status':'ready','version':body['meta']['version'],'training_rows':len(body['orders'])}

@lru_cache(maxsize=1)
def snapshot():
    return JSONResponse(state()[0],headers={'Cache-Control':'no-store'})

@app.get('/api/dashboard')
def dashboard():
    # Pass a new response to gzip middleware for each request.
    from fastapi import Response
    return Response(content=snapshot().body,media_type='application/json',headers={'Cache-Control':'no-store'})

@app.post('/api/predict')
def predict(orders:list[Order]):
    if not 1<=len(orders)<=16:
        raise HTTPException(422,'Provide 1 to 16 orders')
    body,pipes=state()
    x=pd.DataFrame([row.model_dump() for row in orders])[FEATURES]
    t,q,upper=[score(pipe,x,i==1) for i,pipe in enumerate(pipes)]
    if not np.isfinite([t,q,upper]).all() or not ((0<=q)&(q<=1)).all():
        raise HTTPException(503,'Invalid model output')
    result=[]
    for n,row in enumerate(orders):
        outside=[k for k,(lo,hi) in body['limits'].items() if not lo<=getattr(row,k)<=hi]
        result.append(dict(minutes=float(t[n]),risk=float(q[n]),
            promise=int(np.ceil(max(t[n],upper[n]))),outside=outside))
    return result

EXPORTS={p.name:p for p in [SUB/'submission.csv',REP/'metrics.csv',REP/'model_card.md',
    REP/'diagnostics.png',REP/'calibration.png',REP/'delivery_min_tree.png',
    REP/'low_rating_tree.png',REP/'tests.csv',REP/'segments.csv',REP/'business_insights.md']}
@app.get('/api/files/{filename}')
def export(filename:str):
    path=EXPORTS.get(filename)
    if not path or not path.is_file():
        raise HTTPException(404,'No such report')
    return FileResponse(path,filename=filename,content_disposition_type='inline' if filename.endswith('.png') else 'attachment')

# Use the compiled UI baked into the image. The host project mount cannot hide it.
ui=Path('/opt/iq-ui')
if ui.is_dir():
    app.mount('/',StaticFiles(directory=str(ui),html=True),name='dashboard')
