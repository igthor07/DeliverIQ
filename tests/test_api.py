from fastapi.testclient import TestClient
from api import app
from src.core import DEMO,MOD
import pytest,pyarrow
client=TestClient(app)
def test_compat():
    assert pyarrow.__version__=='18.1.0'
    assert client.post('/api/predict',json=[{**DEMO,'delivery_min':12}]).status_code==422
    assert client.post('/api/predict',json=[{**DEMO,'distance_km':-1}]).status_code==422
    assert client.get('/api/files/requirements.txt').status_code==404
    assert 'DeliverIQ' in client.get('/').text

@pytest.mark.skipif(not (MOD/'ready.txt').exists(),reason='Run training first')
def test_dashboard():
    assert client.get('/api/health').json()['training_rows']==4000
    body=client.get('/api/dashboard').json()
    assert len(body['orders'])==4000 and len(body['tests'])==6
    assert body['missing']['weather']==[116,39]
    assert body['meta']['chosen']['delivery_min']
    result=client.post('/api/predict',json=[DEMO,{**DEMO,'vehicle':'motorbike'}]).json()
    assert len(result)==2
    for row in result:
        assert 0<=row['risk']<=1 and row['promise']>=row['minutes']>=0
    assert len(client.get('/api/files/submission.csv').text.splitlines())==1501
