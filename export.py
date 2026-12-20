import joblib
from src.core import *
from src.models import predict
if not (MOD/'ready.txt').exists() or (MOD/'ready.txt').read_text()!=fingerprint():
    raise RuntimeError('Inputs or model code changed. Run full training first.')
_,test,sample=load()
m,q=[predict(joblib.load(MOD/(k+'.joblib')),test[FEATURES],k=='low_rating') for k in TARGETS]
SUB.mkdir(exist_ok=True)
print(submit(sample,test.id,m,q,SUB/'submission.csv').head())
