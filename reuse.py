"""Copy compatible artifacts from a user-selected read-only V1 folder on first run."""
import json,hashlib,shutil,sys
from pathlib import Path
from src.core import ROOT,MOD,REP,SUB,paths,fingerprint

old=Path('/previous')
def skip(why):
    print('Reuse skipped:',why,'· train auto will check V2 or fit locally.')
    sys.exit(0)
if not old.is_dir():
    skip('V1 not mounted')
if any(p.exists() and any(p.iterdir()) for p in [MOD,SUB,REP]):
    skip('existing V2 outputs preserved')
try:
    meta=json.loads((old/'reports/report.json').read_text())
    original=(old/'models/ready.txt').read_text().strip()
    needed=['models/'+name+'.joblib' for name in ['delivery_min','low_rating','promise']]
    needed+=['reports/'+name for name in ['metrics.csv','folds.csv','curves.csv','importance.csv','oof.csv','report.json','segments.csv','errors.csv','tests.csv','quality.csv','all_predictions.csv','model_card.md','diagnostics.png','calibration.png','business_insights.md','delivery_min_tree.png','low_rating_tree.png']]
    needed+=['submissions/baseline.csv','submissions/submission.csv']
    if not all((old/x).is_file() for x in needed):
        skip('incomplete V1 outputs')
    if original!=meta['fingerprint'] or meta['sklearn']!='1.5.2':
        skip('inconsistent version')
    order=paths()+[ROOT/'train.py',ROOT/'requirements.txt']+sorted((ROOT/'src').glob('*.py'))
    oldreq=(old/'requirements.txt').read_bytes()
    def normalized(buf):
        return [line.strip() for line in buf.decode().splitlines() if line.strip() and not line.lower().startswith('pyarrow')]
    if normalized(oldreq)!=normalized((ROOT/'requirements.txt').read_bytes()):
        skip('ML dependencies changed')
    allowed={fingerprint()}
    for req in [oldreq,(ROOT/'requirements.txt').read_bytes()]:
        digest=hashlib.sha256()
        for p in order:
            raw=(old/p.relative_to(ROOT)).read_bytes()
            if p.name=='requirements.txt':
                raw=req
            elif raw!=p.read_bytes():
                skip('source or CSV differs: '+p.name)
            digest.update(raw)
        allowed.add(digest.hexdigest())
    if original not in allowed:
        skip('V1 fingerprint differs')
except (OSError,ValueError,KeyError) as exc:
    skip(str(exc))
for rel in needed+['submissions/history.csv']:
    if (old/rel).is_file():
        (ROOT/rel).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(old/rel,ROOT/rel)
(MOD/'reused_from.txt').write_text(original)
(MOD/'ready.txt').write_text(fingerprint())
print('Reused compatible model pipelines, reports and CSVs. Original folder was mounted read-only.')
