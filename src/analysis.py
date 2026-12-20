from scipy import stats
import numpy as np
import pandas as pd
from src.core import REP,engineer,NUM

PAIRS={'Rain vs clear':('weather','Rain','Clear'),'Bicycle vs motorbike':('vehicle','bicycle','motorbike'),
       'Peak vs off-peak':('peak',1,0),'Festival vs ordinary':('festival_day',1,0),
       'Jam vs low':('traffic','Jam','Low'),'Long vs short (6 km)':('long',1,0)}

def compare(frame,label):
    field,u,v=PAIRS[label]
    groups=frame.assign(peak=frame.order_hour.isin([12,13,14,20,21,22]).astype(int),long=(frame.distance_km>=6).astype(int))
    data=groups[groups[field].isin([u,v])].copy()
    first=data.loc[data[field]==u,'delivery_min']
    second=data.loc[data[field]==v,'delivery_min']
    if min(len(first),len(second))<5 or first.var()+second.var()==0:
        return data,field,None
    test=stats.ttest_ind(first,second,equal_var=False)
    ci=test.confidence_interval()
    diff=first.mean()-second.mean()
    return data,field,dict(A=str(u),B=str(v),nA=len(first),nB=len(second),minutes=diff,percent=100*diff/second.mean(),
        t=test.statistic,df=test.df,p=test.pvalue,low=ci.low,high=ci.high,
        standardized=diff/np.sqrt((first.var()+second.var())/2))

def quality(t):
    result=pd.DataFrame({'type':t.dtypes.astype(str),'distinct':t.nunique(),'missing':t.isna().sum(),'missing_pct':100*t.isna().mean()})
    for k in NUM+['delivery_min']:
        a,b=t[k].quantile([.25,.75])
        result.loc[k,'outside_fences']=((t[k]<a-1.5*(b-a))|(t[k]>b+1.5*(b-a))).sum()
    return result

def report(d,r):
    from statsmodels.stats.multitest import multipletests
    quality(d.iloc[:,:17]).to_csv(REP/'quality.csv')
    tests=pd.DataFrame([{'comparison':k,**compare(d,k)[2]} for k in PAIRS])
    tests['holm_p']=multipletests(tests.p,method='holm')[1]
    tests.to_csv(REP/'tests.csv',index=False)
    insights=[f"{row.comparison} — {row.minutes:+.2f} minutes (95% CI {row.low:.2f} to {row.high:.2f}, group sizes {row.nA} and {row.nB})." for row in tests.itertuples()]
    insights.append(f"Each 100 historical orders include roughly {100*d.low_rating.mean():.1f} low ratings. Median time is {d.delivery_min.median():.1f} min versus a 90th percentile of {d.delivery_min.quantile(.9):.1f} min.")
    (REP/'business_insights.md').write_text('# Order comparisons\n\n'+'\n\n'.join(insights)+'\n\nUse differences for planning and experimentation. Observational contrasts may reflect city, traffic, distance or rider assignment. Intervals are per comparison. See tests.csv for Holm-adjusted p-values.',encoding='utf8')
    errors=d.assign(absolute=d.residual.abs(),miss=(d.low_rating==1)&(d.probability<r['threshold']),
        false_alert=(d.low_rating==0)&(d.probability>=r['threshold']),peak=engineer(d).peak,
        distance_band=pd.cut(d.distance_km,[0,3,6,10,np.inf],include_lowest=True))
    errors.sort_values('absolute',ascending=False).to_csv(REP/'errors.csv',index=False)
    slices=[]
    for k in ['city','traffic','weather','vehicle','peak','distance_band']:
        for group,g in errors.groupby(k,observed=True,dropna=False):
            slices.append(dict(feature=k,level=group,n=len(g),MAE=g.absolute.mean(),bias=g.residual.mean(),
                coverage=g.covered.mean(),buffer=g.buffer.mean(),missed=g.miss.sum(),false_alerts=g.false_alert.sum(),
                recall=1-g.miss.sum()/max(1,g.low_rating.sum()) if g.low_rating.sum() else np.nan))
    pd.DataFrame(slices).to_csv(REP/'segments.csv',index=False)
    text=f"""# DeliverIQ · model card {r['version']}

Trained {r['training_utc']} UTC · seed 42 · Python {r['python']} · scikit-learn {r['sklearn']}

**Scope.** Estimate checkout-to-door minutes and risk of a rating of at most two stars. Training used {len(d)} official historical orders from {d.city.nunique()} metros. The hidden test labels were never available. Only use rider and prep values if known at checkout. If these are realized after ordering, retrain without those inputs.

**Selection.** {r['chosen']['delivery_min']} had the highest pooled held-out R² among the point models. {r['chosen']['low_rating']} ranked highest by pooled ROC-AUC. Check metrics.csv for stability, time and size before deployment. Shared five stratified outer folds use seed 42. Inner splits tune models and select stopping rounds. Features include order context and, for enriched models, rush hours, distance interactions and experience. Preprocessing fits within each training fold. See folds.csv for parameters.

**Duration.** R² {r['regression']['R2']:.4f}, MAE {r['regression']['MAE']:.2f} min, RMSE {r['regression']['RMSE']:.2f} min.

**Risk.** AUC {r['classification']['AUC']:.4f}, Brier {r['classification']['Brier']:.4f}, F1 at 0.5 {r['classification']['F1']:.3f}. The exploratory F1 threshold is {r['threshold']:.2f}. Check the calibration plot before treating probabilities as frequencies. Coupon costs are scenarios.

**Service promise.** The quantile model targets 90% and the displayed deadline is rounded up and never below the point estimate. Held-out coverage {r['coverage']:.1%}, buffer {r['buffer']:.1f} min, pinball loss {r['pinball']:.2f}. Coverage can change across groups.

**Limitations and fairness.** Model and threshold selection reused validation results so performance may be optimistic. Compare city, distance, vehicle, peak and weather slices in segments.csv. Sparse groups have high uncertainty. No protected demographic data was supplied. Avoid punitive rider decisions, causal claims or automated compensation. Recheck missingness, coverage and errors as conditions change.

**Reproduce** with `docker compose run --rm train python reproduce.py`. Input and training source fingerprint `{r['fingerprint']}`.
"""
    (REP/'model_card.md').write_text(text,encoding='utf8')
