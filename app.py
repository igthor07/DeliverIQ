"""DeliverIQ · the dashboard only reads fitted pipelines and generated reports."""
import json,joblib
from sklearn.metrics import (roc_curve,precision_recall_curve,confusion_matrix,precision_score,recall_score,f1_score)
from sklearn.calibration import calibration_curve
from src.ui import *
from src.analysis import PAIRS,compare,quality
st.set_page_config(page_title='DeliverIQ · Team 11',page_icon=':material/delivery_dining:',layout='wide')
st.markdown('<style>'+(ROOT/'assets/theme.css').read_text()+'</style>',unsafe_allow_html=True)
if not (MOD/'ready.txt').exists():
    st.warning('Waiting for training. Check docker compose logs train and refresh after the report is ready.')
    st.stop()

@st.cache_resource
def artifacts(version):
    return {k:joblib.load(MOD/(k+'.joblib')) for k in TARGETS+['promise']}

@st.cache_data
def read(name,version):
    return pd.read_csv(REP/(name+'.csv'))

r=json.loads((REP/'report.json').read_text())
version=r['training_utc']
d=read('oof',version)
models=artifacts(version)
cut=r['threshold']
pages=['Operations overview','Data observatory','Statistical laboratory','Delivery predictor','Scenario simulator',
    'Model arena','Customer risk','Promise engine','Explainability','Model card']
with st.sidebar:
    logo=(ROOT/'assets/logo.svg').read_text().replace('<svg ','<svg width="39" height="39" ')
    st.markdown('<div class="wordmark">'+logo+'<div>Deliver<span>IQ</span></div></div>',unsafe_allow_html=True)
    st.caption('TEAM 11   /   ORDER INTELLIGENCE')
    page=st.radio('Workspace',pages,label_visibility='collapsed')
    st.divider()
    st.caption(f"● Ready · {len(d):,} historical orders · {r['version'][:7]}")
    if st.toggle('Paper theme',key='paper'):
        st.markdown('<style>.stApp,[data-testid=stMain]{background:#f7f5ef;color:#142a32}[data-testid=stMain] :is(h1,h2,h3,h4,p,label,[data-testid=stMetricValue],summary){color:#142a32}[data-testid=stMain] :is(button p,[data-baseweb=select] *,input,[role=tab] p){color:inherit}[data-testid=stMain] button{background:#25424f;color:white}[data-testid=stMain] [data-baseweb=select]{color:white}.ribbon .kicker{color:#126b60}</style>',unsafe_allow_html=True)
st.markdown(f'<div class="ribbon"><b>{page}</b><span class="kicker">{pages.index(page)+1:02} / 10　·　FIVE METROS</span></div>',unsafe_allow_html=True)
i=pages.index(page)
d.weather=d.weather.fillna('Unknown')
def group(data,key):
    return data.groupby(key,observed=True).agg(orders=('id','size'),minutes=('delivery_min','mean'),risk=('low_rating','mean'),p90=('delivery_min',lambda s:s.quantile(.9))).reset_index()

def filters(data):
    with st.expander('Filter historical orders'):
        cols=st.columns(3)
        for j,key in enumerate(['city','weather','traffic','vehicle','weekday','order_hour','festival_day']):
            picked=cols[j%3].multiselect(key.replace('_',' '),sorted(d[key].unique().tolist()))
            if picked:
                data=data[data[key].isin(picked)]
    if data.empty:
        st.info('No matching orders. Clear one filter.')
        st.stop()
    if len(data)<30:
        st.warning('Small group. Treat rates and quantiles cautiously.')
    return data

if i==0:
    g=filters(d)
    y=g.delivery_min
    metrics([('Orders',f'{len(g):,}'),('Mean',f'{y.mean():.1f} min'),('Median',f'{y.median():.1f} min'),
        ('90th percentile',f'{y.quantile(.9):.1f} min'),('Low ratings',f'{g.low_rating.mean():.1%}')])
    st.caption(f"{g.distance_km.mean():.2f} km average · {engineer(g).peak.mean():.1%} peak hours · All-order validation R² {r['regression']['R2']:.3f} / AUC {r['classification']['AUC']:.3f}")
    a,b=st.columns([1.15,1])
    with a:
        fig=px.histogram(g,x='delivery_min',nbins=55,title='From checkout to doorstep',labels={'delivery_min':'Duration (min)'})
        for j,(key,x) in enumerate([('P50',y.median()),('Mean',y.mean()),('P75',y.quantile(.75)),('P90',y.quantile(.9))]):
            fig.add_vline(x=x,line_color=COLORS[j+1],line_dash='dot')
            fig.add_annotation(x=x,y=1-j*.11,yref='paper',text=key,showarrow=False,xanchor='left')
        fig.add_vrect(x0=y.quantile(.9),x1=y.max(),fillcolor=ORANGE,opacity=.09,line_width=0)
        chart(fig)
    with b:
        heat(g,'traffic','weather','delivery_min','Mean minutes · weather × traffic')
    a,b=st.columns(2)
    with a:
        hour=group(g,'order_hour')
        chart(px.bar(hour,x='order_hour',y='orders',color='minutes',color_continuous_scale='Teal',title='Demand by hour · colour shows mean minutes',hover_data=['p90']))
    with b:
        key=st.selectbox('Group performance',['city','vehicle','traffic','restaurant_prep_min'])
        chart(px.scatter(group(g,key),x='minutes',y='risk',size='orders',text=key,hover_data=['p90'],size_max=36).update_traces(textposition='top center').update_yaxes(tickformat='.0%'),270)
    risky=g.groupby(['weather','traffic']).low_rating.agg(['size','mean']).query('size >= 20').sort_values('mean',ascending=False)
    if len(risky):
        st.info(f"Highest low-rating rate among visible groups with ≥20 orders · {' / '.join(risky.index[0])} · {risky.iloc[0]['mean']:.1%} of {int(risky.iloc[0]['size'])} orders.")
    st.caption('Read the right tail as unusually long deliveries. Hover over a heatmap cell for its sample size.')
elif i==1:
    raw=load()[0]
    st.dataframe(quality(raw),use_container_width=True)
    k=st.selectbox('Feature',FEATURES+TARGETS)
    a,b=st.columns([2,1])
    with a:
        chart(px.histogram(raw,x=k,marginal='box' if k not in CATS else None,color='low_rating' if k in CATS else None,title='Distribution · '+k))
    with b:
        s=raw[k]
        desc=s.describe().astype(object)
        if k not in CATS:
            desc['skew']=s.skew()
            desc['kurtosis']=s.kurtosis()
        st.dataframe(desc.astype(str))
    t1,t2,t3=st.tabs(['Relationships','Outlier review','Raw sample'])
    with t1:
        method=st.radio('Correlation',['pearson','spearman'],horizontal=True)
        chart(px.imshow(raw[NUM+TARGETS].corr(method=method),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',text_auto='.2f'),510)
        chart(px.violin(raw,x=k,y='delivery_min',box=True) if k in CATS else px.scatter(raw,x=k,y='delivery_min',color='traffic',opacity=.5))
    with t2:
        col=st.selectbox('IQR fences',NUM+['delivery_min'])
        l,h=raw[col].quantile([.25,.75])
        st.dataframe(raw[~raw[col].between(l-1.5*(h-l),h+1.5*(h-l))])
        st.caption('Review these records before considering removal. Fences alone do not imply an error.')
    with t3:
        st.dataframe(raw.head(100))
elif i==2:
    title=st.selectbox('Compare duration',list(PAIRS))
    g,key,z=compare(d,title)
    if z is None:
        st.info('Too few observations.')
        st.stop()
    g[key]=g[key].astype(str)
    metrics([('Mean A − B',f"{z['minutes']:+.2f} min"),('Relative change',f"{z['percent']:+.1f}%"),
        ('95% interval',f"{z['low']:.1f} to {z['high']:.1f}"),('Standardized gap',f"{z['standardized']:.2f}")])
    a,b=st.columns(2)
    with a:
        chart(px.violin(g,x=key,y='delivery_min',color=key,box=True,title='Spread and quartiles'))
    with b:
        chart(px.ecdf(g,x='delivery_min',color=key,title='Share delivered by each minute'))
    st.dataframe(g.groupby(key).delivery_min.agg(['count','mean','median','std']).round(2))
    p=read('tests',version).set_index('comparison').loc[title,'holm_p']
    st.write(f"Welch two-sided test · A = {z['A']}, B = {z['B']} · t = {z['t']:.2f} · df = {z['df']:.1f} · p = {z['p']:.3g} · Holm p = {p:.3g}")
    st.info(('Reject equal means.' if p<.05 else 'Insufficient evidence to reject equal means.')+' Differences can reflect other order characteristics.')
    with st.expander('How to read these results'):
        st.write('H0 assumes equal population means. H1 allows a difference. At α = 0.05 the decision adjusts for six tests. The interval is unadjusted. Independent orders and adequate group sizes are assumed. Standardized gap divides A minus B by the square root of their average variance. The cumulative curve shows the fraction delivered by each deadline.')
        st.dataframe(read('tests',version))
elif i==3:
    a,b=st.columns([1,1.65])
    with a:
        order=order_form(d)
    with b:
        result=estimate(models,order)
        journey(order,result,cut)
        city=d[d.city==order['city']]
        fig=px.histogram(city,x='delivery_min',nbins=38,title='Historical city distribution · minutes')
        fig.add_vline(x=result[0],line_color=TEAL,annotation_text='Expected')
        fig.add_vline(x=result[2],line_color=BLUE,annotation_text='Promise',annotation_position='bottom right')
        chart(fig,255)
        st.caption('Model sensitivity · change one input at a time. Other values stay fixed.')
        scenarios=[]
        for k,v in [('distance_km',max(.1,order['distance_km']-1)),('traffic','Low'),('weather','Clear'),('vehicle','motorbike'),('multiple_deliveries',0),('restaurant_prep_min',15)]:
            if v!=order[k]:
                t,q,_=estimate(models,{**order,k:v})
                scenarios.append({'Change':f'{k} → {v}','Δ minutes':t-result[0],'Δ risk (pp)':100*(q-result[1])})
        st.dataframe(pd.DataFrame(scenarios).round(2),hide_index=True,use_container_width=True)
elif i==4:
    st.caption('Friday · 21:00 · Bengaluru · 6 km · Rain · Jam. Start with the official example or edit the order.')
    with st.expander('Edit the starting order'):
        order=order_form(d)
    key=st.selectbox('Compare one change',['vehicle','traffic','weather','distance_km','restaurant_prep_min','items','multiple_deliveries','rider_experience_months','order_hour'])
    options=sorted(d[key].unique().tolist())
    if key=='vehicle':
        options=['motorbike']+[x for x in options if x!='motorbike']
    if key in ['distance_km','restaurant_prep_min','items','multiple_deliveries','rider_experience_months','order_hour']:
        convert=float if key=='distance_km' else int
        replacement=st.number_input('Scenario B · '+key,convert(min(options)),convert(max(options)),convert(order[key]),step=.1 if convert is float else 1)
    else:
        replacement=st.selectbox('Scenario B · '+key,options)
    if st.button('Compare Bicycle vs Motorbike'):
        order['vehicle']='bicycle'
        key,replacement='vehicle','motorbike'
    alt={**order,key:replacement}
    a,b=st.columns(2)
    x,y=estimate(models,order),estimate(models,alt)
    for col,label,item,out in [(a,'A · As entered',order,x),(b,'B · Modified',alt,y)]:
        with col:
            st.subheader(label)
            journey(item,out,cut)
    metrics([('B − A',f'{y[0]-x[0]:+.1f} min'),('Duration',f'{(y[0]-x[0])/max(.01,x[0]):+.1%}'),('Risk change',f'{100*(y[1]-x[1]):+.1f} pp'),('Promise',f'{y[2]-x[2]:+d} min')])
    chart(px.line(pd.DataFrame({'Scenario':['A','B'],'Expected':[x[0],y[0]],'Promise':[x[2],y[2]]}),x='Scenario',y=['Expected','Promise'],markers=True,labels={'value':'Minutes'}),220)
    st.caption(f"Only {key} changes from {order[key]} to {replacement}. These estimates cannot establish the causal impact of reassignment.")
elif i==5:
    task=st.radio('Outcome',TARGETS,horizontal=True)
    cls=task=='low_rating'
    metric=st.selectbox('Compare metric',['AUC','F1','accuracy','precision','recall','Brier','AP'] if cls else ['R2','RMSE','MAE'])
    table=read('metrics',version)
    g=table[table.task==task].dropna(axis=1,how='all')
    st.success(f"Selected {r['chosen'][task]} by highest pooled {'AUC' if cls else 'R²'} among eligible models. Local combined score {r['score']:.2f}.")
    chart(px.scatter(g,x=metric+'_mean',y='model',error_x=metric+'_std',hover_data=['gap_mean','seconds_mean','KiB_mean'],title='Five validation folds · mean ± one standard deviation'),480)
    st.dataframe(g.round(4),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    with a:
        names=st.multiselect('Compare up to two',g.model.tolist(),default=[r['chosen'][task]],max_selections=2)
        preds=read('all_predictions',version)
        fig=go.Figure()
        for j,name in enumerate(names):
            z=preds[task+'__'+name]
            if cls:
                u,v,_=roc_curve(d.low_rating,z)
            else:
                u,v=z,d.delivery_min-z
            fig.add_scatter(x=u,y=v,name=name,mode='lines' if cls else 'markers',marker=dict(color=COLORS[j],size=4,opacity=.5))
        chart(fig.update_layout(title='ROC' if cls else 'Residuals',xaxis_title='False positive rate' if cls else 'Predicted min',yaxis_title='Recall' if cls else 'Actual − predicted min'))
    with b:
        h=read('curves',version)
        h=h[h.task==task]
        which=st.selectbox('Inner validation trace',h.model.unique().tolist())
        trace=h[(h.model==which)&(h.fold==1)]
        unit='RMSE' if which=='XGBoost' and not cls else ('ROC-AUC' if cls else 'R²')
        axis={'Tree':'Depth','Ridge':'Alpha','Lasso':'Alpha','ElasticNet':'Alpha','ANN':'Epoch','Risk interactions':'C','Logistic L1':'C'}.get(which.removesuffix(' log'),'Trees')
        chart(px.line(trace,x='step',y=['train','valid'],labels={'step':axis,'value':unit},title='Outer fold 1 · training and validation'),267)
    st.image(str(REP/'diagnostics.png'),use_container_width=True)
    with st.expander('All tasks and tuning details'):
        st.dataframe(table)
        st.dataframe(read('folds',version))
        st.download_button('Save model table',(REP/'metrics.csv').read_bytes(),'metrics.csv')
elif i==6:
    threshold=st.slider('Flag probability',0.,1.,float(cut),.01)
    y=d.low_rating
    flag=d.probability>=threshold
    tn,fp,fn,tp=confusion_matrix(y,flag,labels=[0,1]).ravel()
    metrics([('Precision',f'{precision_score(y,flag,zero_division=0):.1%}'),('Recall',f'{recall_score(y,flag):.1%}'),('F1',f'{f1_score(y,flag):.3f}'),('Flagged',str(flag.sum()))])
    a,b=st.columns(2)
    with a:
        chart(px.imshow([[tn,fp],[fn,tp]],x=['No alert','Alert'],y=['Normal','Low rating'],text_auto=True,color_continuous_scale='Teal',title='Out-of-fold outcomes'))
    with b:
        fig=px.histogram(d,x='probability',nbins=32,color=y.astype(str),title='Risk by observed class')
        fig.add_vline(x=threshold)
        chart(fig)
    a,b,c=st.columns(3)
    cost=a.number_input('Coupon ₹',min_value=0,value=50)
    loss=b.number_input('Missed case ₹',min_value=0,value=250)
    budget=c.number_input('Budget ₹',min_value=0,value=25000)
    st.write(f"Flagging all {int(flag.sum())} orders costs ₹{cost*flag.sum():,} in coupons. Budget remaining ₹{budget-cost*flag.sum():,}. Missed cases {fn} × ₹{loss} = ₹{fn*loss:,}. False alerts {fp}.")
    st.caption('Editable planning assumptions. No observed coupon effect. Threshold starts at the pooled validation F1 maximum.')
    a,b=st.columns(2)
    with a:
        pr,re,_=precision_recall_curve(y,d.probability)
        chart(px.line(x=re,y=pr,labels={'x':'Recall','y':'Precision'},title='Precision–recall trade-off'))
    with b:
        obs,est=calibration_curve(y,d.probability,n_bins=10,strategy='quantile')
        chart(px.line(x=est,y=obs,markers=True,labels={'x':'Mean prediction','y':'Observed rate'},title='Calibration').add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line_dash='dot'))
    key=st.selectbox('Historical risk by',['city','weather','traffic','vehicle','order_hour','distance_km'])
    if key=='distance_km':
        d=d.assign(distance_km=d.distance_km.round())
    chart(px.bar(group(d,key),x=key,y='risk',hover_data=['orders']).update_yaxes(tickformat='.0%'))
elif i==7:
    st.subheader('How much extra time buys reliability?')
    metrics([('Target','90%'),('Observed coverage',f"{r['coverage']:.1%}"),('Mean buffer',f"{r['buffer']:.1f} min"),('Pinball loss',f"{r['pinball']:.2f}")])
    fig=px.ecdf(d,x='residual',title='Historical share delivered by a fixed buffer',labels={'residual':'Actual minus expected (min)'})
    fig.add_hline(y=.9,line_dash='dot',annotation_text='90% target')
    fig.add_vline(x=0,line_color=ORANGE)
    chart(fig)
    padding=st.slider('Try a fixed buffer (minutes)',0,40,8)
    st.write(f"A single {padding}-minute buffer covers {d.residual.le(padding).mean():.1%}. The app instead estimates a conditional 90th percentile for each order.")
    seg=read('segments',version)
    key=st.radio('Inspect coverage',['city','traffic','weather','distance_band','vehicle'],horizontal=True)
    chart(px.bar(seg[seg.feature==key],x='level',y='coverage',hover_data=['buffer','n']).add_hline(y=.9,line_dash='dash').update_yaxes(range=[0,1],tickformat='.0%'))
    st.caption('A mean predicts the average duration. The median splits durations in half. The upper quantile estimates a deadline. A confidence interval measures parameter uncertainty, while a prediction interval concerns a future order. Group coverage can differ.')
elif i==8:
    imp=read('importance',version)
    task=st.selectbox('Task',TARGETS)
    data=imp[imp.task==task]
    model=st.selectbox('Inspection model',data.model.unique().tolist())
    data=data[data.model==model]
    method=st.selectbox('Measure',data.method.unique().tolist())
    data=data[data.method==method].groupby('feature').weight.agg(['mean','std']).reset_index()
    data=data.loc[data['mean'].abs().nlargest(16).index].sort_values('mean')
    chart(px.bar(data,x='mean',y='feature',error_x='std',orientation='h',title='Five-fold feature weights · mean ± SD'),500)
    if method=='coefficient':
        st.caption('Numeric coefficients are per training standard deviation. Indicator effects use the dropped reference level. Correlated terms and interactions complicate single-coefficient interpretations.')
        if task=='low_rating':
            st.dataframe(data.assign(odds_ratio=np.exp(data['mean'])))
    else:
        st.caption('Permutation measures held-out score loss after shuffling. Split importance measures aggregate impurity reduction. Both describe global model behaviour.')
    if model=='Tree':
        st.image(str(REP/(task+'_tree.png')))
    st.subheader('Where does the selected model struggle?')
    st.dataframe(read('segments',version))
    err=read('errors',version)
    mode=st.selectbox('Orders',['Largest errors','Underestimated','Overestimated','Missed risk','False alert'])
    st.dataframe(err.loc[{'Largest errors':err.absolute>=0,'Underestimated':err.residual>0,'Overestimated':err.residual<0,'Missed risk':err.miss,'False alert':err.false_alert}[mode]].head(25))
else:
    card=(REP/'model_card.md').read_text(encoding='utf8')
    st.markdown(card)
    st.download_button('Download model card',card,'model_card.md')
    st.markdown((REP/'business_insights.md').read_text(encoding='utf8'))
    st.download_button('Download Python submission',(SUB/'submission.csv').read_bytes(),'submission.csv')
