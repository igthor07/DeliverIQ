from datetime import datetime,timedelta
from html import escape
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from src.core import *
from src.models import predict

ORANGE='#ff8449'
TEAL='#35c9a7'
BLUE='#72aff6'
COLORS=[ORANGE,TEAL,BLUE,'#e5ab45','#d180bd','#9e9afb']
px.defaults.color_discrete_sequence=COLORS

def chart(fig,height=330):
    light=st.session_state.get('paper',False)
    fig.update_layout(template='plotly_white' if light else 'plotly_dark',height=height,
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#203846' if light else '#d9e6eb',
        margin=dict(t=43,b=28,l=25,r=22),legend=dict(orientation='h',y=-.25),transition_duration=200)
    fig.update_xaxes(gridcolor='rgba(128,148,159,.15)')
    fig.update_yaxes(gridcolor='rgba(128,148,159,.15)')
    st.plotly_chart(fig,use_container_width=True,theme=None,config={'displaylogo':False,'scrollZoom':False})

def metrics(pairs):
    for col,(k,v) in zip(st.columns(len(pairs)),pairs):
        col.metric(k,v)

def heat(d,x,y,value,title):
    t=d.pivot_table(index=y,columns=x,values=value,aggfunc='mean',observed=True)
    if x=='traffic':
        t=t.reindex(columns=[c for c in TRAFFIC if c in t])
    counts=d.groupby([y,x],observed=True).size().unstack().reindex_like(t)
    fmt='.1%' if value=='low_rating' else '.1f'
    fig=go.Figure(go.Heatmap(z=t.values,x=t.columns.astype(str),y=t.index.astype(str),customdata=counts.values,
        colorscale=['#155262','#266e6f','#bf6739','#ad3533'],showscale=False,xgap=4,ygap=4,textfont_color='white',
        texttemplate='%{z:'+fmt+'}',hovertemplate='%{x} · %{y}<br>%{z:'+fmt+'} · n=%{customdata}<extra></extra>'))
    chart(fig.update_layout(title=title))

def order_form(data):
    def reset():
        for k,v in DEMO.items():
            st.session_state['order_'+k]=v
    if 'order_city' not in st.session_state:
        reset()
    st.button('Load Hackathon Scenario',on_click=reset)
    values={}
    with st.form('order'):
        for heading,keys in [('Order',['city','order_hour','weekday','items','festival_day']),
            ('Restaurant',['restaurant_prep_min','restaurant_rating']),
            ('Delivery',['distance_km','traffic','weather','vehicle','multiple_deliveries']),
            ('Rider',['rider_rating','rider_experience_months'])]:
            st.caption(heading.upper())
            cols=st.columns(2)
            for j,k in enumerate(keys):
                label=k.replace('_',' ').capitalize()
                key='order_'+k
                col=cols[j%2]
                if k in CATS:
                    vals=TRAFFIC if k=='traffic' else sorted(data[k].dropna().unique().tolist())
                    values[k]=col.selectbox(label,vals,key=key)
                else:
                    convert=float if k in ['distance_km','restaurant_rating','rider_rating'] else int
                    values[k]=col.number_input(label,min_value=convert(data[k].min()),max_value=convert(data[k].max()),
                        step=.1 if convert is float else 1,key=key)
        st.form_submit_button('Estimate delivery',type='primary',use_container_width=True)
    return values

def estimate(models,row):
    one=pd.DataFrame([row])[FEATURES]
    t,q,p=[float(predict(model,one,k=='low_rating')[0]) for k,model in models.items()]
    return t,q,int(np.ceil(max(t,p)))

def journey(row,out,cut):
    t,q,p=out
    vehicle=escape(row['vehicle'])
    city=escape(row['city'])
    time=datetime(2026,1,1,int(row['order_hour']))
    def clock(x):
        arrival=time+timedelta(minutes=round(x))
        return arrival.strftime('%H:%M')+(' +1d' if arrival.day>1 else '')
    risk='#ff8779' if q>=cut else '#56dfba'
    rider='M-24 1L-12 -20L1 1H-24M-12 -20H12L1 1M12 -20L24 1M7 -26H14L12 -20' if vehicle=='bicycle' else 'M-25 1L-16 -17H5L13 -9L21 -22L26 1M-16 -17L-29 -22H-14M-21 -4H8L19 -21'
    st.markdown(f"""<div class="journey"><div class="kicker">{city} · {row['weekday']} {row['order_hour']:02d}:00 · {row['weather']} / {row['traffic']}</div>
    <div class="readout"><div>{t:.1f} <small>min expected</small></div><div style="color:{risk}">{q:.1%} <small>low-rating risk</small></div></div>
    <svg viewBox="0 0 680 160" xmlns="http://www.w3.org/2000/svg">
    <defs><pattern id="lanes" width="53" height="34" patternUnits="userSpaceOnUse" patternTransform="rotate(-17)"><path d="M0 0V34H53" fill="none" stroke="#20343d" stroke-width="2"/></pattern></defs>
    <rect width="680" height="122" fill="url(#lanes)"/>
    <path d="M54 86H200C270 86 246 22 315 22H455C515 22 487 86 552 86H632" stroke="#354954" fill="none" stroke-width="14" stroke-linecap="round"/>
    <path class="road" d="M54 86H200C270 86 246 22 315 22H455C515 22 487 86 552 86H632" fill="none" stroke="#ff9259" stroke-width="4"/>
    <g fill="#122530" stroke="#ff9259" stroke-width="4"><path d="M34 75V45H75V75ZM30 45L38 30H71L79 45Z"/><path d="M42 75V57H54V75M63 56H70"/><circle cx="54" cy="86" r="6"/><circle cx="195" cy="86" r="6"/></g>
    <g transform="translate(375 86)" stroke="#6de5c4" fill="none" stroke-width="4" stroke-linejoin="round"><circle cx="-24" cy="1" r="12"/><circle cx="24" cy="1" r="12"/><path d="{rider}"/><path d="M-8 -17L1 -36L13 -25M-23 -37H-10V-24H-23Z"/><circle cx="5" cy="-45" r="5"/></g>
    <path d="M609 48L632 27L655 48V75H609ZM626 75V57H638V75" fill="#122530" stroke="#66ddbf" stroke-width="4"/><circle cx="632" cy="86" r="6" fill="#66ddbf"/>
    <g font-size="16" fill="#d4e3e8" text-anchor="middle"><text x="57" y="140">Kitchen</text><text x="195" y="140">Pickup</text><text x="375" y="140">{vehicle} · {row['distance_km']} km</text><text x="625" y="140">Doorstep</text></g></svg>
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"><span>ETA <b>{clock(t)}</b></span><span>Promise <b>{clock(p)} · {p} min</b></span><span>Buffer <b>{p-t:.1f} min</b></span></div></div>""",unsafe_allow_html=True)
    st.caption(('Flagged · Review rider availability and consider a proactive update.' if q>=cut else 'Below alert threshold · Monitor as usual.')+f' Threshold {cut:.0%}. Schematic journey, hour starts at :00.')
