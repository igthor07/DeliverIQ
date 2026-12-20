import test from 'node:test'
import assert from 'node:assert/strict'
import {summary,bins,time,confusion,contrast} from './src/stats.js'
test('quantile interpolation and histogram conservation',()=>{
 const a=[1,2,3,4]
 assert.equal(summary(a.map(delivery_min=>({delivery_min}))).med,2.5)
 assert.deepEqual(bins(a,1,4,3),[1,1,2])
 assert.equal(time(23,80),'00:20 +1d')
})
test('classification threshold includes exact ties',()=>{
 const rows=[{probability:.7,low_rating:1},{probability:.6,low_rating:0},{probability:.3,low_rating:1}]
 const m=confusion(rows,.6)
 assert.equal(m.f1,.5)
 assert.equal(m.fp,1)
 assert.equal(m.fn,1)
 assert.equal(m.flagged,2)
})
test('peak split agrees with Python',()=>{
 const groups=contrast([9,12,20,21,23].map(order_hour=>({order_hour})),{field:'peak',first:1,second:0})
 assert.deepEqual(groups.map(g=>g.length),[3,2])
})
import React from 'react'
import {renderToString} from 'react-dom/server'
import {Overview,Explorer,Lab,Predictor,Compare} from './src/operations.js'
import {Models,Risk,PromiseView,Explain,ModelCard} from './src/validation.js'
test('all dashboard views render with a minimal fixture',()=>{
 const demo={city:'Bengaluru',order_hour:21,weekday:'Fri',weather:'Rain',traffic:'Jam',vehicle:'bicycle',distance_km:6,restaurant_prep_min:15,items:3,festival_day:0,rider_experience_months:30,rider_rating:4.4,restaurant_rating:4,multiple_deliveries:0}
 const orders=['Rain','Clear'].map((weather,id)=>({...demo,id,weather,delivery_min:42+id,low_rating:id,expected:42,covered:true,residual:id,probability:id*.7}))
 const data={orders,demo,missing:{weather:[0,0]},quality:[{variable:'city'}],limits:Object.fromEntries(Object.keys(demo).filter(k=>typeof demo[k]==='number').map(k=>[k,[0,100]])),
  meta:{version:'sample',threshold:.5,chosen:{delivery_min:'Ridge',low_rating:'Logistic'},regression:{MAE:1},classification:{AUC:.5},coverage:1,buffer:4,pinball:1},
  metrics:[{task:'delivery_min',model:'Ridge',R2:.6}],curves:[{task:'delivery_min',model:'ANN',fold:1,step:1,train:.7,valid:.6}],folds:[],
  importance:[{task:'delivery_min',method:'permutation',feature:'distance_km',model:'Forest',weight:.3}],segments:[{feature:'city',level:'Bengaluru',n:2,coverage:1}],
  tests:[{comparison:'Rain vs clear',field:'weather',first:'Rain',second:'Clear',p:.33,holm_p:.6}],card:'# Test'}
 for(const View of [Overview,Explorer,Lab,Predictor,Compare,Models,Risk,PromiseView,Explain,ModelCard]){
   const html=renderToString(React.createElement(View,{data,order:demo,out:{minutes:42,risk:.4,promise:55},update:()=>{},go:()=>{}}))
   assert.ok(html.length>100,View.name)
 }
})
