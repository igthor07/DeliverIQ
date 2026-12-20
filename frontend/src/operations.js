import React,{useState,useMemo,useEffect} from 'react'
import {ArrowRight,ArrowUpRight,Filter,RotateCcw,ChevronDown,SlidersHorizontal,ArrowLeftRight,MapPin} from 'lucide-react'
import {h,div,btn,icon,title,stats,tag,note,num,card,select,tabs,range,table,Hist,Trend,Heat,bars} from './widgets.js'
import {fmt,avg,mean,pct,signed,time,summary,group,clean,contrast,labels,roads,skies,vehicles,days} from './stats.js'
import {Journey} from './Journey.js'

const round=v=>fmt(v)
const rate=v=>pct(v)
const numeric=['delivery_min','distance_km','restaurant_prep_min','items','rider_rating','rider_experience_months','restaurant_rating','order_hour','multiple_deliveries']
const choices=(d,k)=>({weather:skies,vehicle:vehicles,traffic:roads,weekday:days})[k]||[...new Set(d.orders.map(r=>r[k]))].sort((a,b)=>typeof a==='number'?a-b:a.localeCompare(b))
function Filters({data,filters,set}){
 const keys=['city','traffic','weather','vehicle','weekday','order_hour','festival_day']
 return div('filters',...keys.map(k=>select(clean(k),filters[k]??'All',['All',...choices(data,k)],value=>set({...filters,[k]:value}),k)),
 btn(icon(RotateCcw),()=>set({}),'mini',{'aria-label':'Reset all filters',title:'Reset all filters'}))
}
function useGroup(data){
 const [filters,set]=useState({})
 const rows=useMemo(()=>data.orders.filter(r=>Object.entries(filters).every(([k,v])=>v==='All'||r[k]===v)),[filters,data])
 const active=Object.values(filters).some(v=>v!=='All')
 return {rows,set,filters,active,ui:h(Filters,{data,filters,set})}
}
function trendBlock(rows){
 const sums=group(rows,'order_hour').sort((a,b)=>a.name-b.name)
 return sums
}
export function Overview({data,order,out,pending,go}){
 const {rows,set,filters,active,ui}=useGroup(data)
 const [measure,choose]=useState('Duration'),[show,toggle]=useState(false)
 const sum=summary(rows),hour=trendBlock(rows),key=measure==='Duration'?'mean':measure==='Demand'?'n':'risk'
 return div('stack',
 div('toolbar',div('caption',icon(MapPin,16),active?'Filtered history':'All five metros',' · '+fmt(rows.length,0)+' historical orders'),
 div('actions',active&&btn('Clear',()=>set({}),'textbtn'),btn([icon(SlidersHorizontal,16),'Filters'],()=>toggle(!show),'btn'+(show?' pressed':'')))),
 (show||active)&&ui,
 !rows.length?card('No matching orders',note('Try clearing one or more filters.'),btn('Clear all',()=>set({}))):
 div('stack',stats(['Median delivery',fmt(sum.med)+' min','50% of orders'],['90th percentile',fmt(sum.p90)+' min','10% take longer'],['Mean distance',fmt(avg(rows,'distance_km'),2)+' km','Per order'],['Low ratings',pct(avg(rows,'low_rating')),'Two stars or less']),
 div('grid mainGrid',h(Journey,{order,out,open:()=>go('predict'),busy:pending,cut:data.meta.threshold}),
 card('Delivery time',h(Hist,{a:rows.map(r=>r.delivery_min)}),tag('Distribution'))),
 div('grid mainGrid',card('By order hour',h(Trend,{points:hour.map(g=>[time(g.name),g[key]]),unit:{Duration:'Mean minutes',Demand:'Orders',Risk:'Low-rating share'}[measure],percent:key==='risk'}),tabs(['Duration','Demand','Risk'],measure,choose)),
 card('Weather × traffic',h(Heat,{rows,selectCell:(s,t)=>set({...filters,weather:s,traffic:t})}),tag('Minutes'))),
 div('grid',card('City performance',table(group(rows,'city'),[['name','City'],['n','Orders'],['mean','Min',round],['risk','Risk',rate]])),
 card('By vehicle',bars(group(rows,'vehicle').sort((a,b)=>b.mean-a.mean).map(g=>[g.name,g.mean,g.n+' orders']),v=>fmt(v)+' min'),tag('Mean duration'))),
 note('Filters apply to historical orders. The checkout estimate uses the separate order editor. Very small groups may be unreliable.')))
}
export function Explorer({data}){
 const {rows,ui}=useGroup(data)
 const [field,pick]=useState('distance_km')
 const s=summary(rows,field),a=rows.map(r=>r[field])
 const [missing,missingTest]=data.missing.weather
 const categorical=group(rows,'weather')
 return div('stack',ui,rows.length?div('stack',
 stats(['Filtered orders',fmt(s.n,0)],['Median',fmt(s.med,2)],['Standard deviation',fmt(s.sd,2)],['Skewness',fmt(s.skew,2)]),
 div('grid',card('Feature distribution',h(Hist,{a,unit:clean(field)}),select('',field,numeric,pick,'Feature')),
 card('Missing weather',div('stack',note(missing+' training rows and '+missingTest+' test rows are marked Unknown. The bars describe the filtered training sample.'),bars(categorical.map(g=>[g.name,g.n]),v=>fmt(v,0))),tag('Order count'))),
 card('Training sample',table(rows,[['id','Order'],['city'],['distance_km','Km'],['weather'],['traffic'],['vehicle'],['delivery_min','Minutes'],['low_rating','Low rating']])),
 card('Data quality',table(data.quality,[[Object.keys(data.quality[0])[0],'Variable',clean],['type','Type'],['distinct','Distinct'],['missing','Blank'],['missing_pct','Missing %',round],['outside_fences','IQR flags']]),tag('All rows')),
 note('IQR flags use 1.5 × the interquartile range beyond each quartile. Extreme observations remain in training unless the input is invalid.')):note('No orders in this slice. Clear the filters.'))
}
export function Lab({data}){
 const [idx,change]=useState(0), test=data.tests[idx],sets=contrast(data.orders,test)
 const [a,b]=sets.map(s=>s.map(r=>r.delivery_min)),[A,B]=sets.map(s=>summary(s))
 const names=test.comparison.split(' vs ')
 const pval=v=>v<.0001?'<0.0001':fmt(v,4)
 return div('stack',div('toolbar',tag('Full training set · two-sided Welch test'),select('Comparison',test.comparison,data.tests.map(t=>t.comparison),x=>change(data.tests.findIndex(t=>t.comparison===x)))),
 stats(['Mean difference',signed(test.minutes)+' min',names[0]+' minus '+names[1]],['95% interval',fmt(test.low)+' to '+fmt(test.high),'Minutes · unadjusted'],['Relative change',signed(test.percent)+'%','Relative to group B'],['Effect size',fmt(test.standardized,2),'Standardized difference']),
 div('grid',card('Delivery distributions',h(Hist,{a,b,names,markers:false}),tag('Within-group share')),
 card('Evidence',div('stack',div('callout',tag('Holm-adjusted p '+pval(test.holm_p)),h('h3',{},test.holm_p<.05?'Evidence of different means':'Difference is inconclusive'),
 note('At 5% significance, '+(test.holm_p<.05?'reject':'do not reject')+' the equal-means hypothesis. Observed groups can differ in other ways.')),
 table([A,B].map((r,j)=>({...r,name:names[j]})),[['name','Group'],['n','n'],['mean','Mean',round],['med','Median',round],['sd','SD',round]]),
 note('t = '+fmt(test.t,2)+' · df = '+fmt(test.df,1)+' · raw p '+pval(test.p))))),
 card('All six comparisons',table(data.tests,[['comparison','Contrast'],['nA','n A'],['nB','n B'],['minutes','Gap (min)',round],['low','Low',round],['high','High',round],['holm_p','Adjusted p',pval]])),
 note('Welch’s test allows unequal variances and assumes independent observations. The Holm adjustment covers all six tests. No intervention was randomized.'))
}
const sectionKeys=[['Order',['city','order_hour','weekday','festival_day','items']],['Road conditions',['distance_km','weather','traffic','vehicle','multiple_deliveries']],['Kitchen & rider',['restaurant_prep_min','restaurant_rating','rider_rating','rider_experience_months']]]
function Field({data,k,order,update}){
 const lohi=data.limits[k], val=order[k],save=v=>update({...order,[k]:v})
 if(!lohi||['order_hour','festival_day','multiple_deliveries','items'].includes(k))return select(clean(k),val,choices(data,k),save,k)
 const step=(k==='distance_km'||k==='rider_rating') ? .01 : (k==='restaurant_rating' ? .1 : 1)
 return range(clean(k),val,lohi[0],lohi[1],step,save,fmt(val,step===.01?2:step===.1?1:0))
}
function OrderFields({data,order,update}){
 return div('formgrid',...sectionKeys.flatMap(([name,fields])=>[h('h3',{key:name},name),...fields.map(k=>h(Field,{data,k,order,update,key:k,k}))]))
}
export function Predictor({data,order,update,out,pending,go}){
 const r=out&&!pending?out:null
 return div('grid orderGrid',card('Order settings',h(OrderFields,{data,order,update}),btn([icon(RotateCcw,15),'Friday demo'],()=>update({...data.demo}),'btn')),
 div('stack',h(Journey,{order,out:r,busy:pending,cut:data.meta.threshold}),
 card('Delivery promise',div('stack',stats(['Deadline',r?r.promise+' min':'—'],['Safety buffer',r?fmt(r.promise-r.minutes)+' min':'—']),
 r&&div('callout',num(r.risk>=data.meta.threshold?'Consider a proactive update':'Monitor as usual'),note('Validation alert threshold '+pct(data.meta.threshold)+'. The deadline targets 90% historical coverage.')),
 note('The clock assumes checkout at the top of the selected hour. Estimates are updated automatically.'),
 btn([icon(ArrowLeftRight),'Compare another scenario'],()=>go('compare'),'btn primary')))))
}
export function Compare({data,order,update,go}){
 const [other,set]=useState({...order,vehicle:order.vehicle==='motorbike'?'bicycle':'motorbike'})
 const [linkMode,linkSet]=useState(true)
 const [result,err]=usePredictions([order,other])
 const a=result?.[0],b=result?.[1]
 function demo(){update({...data.demo});set({...data.demo,vehicle:'motorbike'});linkSet(true)}
 function editFirst(next){update(next);if(linkMode)set({...next,vehicle:other.vehicle})}
 const changes=Object.keys(order).filter(k=>order[k]!==other[k])
 return div('stack',div('toolbar',div('actions',btn([icon(RotateCcw,16),'Bengaluru demo'],demo),btn('Copy A → B',()=>set({...order}))),
 h('label',{className:'check'},h('input',{type:'checkbox',checked:linkMode,onChange:e=>{linkSet(e.target.checked);if(e.target.checked)set({...order,vehicle:other.vehicle})}}),'Keep all inputs except vehicle linked')),
 err&&div('warn',err),div('grid',...[order,other].map((o,i)=>div('stack',div('toolbar',tag(i?'B / Alternate':'A / Original'),select('Vehicle',o.vehicle,vehicles,v=>i?set({...other,vehicle:v}):editFirst({...order,vehicle:v}))),
 h(Journey,{order:o,out:result?.[i],busy:!result,cut:data.meta.threshold})))),
 card('Difference · B minus A',div('stack',stats(['Duration',b?signed(b.minutes-a.minutes)+' min':'—'],['Relative time',a?.minutes?signed(100*(b.minutes/a.minutes-1))+'%':'—'],['Low-rating risk',b?signed(100*(b.risk-a.risk))+' pp':'—'],['Promise',b?signed(b.promise-a.promise,0)+' min':'—']),
 note('Changed inputs · '+(changes.map(clean).join(', ')||'None')+'. Predictions reflect associations. They cannot prove the effect of assigning another rider.'))),
 h('details',{className:'card'},h('summary',{},'Edit full scenarios'),div('grid',div('',title('A'),h(OrderFields,{data,order,update:editFirst})),linkMode?note('Unlink the inputs above to edit B independently.'):div('',title('B'),h(OrderFields,{data,order:other,update:set})))))
}
export function usePredictions(orders){
 const key=JSON.stringify(orders),[state,set]=useState({})
 useEffect(()=>{
   const controller=new AbortController()
   const timer=setTimeout(async()=>{
    try{
      const res=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:key,signal:controller.signal})
      if(!res.ok)throw Error('Check the order inputs or API logs ('+res.status+').')
      const values=await res.json()
      if(!controller.signal.aborted)set({key,values})
    }catch(e){if(!controller.signal.aborted)set({key,error:e.message})}
   },180)
   return ()=>{clearTimeout(timer);controller.abort()}
 },[key])
 return key===state.key?[state.values,state.error]:[null,null]
}
