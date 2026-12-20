import React,{useState} from 'react'
import {Download,ArrowRight,ArrowUpRight} from 'lucide-react'
import {h,div,title,btn,icon,tag,note,num,card,stats,select,tabs,range,table,Hist,Trend,Heat,bars,link} from './widgets.js'
import {avg,mean,fmt,pct,summary,clean,confusion,group,signed} from './stats.js'
const d1=v=>fmt(v),d3=v=>fmt(v,3),rate=v=>pct(v)
const tasks=['Duration','Low-rating risk']
const groups=['city','weather','traffic','vehicle','peak','distance_band']
const file=(name,label)=>link(label,'/api/files/'+name)
const taskName=s=>tasks.indexOf(s)?'low_rating':'delivery_min'
export function Models({data}){
 const [mode,set]=useState(tasks[0]),task=taskName(mode),cls=task==='low_rating'
 const metrics=cls?['AUC','F1','precision','recall','accuracy','AP','Brier']:['R2','MAE','RMSE']
 const [chosen,choose]=useState('R2'),key=metrics.includes(chosen)?chosen:metrics[0]
 const t=data.metrics.filter(r=>r.task===task).sort((a,b)=>(a[key]-b[key])*(['RMSE','MAE','Brier'].includes(key)?1:-1))
 const winner=data.meta.chosen[task]
 const names=data.curves.filter(r=>r.task===task&&r.fold===1).map(r=>r.model)
 const [curve,setCurve]=useState('ANN')
 const trace=data.curves.filter(r=>r.task===task&&r.fold===1&&r.model===curve)
 const [model,pick]=useState(winner)
 const detail=t.find(r=>r.model===model)||t.find(r=>r.model===winner)
 const axis=cls?'AUC':curve==='XGBoost'?'RMSE':'R²'
 return div('stack',div('toolbar',tabs(tasks,mode,x=>{set(x);choose(x===tasks[0]?'R2':'AUC');setCurve('ANN');pick(data.meta.chosen[taskName(x)])}),file('metrics.csv','Save metrics')),
 stats(['Selected model',winner,cls?'Highest pooled AUC':'Highest point-model R²'],['Local score',fmt(data.meta.score,2),'Five folds · both tasks'],['ROC-AUC',d3(data.meta.classification.AUC),'Risk rankings'],['Delivery MAE',fmt(data.meta.regression.MAE,2)+' min','Point prediction']),
 card('Model comparison',div('stack',table(t,[['model','Candidate'],...[...metrics].map(m=>[m,m,d3]),[key+'_mean','CV mean',d3],[key+'_std','CV SD',d3],['gap_mean','Train gap',d3],['seconds_mean','Fit (s)',d1],['KiB_mean','KiB',d1],['OOB_mean','OOB',d3]],20),
 note('Metrics are pooled across held-out rows. The last CV columns summarize '+key+' across folds. Gap uses '+(cls?'AUC':'R²')+'. Promise 90 targets a quantile and is excluded from the point-model choice.')),select('Rank by',key,metrics,choose)),
 div('grid',card('Fold stability',div('stack',
 table(data.folds.filter(r=>r.task===task&&r.model===detail.model),[['fold','Fold'],[key,key,d3],['train','Train',d3],['gap','Gap',d3],['us_per_row','µs / row',d1]]),
 note('Training and gap columns use '+(cls?'AUC':'R²')+'.')),select('Model',detail.model,t.map(r=>r.model),pick)),
 card('Inner validation',div('',h(Trend,{points:trace.map(r=>[r.step,r.train,r.valid]),domain:[Math.min(0,...trace.flatMap(r=>[r.train,r.valid])),Math.max(1,...trace.flatMap(r=>[r.train,r.valid]))],unit:axis,secondary:true}),note('Teal · training. Orange · validation. Outer fold 1. Steps are epochs, boosting rounds or grid values.')),select('Trace',curve,[...new Set(names)],setCurve))),
 h('details',{className:'card'},h('summary',{},'Diagnostics · residuals, ROC and precision–recall'),h('img',{className:'reportFig',src:'/api/files/diagnostics.png',alt:'Held-out diagnostics'})))
}
export function Risk({data}){
 const [cut,setCut]=useState(Math.round(100*data.meta.threshold)),[cost,setCost]=useState(50),[budget,setBudget]=useState(25000),[miss,setMiss]=useState(250)
 const rows=data.orders,m=confusion(rows,cut/100),[key,pick]=useState('traffic')
 const binned=group(rows.map(r=>({...r,bin:Math.min(9,Math.floor(10*r.probability))})),'bin').sort((a,b)=>a.name-b.name)
 return div('stack',stats(['Flagged',fmt(m.flagged,0),pct(m.flagged/rows.length)+' of orders'],['Precision',rate(m.precision),'Of flagged orders'],['Recall',rate(m.recall),'Of actual low ratings'],['F1 score',d3(m.f1),'At the chosen cut-off']),
 div('grid',card('Alert policy',div('stack',range('Minimum risk',cut,0,100,1,setCut,cut+'%'),
 range('Coupon cost',cost,0,250,5,setCost,'₹'+cost),range('Missed case cost',miss,0,1000,25,setMiss,'₹'+miss),
 range('Budget',budget,0,250000,1000,setBudget,'₹'+fmt(budget,0)),
 div('callout',num('₹'+fmt(cost*m.flagged,0)+' in coupons'),note('₹'+fmt(Math.abs(budget-cost*m.flagged),0)+(cost*m.flagged>budget?' over':' under')+' budget · assumed missed cost ₹'+fmt(m.fn*miss,0)+'. No coupon effect measured.'))),btn('Reset cut-off',()=>setCut(Math.round(100*data.meta.threshold)))),
 card('Confusion matrix',div('stack',div('matrix',h('span'),tag('No alert'),tag('Flagged'),tag('3–5 stars'),div('ok',num(fmt(m.tn,0)),'Correct'),div('bad',num(fmt(m.fp,0)),'False alerts'),tag('≤2 stars'),div('bad',num(fmt(m.fn,0)),'Missed'),div('ok',num(fmt(m.tp,0)),'Caught')),
 note('Rows show the actual outcome. Columns show your decision on held-out predictions. The default cut-off maximizes validation F1.')))),
 div('grid',card('Risk by group',bars(group(rows,key).sort((a,b)=>b.risk-a.risk).map(r=>[r.name,r.risk,fmt(r.n,0)+' orders']),rate),
 select('Group',key,['traffic','city','weather','vehicle','order_hour'],pick)),
 card('Probability calibration',div('',h(Trend,{points:binned.map(g=>[g.name*10+'%',g.risk,g.prob]),domain:[0,1],percent:true,secondary:true,unit:'Risk'}),note('Teal · observed low-rating share. Orange · average predicted risk. Groups use 10-point bands, labeled by lower edge.')))))
}
export function PromiseView({data}){
 const [buffer,set]=useState(8),[k,pick]=useState('city'),rows=data.orders
 const curve=Array.from({length:41},(_,i)=>[i,rows.filter(r=>r.residual<=i).length/rows.length])
 const seg=data.segments.filter(r=>r.feature===k)
 return div('stack',stats(['Target coverage','90%','Conditional deadline'],['Actual coverage',pct(data.meta.coverage),'Five held-out folds'],['Mean buffer',fmt(data.meta.buffer)+' min','Above point estimate'],['Pinball loss',fmt(data.meta.pinball,2),'Lower is better']),
 div('grid',card('What if every order got the same buffer?',div('stack',range('Fixed buffer',buffer,0,40,1,set,buffer+' min'),
 h(Trend,{points:curve,domain:[0,1],percent:true,unit:'Share on time · fixed minutes'}),
 div('callout',num(pct(curve[buffer][1])+' on time'),note(signed(100*(curve[buffer][1]-data.meta.coverage))+' percentage points vs the per-order promise.')))),
 card('Coverage by group',div('stack',bars(seg.map(r=>[r.level,r.coverage,r.n+' orders']),rate),
 note('The model estimates the 90th percentile. The deadline is rounded up and never earlier than the expected time. Coverage is measured on historical validation orders.')),select('Group',k,groups,pick))),
 card('Service reliability',table(seg,[['level','Group'],['n','Orders'],['coverage','On time',rate],['buffer','Buffer (min)',d1],['MAE','MAE',d1],['bias','Mean residual',d1]]),file('segments.csv','Export groups')))
}
export function Explain({data}){
 const [mode,set]=useState(tasks[0]),[method,pick]=useState('permutation'),[key,setKey]=useState('Largest errors')
 const task=taskName(mode),available=data.importance.filter(r=>r.task===task&&r.method===method)
 const fits=[...new Set(available.map(r=>r.model))], [selected,choose]=useState('Forest')
 const model=fits.includes(selected)?selected:fits[0]
 const weights=available.filter(r=>r.model===model)
 const entries=[...new Set(weights.map(r=>r.feature))].map(k=>[clean(k),avg(weights.filter(r=>r.feature===k),'weight')]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,12)
 const match={'Largest errors':()=>true,'Underestimates':r=>r.residual>0,'Overestimates':r=>r.residual<0,'Missed risk':r=>r.low_rating&&r.probability<data.meta.threshold,'False alerts':r=>!r.low_rating&&r.probability>=data.meta.threshold}
 const errors=data.orders.filter(match[key]).sort((a,b)=>Math.abs(b.residual)-Math.abs(a.residual))
 return div('stack',div('toolbar',tabs(tasks,mode,set),div('actions',select('Measure',method,['permutation','coefficient','split'],pick),select('Model',model,fits,choose))),
 div('grid',card('Feature weights',bars(entries,d3),tag(model)),card('How to read it',div('stack',
 div('callout',num({permutation:'Held-out permutation',coefficient:'Conditional slopes',split:'Impurity reduction'}[method]),note({permutation:'Importance is the score loss after one input is shuffled. Correlated inputs can mask each other.',coefficient:'Numeric slopes use standardized units. Category effects use the omitted level. Orange bars are negative. A logistic coefficient is a change in log odds.',split:'Total reduction in the tree’s splitting criterion. A large value indicates frequent or influential splits.'}[method])),
 note('These are global diagnostics for the selected inspection model. They do not prove why one order was late.'),
 h('a',{href:'/api/files/'+task+'_tree.png',className:'btn',target:'_blank',rel:'noreferrer'},'Open decision tree',icon(ArrowUpRight,16))))),
 card('Error review',table(errors,[['id','Order'],['city'],['weather'],['traffic'],['delivery_min','Actual',d1],['expected','Fitted',d1],['residual','Actual − fitted',d1],['probability','Risk',rate],['low_rating','Label']]),select('Slice',key,Object.keys(match),setKey)))
}
export function ModelCard({data}){
 return div('stack',card('Run details',div('details',...data.card.split('\n\n').slice(1).map(s=>{
 const a=s.split('**')
 return h('p',{},a.length>2?num(a[1]):null,(a.length>2?a[2]:s).replaceAll('`',''))
 })),tag(data.meta.version)),
 card('Exports',div('actions',file('model_card.md','Model card'),file('metrics.csv','Comparison'),file('tests.csv','Hypothesis tests'),file('submission.csv','Submission CSV'))),
 note('The submission contains held-out test IDs, minutes and probabilities. Upload manually to the portal. No score shown here is an official leaderboard score.'))
}
