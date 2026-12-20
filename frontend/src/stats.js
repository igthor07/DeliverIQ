export const roads=['Low','Medium','High','Jam']
export const skies=['Clear','Cloudy','Rain','Fog','Storm','Unknown']
export const vehicles=['bicycle','e-bike','scooter','motorbike']
export const days=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
export const fmt=(n,d=1)=>Number.isFinite(n)?n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}):'—'
export const pct=(n,d=1)=>Number.isFinite(n)?fmt(100*n,d)+'%':'—'
export const signed=(x,d=1)=>(x>0?'+':'')+fmt(x,d)
export const mean=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:NaN
export const avg=(rows,k)=>mean(rows.map(r=>r[k]))
export const quant=(sorted,p)=>{
  if(!sorted.length)return NaN
  const i=(sorted.length-1)*p,l=Math.floor(i)
  return sorted[l]+(i-l)*(sorted[Math.ceil(i)]-sorted[l])
}
export function summary(rows,key='delivery_min'){
 const x=rows.map(r=>r[key]).filter(Number.isFinite).sort((a,b)=>a-b)
 const m=mean(x),v=mean(x.map(t=>(t-m)**2))
 return {n:x.length,mean:m,med:quant(x,.5),q1:quant(x,.25),q3:quant(x,.75),p90:quant(x,.9),max:x.at(-1),min:x[0],sd:x.length>1?Math.sqrt(v*x.length/(x.length-1)):NaN,skew:v?mean(x.map(t=>(t-m)**3))/v**1.5:NaN}
}
export function group(rows,k){
 const map=new Map()
 for(const row of rows){
  const a=row[k]
  if(!map.has(a))map.set(a,[])
  map.get(a).push(row)
 }
 return Array.from(map,([name,x])=>({name,n:x.length,mean:avg(x,'delivery_min'),risk:avg(x,'low_rating'),coverage:avg(x,'covered'),mae:mean(x.map(r=>Math.abs(r.residual))),prob:avg(x,'probability')}))
}
export function bins(items,lo,hi,count){
 const out=Array.from({length:count},()=>0)
 const step=(hi-lo||1)/count
 for(const x of items)if(Number.isFinite(x))out[Math.min(count-1,Math.max(0,Math.floor((x-lo)/step)))]++
 return out
}
export function confusion(rows,cut){
 let tn=0,fp=0,fn=0,tp=0
 for(const r of rows){
  if(r.probability>=cut){if(r.low_rating)tp++;else fp++}
  else if(r.low_rating)fn++
  else tn++
 }
 return {tn,fp,fn,tp,precision:tp/(tp+fp),recall:tp/(tp+fn),f1:2*tp/(2*tp+fp+fn),flagged:tp+fp}
}
export function contrast(rows,test){
 const get=r=>test.field==='peak'?Number([12,13,14,20,21,22].includes(r.order_hour)):test.field==='long'?Number(r.distance_km>=6):r[test.field]
 return [test.first,test.second].map(value=>rows.filter(r=>get(r)===value))
}
export function time(hour,mins=0){
 let t=hour*60+Math.round(mins)
 return String(Math.floor(t/60)%24).padStart(2,'0')+':'+String(t%60).padStart(2,'0')+(t>=1440?' +1d':'')
}
export const labels={city:'City',weather:'Weather',traffic:'Traffic',vehicle:'Vehicle',weekday:'Day',festival_day:'Festival',order_hour:'Order hour',items:'Items',multiple_deliveries:'Extra deliveries',restaurant_prep_min:'Prep time (min)',rider_rating:'Rider rating',rider_experience_months:'Experience (mo)',distance_km:'Distance (km)',restaurant_rating:'Restaurant rating',delivery_min:'Delivery time (min)',low_rating:'Low rating',peak:'Peak hours',distance_band:'Distance group'}
export const clean=k=>labels[k]||String(k).replaceAll('_',' ')
export const valueLabel=(key,x)=>x==='All'?x:key==='order_hour'?time(x):key==='festival_day'?['Ordinary','Festival'][x]:labels[x]||String(x)
