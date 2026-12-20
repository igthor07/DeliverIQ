import React,{useState,useId} from 'react'
import {ChevronDown,ChevronLeft,ChevronRight,ArrowUpRight} from 'lucide-react'
import {avg,fmt,pct,bins,clean,summary,group,roads,skies,valueLabel} from './stats.js'
export const h=React.createElement
export const div=(className,...children)=>h('div',{className},...children)
export const tag=(label)=>h('span',{className:'eyebrow'},label)
export const note=(label)=>h('p',{className:'note'},label)
export const num=(v)=>h('strong',{},v)
export const icon=(I,size=18)=>h(I,{size,strokeWidth:1.8,'aria-hidden':true})
export const btn=(label,click,cls='btn',props={})=>h('button',{type:'button',className:cls,onClick:click,...props},label)
export const link=(label,url)=>h('a',{className:'btn',href:url},label,icon(ArrowUpRight,16))
export const title=(name,right)=>div('title',h('h2',{},name),right)
export const card=(name,body,right,cls='')=>h('section',{className:'card '+cls},name&&title(name,right),body)
export const select=(label,value,options,cb,key='')=>h('label',{className:'select'},label&&h('span',{},label),div('inputwrap',
  h('select',{'aria-label':label||key||'Select',value,onChange:e=>cb(options[e.target.selectedIndex])},
    ...options.map(x=>h('option',{key:String(x),value:x},valueLabel(key,x)))),icon(ChevronDown,14)))
export const tabs=(items,on,cb)=>div('tabs',...items.map(x=>btn(x,()=>cb(x),x===on?'selected':'',{key:x,'aria-pressed':on===x})))
export const stats=(...items)=>div('stats',...items.map(([label,value,sub])=>div('metric',h('span',{},label),num(value),sub&&h('small',{},sub))))
export const range=(label,value,min,max,step,cb,display=value)=>h('label',{className:'slider'},div('row',label,num(display)),
 h('input',{type:'range',min,max,step,value,'aria-label':label,style:{'--fill':100*(value-min)/(max-min)+'%'},onChange:e=>cb(+e.target.value)}))
export function Grid({rows,cols,size=9}){
 const [sort,change]=useState(['',1]),[page,go]=useState(0)
 let [key,dir]=sort
 let data=key?[...rows].sort((a,b)=>a[key]==null?1:b[key]==null?-1:dir*(typeof a[key]==='number'?a[key]-b[key]:String(a[key]).localeCompare(String(b[key])))):rows
 let last=Math.max(0,Math.ceil(rows.length/size)-1),p=Math.min(last,page)
 return div('gridwrap',div('tablewrap',h('table',{},h('thead',{},h('tr',{},...cols.map(([k,label])=>h('th',{key:k},
 btn((label||clean(k))+(k===key?dir>0?' ↑':' ↓':''),()=>{change([k,key===k?-dir:1]);go(0)},'sort'))))),
 h('tbody',{},...data.slice(p*size,p*size+size).map((r,i)=>h('tr',{key:i},...cols.map(([k,_,format])=>h('td',{key:k},r[k]==null?'—':format?format(r[k],r):String(r[k])))))))),
 rows.length===0&&note('No matching rows.'),last>0&&div('pager',btn(icon(ChevronLeft,15),()=>go(p-1),'mini',{'aria-label':'Previous',disabled:!p}),String(p+1)+' / '+(last+1),btn(icon(ChevronRight,15),()=>go(p+1),'mini',{'aria-label':'Next',disabled:p===last})))
}
export const table=(rows,cols,size)=>h(Grid,{rows,cols,size})
export function Hist({a,b,unit='min',names=['Orders','Comparison'],markers=true}){
 const [hover,set]=useState(null)
 const all=b?a.concat(b):a
 if(!all.length)return note('No measurements for this group.')
 const low=Math.min(...all),high=Math.max(...all),count=32,w=490/count,delta=(high-low||1)/count
 const sets=(b?[a,b]:[a]).map(d=>bins(d,low,high,count).map(n=>n/d.length))
 const max=Math.max(...sets.flat()), sorted=[...a].sort((x,y)=>x-y)
 const positions=[.5,.9].map(q=>{const z=q*(sorted.length-1),i=Math.floor(z);return sorted[i]+(sorted[Math.ceil(z)]-sorted[i])*(z-i)})
 const at=x=>30+(x-low)/(high-low||1)*490
 return div('plot',h('svg',{viewBox:'0 0 545 222',role:'img','aria-label':'Frequency distribution'},
 ...[0,.5,1].map(y=>h('g',{key:y},h('path',{d:'M30 '+(192-y*150)+'h490',className:'rule'}),h('text',{x:26,y:196-y*150,textAnchor:'end'},pct(y*max,0)))),
 ...sets.flatMap((s,j)=>s.map((v,i)=>h('rect',{key:j+'_'+i,x:30+i*w+1,y:192-150*v/max,width:w-2,height:150*v/max,rx:2,
 fill:j?'var(--orange)':markers&&low+delta*i>=positions[1]?'var(--gold)':'var(--teal)',opacity:b ? .68 : (hover===null||hover===i?1:.5)}))),
 ...Array.from({length:5},(_,i)=>h('text',{key:'tick'+i,x:30+490*i/4,y:211,textAnchor:'middle'},fmt(low+(high-low)*i/4,Number.isInteger(low)&&high-low>10?0:1))),
 ...(markers?positions.map((v,i)=>h('g',{key:'marker'+i},
 h('path',{d:'M'+at(v)+' '+(17+i*16)+'V192',stroke:'var(--ink)',strokeDasharray:'4 3'}),
 h('text',{x:at(v)+4,y:14+i*16,className:'annotation',textAnchor:at(v)>438?'end':'start'},(i?'P90 ':'Median ')+fmt(v)))):[]),
 ...sets[0].map((_,i)=>h('rect',{key:'hit'+i,x:30+i*w,y:32,width:w,height:162,fill:'transparent',onMouseEnter:()=>set(i),onMouseLeave:()=>set(null)}))),
 div('legend',hover===null?(b?div('keys',...names.map((n,i)=>div('key',div(i?'dot orange':'dot'),n))):'Share of orders · '+unit+' · hover for detail'):
 fmt(low+hover*delta)+'–'+fmt(low+(hover+1)*delta)+' '+unit+'  ·  '+sets.map((s,j)=>names[j]+' '+pct(s[hover])).join('   /   ')))
}
export function Trend({points,unit='',percent=false,domain,secondary=false,secondPercent=percent}){
 const id=useId().replaceAll(':','')
 const [idx,show]=useState(null)
 if(!points.length)return note('No points to plot.')
 const [lo,hi]=domain||[0,Math.max(.01,...points.flatMap(p=>[p[1],secondary?p[2]:0]))*1.08]
 const x=i=>48+i*452/Math.max(1,points.length-1),y=v=>176-151*(v-lo)/(hi-lo||1)
 const line=j=>points.map((p,i)=>(i?'L':'M')+x(i)+' '+y(p[j])).join(' ')
 const label=v=>percent?pct(v,0):fmt(v,hi-lo<2?2:0)
 const v=idx!=null?points[idx]:null
 return div('plot',h('svg',{viewBox:'0 0 535 210',role:'img','aria-label':unit+' trend'},
 h('defs',{},h('linearGradient',{id,x1:0,y1:0,x2:0,y2:1},h('stop',{offset:'0%',stopColor:'var(--teal)',stopOpacity:.23}),h('stop',{offset:'100%',stopColor:'var(--teal)',stopOpacity:0}))),
 ...[0,.25,.5,.75,1].map(u=>h('g',{key:u},h('path',{d:'M48 '+(176-u*151)+'H500',className:'rule'}),h('text',{x:41,y:180-u*151,textAnchor:'end'},label(lo+u*(hi-lo))))),
 h('path',{d:line(1)+'L'+x(points.length-1)+' 176L48 176Z',fill:'url(#'+id+')'}),
 ...[1,2].slice(0,secondary?2:1).map(j=>h('path',{key:j,d:line(j),stroke:j===1?'var(--teal)':'var(--orange)',fill:'none',strokeWidth:2.7,strokeLinejoin:'round'})),
 ...points.map((p,i)=>h('g',{key:i},(i%Math.ceil(points.length/7)===0)&&h('text',{x:x(i),y:199,textAnchor:'middle'},p[0]),
 points.length<=24&&h('circle',{cx:x(i),cy:y(p[1]),r:idx===i?5:3,fill:'var(--teal)',stroke:'var(--paper)',strokeWidth:1.3}),
 h('rect',{x:x(i)-226/Math.max(points.length-1,1),width:453/Math.max(points.length-1,1),height:185,fill:'transparent',onMouseEnter:()=>show(i),onMouseLeave:()=>show(null)})))),
 div('legend',v?v[0]+' · '+(percent?pct(v[1]):fmt(v[1],2))+(secondary?' / '+(secondPercent?pct(v[2]):fmt(v[2],2)):'')+' '+unit:unit+' · hover for detail'))
}
export function Heat({rows,selectCell}){
 const [pick,set]=useState(null)
 const cells=skies.flatMap(s=>roads.map(t=>{
   const data=rows.filter(r=>r.weather===s&&r.traffic===t)
   return {s,t,n:data.length,m:avg(data,'delivery_min')}
 }))
 const valid=cells.map(c=>c.m).filter(Number.isFinite),lo=Math.min(...valid),hi=Math.max(...valid)
 return div('heatwrap',div('heat',h('span'),...roads.map(t=>h('small',{key:t},t)),
 ...skies.flatMap((s,i)=>[h('small',{key:s},s),...cells.slice(i*4,i*4+4).map(c=>{
 const k=(c.m-lo)/(hi-lo||1)
 return btn(c.n?fmt(c.m):'–',()=>selectCell(c.s,c.t),'cell',{key:s+c.t,disabled:!c.n,
   title:s+' · '+c.t+' · '+c.n+' orders',onMouseEnter:()=>set(c),onMouseLeave:()=>set(null),onFocus:()=>set(c),onBlur:()=>set(null),
   style:c.n?{background:'color-mix(in srgb,var(--warm) '+(14+84*k)+'%,var(--paper))',color:k>.54?'#fff':'var(--ink)'}:{}})
 })])),div('legend',pick?pick.s+' / '+pick.t+' · '+pick.n+' orders · '+fmt(pick.m)+' min':'Mean minutes · choose a cell to filter'))
}
export const bars=(rows,formatter=v=>fmt(v))=>{
 const max=Math.max(.000001,...rows.map(r=>Math.abs(r[1])))
 return div('bars',...rows.map(([label,x,sub])=>div('barrow',div('barname',label,sub&&h('small',{},sub)),div('track',h('i',{style:{width:100*Math.abs(x)/max+'%',background:x<0?'var(--orange)':'var(--teal)'}})),num(formatter(x)))))
}
