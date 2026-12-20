import {h,div,num,tag,icon,btn} from './widgets.js'
import {fmt,pct,time} from './stats.js'
import {ArrowUpRight,CloudRain,MapPin,Clock3} from 'lucide-react'

// Decorative city silhouettes. This never plots invented geographical coordinates.
function street(vehicle,rain){
 const bike=vehicle==='bicycle'||vehicle==='e-bike'
 const blocks=Array.from({length:17},(_,i)=>{
  const ht=[45,66,91,47,38,79,133,71,57,96,75,117,92,102,46,72,66][i]
  let x=i*31-12,windows=''
  for(let j=0;j<ht-17;j+=12)for(let k=0;k<3;k++)if((j+k+i)%5!==0)
     windows+='<rect x="'+(x+4+7*k)+'" y="'+(185-ht+j)+'" width="3" height="6" fill="'+((j+k+i)%7?'#205455':'#e2b16b')+'"/>'
  return '<path fill="#174647" d="M'+x+' 183v-'+ht+'h27v'+ht+'Z"/>'+windows
 }).join('')
 const shower=rain?Array.from({length:27},(_,i)=>'<path class="rain" d="M'+(17*i+9)+' '+(i*37%112)+'l-6 12" style="animation-delay:-'+i%7/5+'s"/>').join(''):''
 return `<svg viewBox="0 0 510 260" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Illustrated courier crossing a city from the restaurant to the customer">
 <circle cx="310" cy="104" r="93" fill="#245453"/><circle cx="310" cy="104" r="75" fill="#37615b"/><circle cx="310" cy="104" r="56" fill="#fdb76f"/>
 <g opacity=".86">${blocks}</g><g stroke="#b8dcd4" stroke-width="2" opacity=".3">${shower}</g>
 <path d="M0 192Q114 163 262 186T520 172V265H0Z" fill="#143739"/>
 <path d="M12 166h34q20 0 20 20v14q0 25 25 25h310q32 0 32-32v-48q0-18 18-18h28" fill="none" stroke="#97d5b8" stroke-width="2.4" stroke-dasharray="5 8" class="trail"/>
 <g transform="translate(410 47)"><path d="M24 62Q-24 4 22 0Q73 0 24 62" fill="#fc673c"/><circle cx="23" cy="23" r="14" fill="#fff5d8"/><path d="M14 23l9-8 9 8v8H14Z" fill="#153736"/></g>
 <g transform="translate(38 116)" stroke="#173334" stroke-width="2"><rect y="18" width="53" height="33" fill="#ffdc9a"/><path fill="#ff7650" d="M-5 20L3 0H50L58 20Z"/><path d="M10 20l4-20M27 20V0M43 20L39 0" stroke="#fff2ca" stroke-width="7"/><path fill="#1b4847" d="M7 29h13v21H7ZM27 29h17v13H27Z"/></g>
 <ellipse cx="254" cy="210" rx="120" ry="6" fill="#091e20" opacity=".72"/>
 <g stroke="#0d282b" stroke-linejoin="round" stroke-linecap="round" stroke-width="4">
 ${[177,324].map(x=>`<g transform="translate(${x} 175)"><circle r="34" fill="#10272a"/><circle r="26" fill="${bike?'#2a5657':'#e6e2cd'}" stroke="#bcd5c4" stroke-width="2"/><path d="M0 -24V24M-24 0H24M-17 -17L17 17M17 -17L-17 17" stroke="#557975" stroke-width="2"/><circle r="6" fill="#ffb05a"/></g>`).join('')}
 <g class="courier">
 ${bike?'<path d="M177 175L214 124L242 175H177M242 175L296 122L214 124M324 175L286 102H305M214 124L208 113" stroke="#fd713f" stroke-width="7" fill="none"/><path d="M199 112h26" stroke-width="8"/>':'<path fill="#ff6636" d="M135 167Q139 123 175 120H228L245 161H277Q310 134 286 105L308 97Q331 143 288 180H233Q209 131 135 167Z"/><path d="M161 116h71" stroke-width="12"/><path d="M288 158Q313 117 355 151" fill="#ff8444"/><path d="M298 112L324 106L317 90H288Z" fill="#ffb34d"/>'}
 <rect x="131" y="57" width="62" height="57" rx="8" fill="#ff693d"/><path d="M136 74h55M152 58v14" fill="none"/><path d="M151 86h12q11 0 11 8t-11 8h-10v-7h9" stroke="white" fill="none" stroke-width="3"/>
 <path d="M219 110Q236 108 265 133L247 166L230 163L238 143L205 127Z" fill="#15353a"/><path d="M234 158l20 1 14 12h-39Z" fill="#fef0d4"/>
 <path d="M195 117Q186 86 226 58L246 67Q252 82 230 119Z" fill="#ffa64a"/>
 <path d="M226 76L255 102L294 99" fill="none" stroke-width="15"/><path d="M226 76L255 102L285 99" stroke="#ffbf69" fill="none" stroke-width="9"/>
 <path d="M227 54L231 36L258 40L255 60L239 70Z" fill="#f0a067"/><path d="M223 53Q214 24 243 23Q261 24 263 38L272 43H236L232 58Z" fill="#ff6636"/><path d="M245 48h9" stroke-width="6"/>
 </g></g><path d="M100 88H56M115 100H80M110 126H99" stroke="#75bbb2" stroke-width="3" stroke-linecap="round"/></svg>`
}
export function Journey({order:o,out,open,busy=false,cut=.5}){
 const rain=['Rain','Storm'].includes(o.weather)
 return div('hero',div('art',h('div',{dangerouslySetInnerHTML:{__html:street(o.vehicle,rain)}})),
 div('heroinner',div('heroTop',tag('Checkout estimate'),div('status',busy?'Updating…':o.vehicle)),
 h('h2',{},o.city,' · ',o.weekday,' ',time(o.order_hour)),
 div('weather',icon(rain?CloudRain:MapPin,16),o.distance_km+' km  /  '+o.weather+'  /  '+o.traffic+' traffic'),
 out&&!busy?div('readout',num(fmt(out.minutes)),h('span',{},'min'),div('eta',icon(Clock3,14),'ETA '+time(o.order_hour,out.minutes))):div('readout',num('···')),
 div('pair',div('',h('small',{},'Two-star risk'),h('b',{className:out&&out.risk>=cut?'amber':''},out&&!busy?pct(out.risk):'—')),
 div('',h('small',{},'Promise by'),num(out&&!busy?time(o.order_hour,out.promise):'—'))),
 open&&btn(['Edit order ',icon(ArrowUpRight,16)],open,'btn tangerine')))
}
