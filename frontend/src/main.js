import React,{useState,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {LayoutDashboard,Database,FlaskConical,Route,ArrowLeftRight,ChartColumn,ShieldAlert,Timer,ScanSearch,FileText,PanelLeft,Sun,Moon,ChevronRight,Download,RefreshCw,Menu,X} from 'lucide-react'
import {h,div,tag,note,num,icon,btn,link} from './widgets.js'
import {Overview,Explorer,Lab,Predictor,Compare,usePredictions} from './operations.js'
import {Models,Risk,PromiseView,Explain,ModelCard} from './validation.js'
import '@fontsource-variable/manrope'
import '@fontsource-variable/dm-sans'
import './style.css'

const routes=[
 ['overview','Overview',LayoutDashboard,Overview,'Operations'],
 ['predict','Delivery predictor',Route,Predictor],
 ['compare','Compare scenarios',ArrowLeftRight,Compare],
 ['explore','Data explorer',Database,Explorer,'Analysis'],
 ['lab','Statistics lab',FlaskConical,Lab],
 ['risk','Customer risk',ShieldAlert,Risk],
 ['promise','Promise engine',Timer,PromiseView],
 ['models','Model arena',ChartColumn,Models,'Validation'],
 ['explain','Explainability',ScanSearch,Explain],
 ['card','Model card',FileText,ModelCard]
]
class Boundary extends React.Component{
 constructor(props){super(props);this.state={error:null}}
 static getDerivedStateFromError(error){return {error}}
 render(){return this.state.error?div('warn',num('This view could not load.'),note(this.state.error.message),btn('Refresh',()=>location.reload())):this.props.children}
}
function Dashboard({data}){
 const [page,setPage]=useState(location.hash.slice(1)||'overview')
 const [dark,setDark]=useState(localStorage.getItem('iq-theme')==='dark')
 const [slim,collapse]=useState(false),[drawer,expand]=useState(false)
 const [order,update]=useState(data.demo),[results,error]=usePredictions([order])
 const current=routes.find(r=>r[0]===page)||routes[0]
 const [id,name,I,View]=current
 const go=k=>{location.hash=k;expand(false)}
 useEffect(()=>{
   const navigate=()=>{setPage(location.hash.slice(1));window.scrollTo(0,0);expand(false)}
   const esc=e=>{if(e.key==='Escape')expand(false)}
   window.addEventListener('hashchange',navigate);window.addEventListener('keydown',esc)
   return ()=>{window.removeEventListener('hashchange',navigate);window.removeEventListener('keydown',esc)}
 },[])
 function theme(){localStorage.setItem('iq-theme',dark?'light':'dark');setDark(!dark)}
 return div('shell'+(dark?' night':'')+(slim?' slim':'')+(drawer?' open':''),
 drawer&&btn('',()=>expand(false),'veil',{'aria-label':'Close menu'}),
 h('aside',{},div('brand',h('img',{src:'/mark.svg',alt:'',width:38,height:38}),h('b',{},'Deliver',h('em',{},'IQ')),btn(icon(X),()=>expand(false),'close',{'aria-label':'Close'})),
 h('nav',{},...routes.flatMap(([k,label,Icon,Component,section])=>[section&&tag(section),
 btn([icon(Icon,18),h('span',{},label)],()=>go(k),k===id?'nav active':'nav',{title:label,'aria-label':label,'aria-current':k===id?'page':undefined})])),
 div('foot',div('avatar','T11'),div('owner',num('Team 11'),h('small',{},'Team 11 · C-DAC')))),
 h('main',{},h('header',{},div('actions',btn(icon(PanelLeft),()=>collapse(!slim),'mini desktop',{'aria-label':'Toggle sidebar'}),
 btn(icon(Menu),()=>expand(true),'mini mobile',{'aria-label':'Open menu'}),h('span',{className:'crumb'},'Workspace'),div('crumb',icon(ChevronRight,14)),num(name)),
 div('actions',div('modelstatus',div('dot'),'Models ready'),btn(icon(dark?Sun:Moon),theme,'mini',{'aria-label':'Switch theme',title:'Switch theme'}),
 h('a',{className:'btn export',href:'/api/files/submission.csv','aria-label':'Save submission CSV'},icon(Download,16),h('span',{},'Submission')))),
 div('content',div('pagehead',div('',tag('DeliverIQ   /   '+String(routes.indexOf(current)+1).padStart(2,'0')),h('h1',{},id==='overview'?'Delivery overview':name)),id==='overview'&&btn([icon(ArrowLeftRight,16),'Compare vehicles'],()=>go('compare'),'btn primary')),
 error&&['predict','overview'].includes(id)&&div('warn',error),
 h(Boundary,{key:id},h('article',{key:id},h(View,{data,go,order,update,out:results?.[0],pending:!results&&!error}))),
 h('footer',{},'DeliverIQ  /  Team 11',h('span',{},'Local run · '+data.meta.version)))))
}
function App(){
 const [data,set]=useState(null),[err,fail]=useState('')
 useEffect(()=>{fetch('/api/dashboard').then(r=>{if(!r.ok)throw Error('Status '+r.status);return r.json()}).then(set).catch(e=>fail(e.message))},[])
 return data?h(Dashboard,{data}):div('splash',h('img',{src:'/mark.svg',width:58,alt:''}),h('h2',{},err?'Reports unavailable':'Loading DeliverIQ…'),
 err?div('',note(err+' · Review docker compose logs api train'),btn('Retry',()=>location.reload())):div('pulse'))
}
createRoot(document.getElementById('root')).render(h(Boundary,{},h(App)))
