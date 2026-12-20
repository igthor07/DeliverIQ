// A small, dependency-free reference fit for the official CSVs (unquoted fields).
// Run from the offline companion, or use the container's sklearn pipeline for the full study.
function reference(train,test,sample,extended){
 const rows=s=>s.trim().split(/\r?\n/).slice(1).map(x=>x.split(','))
 const tr=rows(train),te=rows(test),sm=rows(sample)
 if(tr.length!==4000||te.length!==1500||sm.length!==1500||new Set(te.map(r=>r[0])).size!==1500||te.some((r,i)=>r[0]!==sm[i][0]||r.length!==15)||tr.some(r=>r.length!==17))throw Error("Check data shape and test IDs")
 function features(r){
  const [id,city,d,p,it,h,day,w,t,rating,x,v,fest,multi,restaurant]=r
  const coding=(value,levels)=>levels.split(' ').map(level=>Number(value===level))
  const road=coding(t,'Medium High Jam'), vehicle=coding(v,'scooter e-bike bicycle'), weather=coding(w||'Unknown','Cloudy Rain Storm Fog Unknown')
  let a=[1,+d,+p,+it,+h,+rating,+x,+fest,+multi,+restaurant,...coding(city,'Delhi Hyderabad Bengaluru Pune'),...coding(day,'Tue Wed Thu Fri Sat Sun'),...road,...vehicle,...weather]
  if(extended){
    const rush=Number([12,13,14,20,21,22].includes(+h))
    a.push(rush,...[...road,...vehicle,...weather].map(z=>d*z),Math.min(+x,12),Number(+x<6),Number(+x>=24))
    for(const z of road)for(const y of vehicle)a.push(z*y*d)
  }
  return a
 }
 const X=tr.map(features), y=tr.map(r=>+r[15]), c=tr.map(r=>+r[16]), n=y.length
 const dot=(a,b)=>{let s=0;for(let j=0;j<a.length;j++)s+=a[j]*b[j];return s}
 const sigmoid=t=>1/(1+Math.exp(-Math.max(-35,Math.min(35,t))))
 // Solve the penalized normal equations by Cholesky decomposition.
 function fit(idx,cls){
  const p=X[0].length, beta=new Float64Array(p)
  for(let iter=0;iter<(cls?25:1);iter++){
   const A=Array.from({length:p},()=>new Float64Array(p)),u=new Float64Array(p)
   for(const i of idx){
    const a=X[i],q=cls?sigmoid(dot(a,beta)):0,W=cls?q*(1-q):1,res=cls?c[i]-q:y[i]
    for(let j=0;j<p;j++)if(a[j]){
     u[j]+=res*a[j]
     for(let k=0;k<=j;k++)A[j][k]+=W*a[j]*a[k]
    }
   }
   const pen=cls?(extended?6:1):(extended?5:0)
   for(let j=0;j<p;j++){
    if(j){A[j][j]+=pen;u[j]-=pen*beta[j]}
    for(let k=0;k<=j;k++){
     let val=A[j][k]
     for(let l=0;l<k;l++)val-=A[j][l]*A[k][l]
     A[j][k]=k===j?Math.sqrt(val):val/A[k][k]
    }
    for(let k=0;k<j;k++)u[j]-=A[j][k]*u[k]
    u[j]/=A[j][j]
   }
   let diff=0
   for(let j=p-1;j>=0;j--){
    for(let k=j+1;k<p;k++)u[j]-=A[k][j]*u[k]
    u[j]/=A[j][j];beta[j]+=u[j];diff=Math.max(diff,Math.abs(u[j]))
   }
   if(diff<1e-8)break
  }
  return Array.from(beta)
 }
 const trainPair=idx=>[fit(idx,false),fit(idx,true)]
 const predict=(row,pair)=>[Math.max(0,dot(features(row),pair[0])),sigmoid(dot(features(row),pair[1]))]
 function metrics(ids,pred){
  const sum=f=>ids.reduce((s,i)=>s+f(i),0),avg=sum(i=>y[i])/ids.length
  const sse=sum(i=>(y[i]-pred[i][0])**2)
  const r2=1-sse/sum(i=>(y[i]-avg)**2),P=sum(i=>c[i]),N=ids.length-P
  let wins=0, neg=0
  const order=[...ids].sort((a,b)=>pred[a][1]-pred[b][1])
  for(let j=0;j<order.length;){
   let k=j,pos=0
   while(k<order.length&&pred[order[k]][1]===pred[order[j]][1])pos+=c[order[k++]]
   const count=k-j-pos;wins+=pos*(neg+count/2);neg+=count;j=k
  }
  const auc=wins/(P*N)
  return {r2,auc,mae:sum(i=>Math.abs(y[i]-pred[i][0]))/ids.length,rmse:Math.sqrt(sse/ids.length),score:50*(Math.max(0,r2)+Math.max(0,2*auc-1))}
 }
 const ids=X.map((_,i)=>i),seen=[0,0],fold=c.map(label=>seen[label]++%5),pred=[],folds=[]
 for(let j=0;j<5;j++){
  const pair=trainPair(ids.filter(i=>fold[i]!==j)),valid=ids.filter(i=>fold[i]===j)
  for(const i of valid)pred[i]=predict(tr[i],pair)
  folds.push(metrics(valid,pred))
 }
 const model=trainPair(ids),csv=['id,delivery_min,low_rating']
 for(const r of te){
  const [m,q]=predict(r,model)
  if(!Number.isFinite(m)||m<0||!(q>=0&&q<=1))throw Error('Invalid prediction')
  csv.push([r[0],m.toFixed(6),q.toFixed(9)].join(','))
 }
 return {csv:csv.join('\n')+'\n',model,folds,pooled:metrics(ids,pred),predict:r=>predict(r,model)}
}