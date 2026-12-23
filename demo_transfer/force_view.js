import * as T from "three"
const $=id=>document.getElementById(id), create=(tag,parent,txt,cls)=>{
 const el=document.createElement(tag)
 if(txt!=null)el.textContent=txt
 if(cls)el.className=cls
 parent.appendChild(el)
 return el
}
const label={px:"+X",nx:"−X",py:"+Y",ny:"−Y",pz:"+Z",nz:"−Z"}
const names={deployed:"배포 원본",original:"재학습 원본",ahead:"개선 · 힘 분배",axis:"개선 · 회전축"}
const fmt=(x,n=1)=>Number(x).toFixed(n), vec=(...a)=>new T.Vector3(...a)
let D,buffers,cards,axis="nx",step=104,yaw=.28,pitch=.19,serial=0,playing=false,t0=0,when=0,ready=false,enqueued=false
const tips=()=>+$("tips").value, seed=()=>+$("seed").value, scene=()=>+$("scene").value
const current=()=>$("variant").value, base=()=>$("reference").value
const model=name=>name==="deployed"?name:name+seed()
const id=(s,m,dir)=>[s,m,dir].join("-")
const record=(name,s=scene(),m=tips(),dir=axis)=>D.data[model(name)][id(s,m,dir)]
const finite=x=>x==null?"—":fmt(x,3)
function fail(e){$("error").hidden=false;$("error").textContent="재생 자료 오류  "+String(e);console.error(e)}
async function unzip(b64){
 const packed=Uint8Array.from(atob(b64),x=>x.charCodeAt(0))
 return new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
}
async function samples(r){
 const raw=new Int32Array(await unzip(buffers[r.i])), n=r.frames, m=r.tips
 const scales=[1e5,1e3,1e3,1e4,...Array(m).fill(1e4),...Array(10+3*m).fill(1e6)]
 const out=Array.from({length:n},()=>Array(scales.length+1))
 if(raw.length!==n*(scales.length+1))throw Error("trajectory length")
 for(let j=0;j<scales.length;j++){
  let sum=0
  for(let i=0;i<n;i++){sum+=raw[j*n+i];out[i][j]=sum/scales[j]}
 }
 for(let i=0;i<n;i++)out[i][scales.length]=raw[n*scales.length+i]
 return out
}
function request(){if(!enqueued){enqueued=true;requestAnimationFrame(()=>{enqueued=false;paint()})}}
function panel(geo){
 const art=create("article",$("cards")),title=create("div",art,null,"paneltitle")
 const h2=create("h2",title),caption=create("span",title),stage=create("div",art,null,"stage")
 const canvas=create("canvas",stage),fg=create("canvas",stage),halt=create("span",stage,null,"halt")
 fg.setAttribute("aria-hidden","true");halt.hidden=true
 const foot=create("div",art,null,"panelinfo")
 const status=create("div",foot,null,"result"),verdict=create("strong",status),reason=create("small",status)
 const update=create("div",foot,null,"now"),info=create("div",foot,null,"note"),details=create("div",foot,null,"note")
 const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"low-power"})
 const world=new T.Scene(),camera=new T.OrthographicCamera(-.2,.2,.2,-.2,.002,4)
 const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({color:0xc68d4f,roughness:.72,flatShading:true,side:T.DoubleSide}))
 const key=new T.DirectionalLight(0xfff6e5,2.05)
 key.position.set(1,-2,2.4)
 world.add(mesh,key,new T.HemisphereLight(0xfffaff,0xe5e9ff,1.75))
 const rods=Array.from({length:4},()=>{
  const guide=new T.Mesh(new T.CylinderGeometry(.0017,.0017,.043,16),new T.MeshStandardMaterial({color:0x1950a0}))
  const ball=new T.Mesh(new T.SphereGeometry(.003,18,14),new T.MeshStandardMaterial({color:0x1658bc}))
  world.add(guide,ball);return {guide,ball}
 })
 let drag,trial,frames,limit
 fg.onpointerdown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];fg.setPointerCapture(e.pointerId)}
 fg.onpointermove=e=>{if(drag){yaw=drag[2]-(e.clientX-drag[0])*.012;pitch=Math.max(-1.42,Math.min(1.42,drag[3]+(e.clientY-drag[1])*.01));request()}}
 fg.onpointerup=fg.onpointercancel=fg.onlostpointercapture=()=>{drag=null}
 function bind(tag,r,seq){
  trial=r;frames=seq;limit=seq.findIndex(x=>x[1]>=90)
  h2.textContent=tag==="deployed"?"ConDexScale 원본":tag==="original"?"ConDexScale 재학습":names[tag]
  caption.textContent=tag==="deployed"?"Dexonomy":"시드 "+seed()
  canvas.setAttribute("aria-label",h2.textContent+"의 물체 자세")
  art.dataset.pass=String(r.strict)
  verdict.textContent=r.strict?"통과":"실패"
  reason.textContent=r.first_exit!=null?fmt(r.first_exit,3)+"초 자세 이탈":r.strict?"최대 이동 "+fmt(r.max_mm,2)+" mm":r.why.join(" · ")
  info.textContent="정적 ρ "+finite(r.rho)+"　시연 최대 거리 "+fmt(r.max_distance_mm)+" mm"
  details.textContent="동시 접촉 "+fmt(100*r.on)+"%　수직력 최고 "+fmt(r.max_tip_n,2)+" N"
 }
 function render(){
  const w=stage.clientWidth,h=stage.clientHeight,dpr=Math.min(2,devicePixelRatio||1)
  if(!frames||!w||!h)return
  if(fg.width!==Math.round(w*dpr)||fg.height!==Math.round(h*dpr)){
   renderer.setPixelRatio(dpr);renderer.setSize(w,h,false)
   fg.width=Math.round(w*dpr);fg.height=Math.round(h*dpr)
  }
  const ctx=fg.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h)
  const stop=limit>=0&&step>limit, i=Math.min(stop?limit:step,frames.length-1)
  const a=frames[i], m=trial.tips, j=4+m, active=a.at(-1)
  const height=Math.max(.374,.414*h/w)
  camera.top=height/2;camera.bottom=-camera.top;camera.right=height*w/h/2;camera.left=-camera.right
  const center=vec().fromArray(frames[0],j+7)
  camera.position.set(Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch)).add(center)
  camera.up.set(0,0,1);camera.lookAt(center);camera.updateProjectionMatrix()
  mesh.position.fromArray(a,j);mesh.quaternion.set(a[j+4],a[j+5],a[j+6],a[j+3]).normalize()
  let count=0
  for(let k=0;k<4;k++){
   const {guide,ball}=rods[k]
   guide.visible=ball.visible=k<m
   if(k>=m)continue
   const dir=vec(...trial.normals[k]).normalize()
   ball.position.fromArray(a,j+10+k*3)
   guide.position.copy(ball.position).addScaledVector(dir,.023)
   guide.quaternion.setFromUnitVectors(vec(0,1,0),dir)
   if(active&(1<<k))count++
  }
  renderer.render(world,camera)
  function screen(p){const v=p.clone().project(camera);return [(v.x+1)*w/2,(1-v.y)*h/2]}
  function mark(p,r,fill,edge){
   const [x,y]=screen(p)
   ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI)
   ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=edge;ctx.lineWidth=1.5;ctx.stroke()
  }
  for(let k=0;k<m;k++){
   const on=active&(1<<k)
   mark(rods[k].ball.position,3.6,on?"#1458ad":"white",on?"white":"#1458ad")
  }
  const com=vec().fromArray(a,j+7)
  mark(com,3,"white","#9e2a5a")
  if(a[3]>.02){
   const [x,y]=screen(com),[xx,yy]=screen(com.clone().addScaledVector(vec(...D.axes[trial.axis]),a[3]*.016))
   const len=Math.hypot(xx-x,yy-y)
   if(len>4){
    ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(yy-y,xx-x))
    ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(len,0)
    ctx.strokeStyle="white";ctx.lineWidth=6;ctx.stroke();ctx.strokeStyle="#a62057";ctx.lineWidth=3;ctx.stroke()
    ctx.beginPath();ctx.moveTo(len+5,0);ctx.lineTo(len-6,-5);ctx.lineTo(len-6,5);ctx.fillStyle="#a62057";ctx.fill();ctx.restore()
   }
  }
  ctx.fillStyle="#39546e";ctx.font="12px system-ui";ctx.fillText("50 mm",11,h-20);ctx.fillRect(11,h-14,.05*h/height,2)
  halt.hidden=!stop;halt.textContent=fmt(a[0],2)+"초 정지"
  update.textContent=fmt(a[1],2)+" mm　"+fmt(a[2])+"°　접촉 "+count+" / "+m
 }
 return {render,bind}
}
function paint(){
 if(!ready)return
 cards.forEach(p=>p.render())
 $("clock").textContent=fmt(step*.01,2)+" / 2.00 s"
 $("time").value=step
 const t=step*.01
 const factor=t<.75||t>=1.35?0:t<.85?.5-.5*Math.cos(Math.PI*(t-.75)/.1):t<1.25?1:.5+.5*Math.cos(Math.PI*(t-1.25)/.1)
 $("force").textContent="세계 "+label[axis]+"   외력 "+fmt(5*factor,2)+" N"
}
function pause(){
 playing=false;$("play").textContent="재생"
}
function tick(){
 if(!playing)return
 step=Math.min(200,when+Math.floor((performance.now()-t0)*+$("speed").value/10))
 paint()
 if(step>=200)pause()
 else requestAnimationFrame(tick)
}
function play(){
 if(!ready)return
 if(playing){pause();return}
 if(step>=200)step=0
 when=step;t0=performance.now();playing=true;$("play").textContent="멈춤";tick()
}
function tally(){
 const namesToShow=["deployed","original","ahead","axis"]
 for(const part of namesToShow){
  const tags=part==="deployed"?[part]:D.seeds.map(s=>part+s)
  let a=0,b=0,c=0
  for(const tag of tags){
   const rows=Object.values(D.data[tag])
   a+=rows.filter(x=>x.strict).length
   b+=rows.filter(x=>x.strict&&x.near).length
   for(const k of D.ids)for(const m of [3,4])c+=Object.keys(label).every(d=>D.data[tag][id(k,m,d)].strict)?1:0
  }
  const row=create("tr",$("stats"))
  create("td",row,names[part])
  for(const v of [a,b,c])create("td",row,v%tags.length?fmt(v/tags.length):String(v/tags.length))
 }
}
function comparison(){
 const matrix=$("matrix"),counts={new:0,base:0,both:0,none:0}
 const words={new:"새 모델만",base:"원본만",both:"둘 다",none:"실패"}
 matrix.replaceChildren()
 create("span",matrix,"시연")
 for(const k in label)create("span",matrix,label[k],k===axis?"chosen":"")
 for(const k of D.ids){
  const name="K"+String(k).padStart(2,"0")
  create("span",matrix,name,k===scene()?"chosen":"")
  for(const dir in label){
   const a=record(base(),k,tips(),dir).strict,b=record(current(),k,tips(),dir).strict
   const outcome=a?(b?"both":"base"):(b?"new":"none")
   counts[outcome]++
   const btn=create("button",matrix,words[outcome],outcome)
   btn.setAttribute("aria-label",name+" "+label[dir]+" "+(outcome==="none"?"모두 실패":words[outcome]+" 통과"))
   btn.setAttribute("aria-current",k===scene()&&axis===dir?"true":"false")
   btn.onclick=()=>{$("scene").value=k;axis=dir;step=104;change();$("workspace").scrollIntoView({block:"start"})}
  }
 }
 $("overview").textContent="팁 "+tips()+"개 · 시드 "+seed()+"　/　"+names[base()]+"와 "+names[current()]
 $("count").replaceChildren()
 for(const key of ["new","base","both","none"]){
  create("span",$("count"),(key==="none"?"둘 다 실패":words[key]+" 통과")+" "+counts[key]+"회",key)
 }
}
async function change(){
 pause();ready=false;const token=++serial
 document.body.dataset.loading="yes"
 const tags=["deployed","original",current()],rows=tags.map(name=>record(name))
 if(rows.some(r=>!r))throw Error("unknown scene")
 const trajectories=await Promise.all(rows.map(samples))
 if(token!==serial)return
 for(let i=0;i<cards.length;i++)cards[i].bind(tags[i],rows[i],trajectories[i])
 for(const btn of $("angles").children)btn.setAttribute("aria-pressed",String(btn.dataset.dir===axis))
 $("case").replaceChildren()
 create("span",$("case"),"K"+String(scene()).padStart(2,"0")+"　다리 "+D.data.deployed[id(scene(),tips(),axis)].id.split("leg")[1]+"　/　팁 "+tips()+"개　")
 create("strong",$("case"),label[axis]+" 방향")
 comparison()
 ready=true;paint()
 document.body.dataset.loading="no";document.body.dataset.selected=id(scene(),tips(),axis)
}
async function start(){
 D=JSON.parse(new TextDecoder().decode(await unzip($("info").textContent)))
 buffers=$("traces").textContent.split("\n")
 if(buffers.length!==2520)throw Error("frame set")
 $("info").remove();$("traces").remove()
 for(const k of D.ids){
  const opt=create("option",$("scene"),"K"+String(k).padStart(2,"0")+"  다리 "+D.data.deployed[id(k,4,"px")].id.split("leg")[1])
  opt.value=k
 }
 $("scene").value=19
 const geo=new T.BufferGeometry()
 geo.setAttribute("position",new T.Float32BufferAttribute(D.mesh.v.map(x=>x/1e6),3))
 geo.setIndex(D.mesh.f);geo.computeVertexNormals()
 $("error").hidden=true;$("workspace").hidden=false
 cards=[panel(geo),panel(geo),panel(geo)]
 for(const [dir,txt] of Object.entries(label)){
   const el=create("button",$("angles"),txt);el.dataset.dir=dir
   el.onclick=()=>{axis=dir;change().catch(fail)}
 }
 for(const k of ["tips","seed","scene","variant"])$(k).onchange=()=>change().catch(fail)
 $("reference").onchange=comparison
 $("play").onclick=play;$("begin").onclick=()=>{pause();step=0;paint()}
 $("time").oninput=()=>{pause();step=+$("time").value;paint()}
 $("speed").onchange=()=>{if(playing){when=step;t0=performance.now()}}
 $("reset").onclick=()=>{yaw=.28;pitch=.19;request()}
 $("state").textContent="드래그로 함께 회전　● 접촉　○ 비접촉　분홍 화살표는 외력 방향"
 window.addEventListener("resize",request)
 document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()})
 tally()
 await change()
 document.body.dataset.ready=String(buffers.length)
}
start().catch(fail)
