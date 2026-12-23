import * as T from "three"
const $=id=>document.getElementById(id), n=(x,p=1)=>Number(x).toFixed(p)
const element=(type,parent,cl,text)=>{const z=document.createElement(type);if(cl)z.className=cl;if(text!=null)z.textContent=text;parent.appendChild(z);return z}
let D,S,sceneKey=6,panels,selected=10,level=10,at=92,playing=false,stamp,originAt,dirty=false
const reset=()=>{yaw=.13;pitch=.19;request()}
let yaw=.13,pitch=.19
const get=i=>S.trials[i+1][level]
const position=i=>i<0?"원본":i===0?"초기":i===10?"현재":n(S.delta*i/10)+" mm"
const vec=(...a)=>new T.Vector3(...a)
function request(){if(!dirty){dirty=true;requestAnimationFrame(()=>{dirty=false;paint()})}}
function panel(idx,geo){
 const card=element("article",$("panels")),head=element("div",card,"row")
 const title=element("h2",head),info=element("small",head)
 const stage=element("div",card,"stage"),canvas=element("canvas",stage),overlay=element("canvas",stage)
 overlay.setAttribute("aria-hidden","true")
 const frozen=element("span",stage,"freeze")
 const status=element("div",card,"status"),now=element("div",status,"muted"),outcome=element("div",status),why=element("div",status,"muted")
 const world=new T.Scene(),renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:"low-power"})
 const camera=new T.OrthographicCamera(-.2,.2,.2,-.2,.002,4)
 const leg=new T.Mesh(geo,new T.MeshStandardMaterial({color:0xc69761,flatShading:true,roughness:.74,side:T.DoubleSide}))
 const l=new T.DirectionalLight(0xfff4e4,2.1);l.position.set(1,-2,2)
 world.add(leg,l,new T.HemisphereLight(0xfffaff,0xe5e9fe,1.75))
 const rods=Array.from({length:4},()=>{const rod=new T.Mesh(new T.CylinderGeometry(.0017,.0017,.043,16),new T.MeshStandardMaterial({color:0x275898}));world.add(rod);return rod})
 let drag=null
 overlay.onpointerdown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];overlay.setPointerCapture(e.pointerId)}
 overlay.onpointermove=e=>{if(!drag)return;yaw=drag[2]-(e.clientX-drag[0])*.012;pitch=Math.min(1.43,Math.max(-1.43,drag[3]+(e.clientY-drag[1])*.01));request()}
 overlay.onpointerup=overlay.onpointercancel=overlay.onlostpointercapture=()=>{drag=null}
 let trial,freeze,loc,normal
 function choose(i){
  loc=i;trial=get(i);freeze=trial.frames.findIndex(x=>x[1]>=90*D.scales[1])
  normal=S.normals[i===-1?-1:0].map(a=>vec(...a))
  title.textContent=idx===0?"ConDexScale 원본":idx===1?"기존 파이프라인":i===10?"개선 파이프라인":i===0?"초기 위치":"중간 위치 실험"
  info.textContent=idx===0?"Net1 + Net2":idx===1?"focused":i===10?"prn_stats":n(S.delta*i/10)+" mm"
  canvas.setAttribute("aria-label",title.textContent+"의 3차원 자세")
  outcome.className="verdict"+(trial.passed?"":" fail")
  const detail=trial.exit!=null?n(1000*trial.exit,1)+" ms 자세 이탈":trial.passed?"최대 이동 "+n(trial.peak,2)+" mm":trial.why.join(" · ")
  outcome.textContent=(trial.passed?"통과":"실패")+"  ·  "+detail
  why.textContent=trial.exit!=null?"이탈 후 90 mm 이상 이동하면 화면 정지":"동시 접촉 "+n(trial.fraction*100)+"% · 최대 수직력 "+n(trial.peak_n)+" N"
  card.dataset.pass=String(trial.passed)
 }
 function render(){
  const w=stage.clientWidth,h=stage.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1)
  if(!w||!h)return
  if(overlay.width!==Math.round(w*dpr)||overlay.height!==Math.round(h*dpr)){
    renderer.setPixelRatio(dpr);renderer.setSize(w,h,false);overlay.width=Math.round(w*dpr);overlay.height=Math.round(h*dpr)
  }
  const c=overlay.getContext("2d");c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h)
  const stop=freeze>=0&&at>freeze,index=Math.min(stop?freeze:at,trial.frames.length-1)
  const a=trial.frames[index].map((x,i)=>x/D.scales[i])
  const span=Math.max(.376,.406*h/w)
  camera.top=span/2;camera.bottom=-camera.top;camera.right=span*w/h/2;camera.left=-camera.right
  const center=vec(.028,0,-.003)
  camera.position.set(Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch)).add(center)
  camera.up.set(0,0,1);camera.lookAt(center);camera.updateProjectionMatrix()
  leg.position.fromArray(a,8);leg.quaternion.set(a[12],a[13],a[14],a[11]).normalize()
  const pts=rods.map((rod,i)=>{
    const p=vec().fromArray(a,18+3*i),dir=normal[i].normalize()
    rod.position.copy(p).addScaledVector(dir,.023)
    rod.quaternion.setFromUnitVectors(vec(0,1,0),dir)
    rod.material.color.set(loc>=0&&i===S.index?0xb95800:0x275898)
    return p
  })
  renderer.render(world,camera)
  function point(v){const p=v.clone().project(camera);return [(p.x+1)*w/2,(1-p.y)*h/2]}
  function ring(x,y,r,fill,stroke,width){c.beginPath();c.arc(x,y,r,0,2*Math.PI);if(fill){c.fillStyle=fill;c.fill()}c.strokeStyle=stroke;c.lineWidth=width;c.stroke()}
  const com=vec().fromArray(a,15),origin=vec().fromArray(trial.frames[0].map((x,i)=>x/D.scales[i]),15)
  const [cx,cy]=point(com),[ox,oy]=point(origin)
  if(Math.hypot(cx-ox,cy-oy)>4){c.beginPath();c.moveTo(ox,oy);c.lineTo(cx,cy);c.strokeStyle="#953755";c.lineWidth=1.5;c.stroke();ring(ox,oy,4,null,"#953755",1.5)}
  ring(cx,cy,3.6,"#152f4a","#fff",1.2)
  if(a[3]>.03){
   const [u,v]=point(com.clone().addScaledVector(vec(1,0,0),.009*a[3]+.012))
   if(Math.hypot(u-cx,v-cy)>5){
    c.save();c.translate(cx,cy);c.rotate(Math.atan2(v-cy,u-cx));const len=Math.hypot(u-cx,v-cy)
    c.beginPath();c.moveTo(0,0);c.lineTo(len,0);c.strokeStyle="#fff";c.lineWidth=6;c.stroke()
    c.strokeStyle="#992654";c.lineWidth=3;c.stroke();c.beginPath();c.moveTo(len+5,0);c.lineTo(len-6,-5);c.lineTo(len-6,5);c.fillStyle="#992654";c.fill();c.restore()
   }
  }
  pts.forEach((p,i)=>{
   const [x,y]=point(p),on=trial.active[index]&(1<<i),altered=loc>=0&&i===S.index
   if(altered){ring(x,y,11,null,"#fff",4);ring(x,y,11,null,"#ad4e00",2.5)}
   ring(x,y,5,on?"#1761bf":"#fff",on?"#fff":"#1761bf",1.7)
  })
  c.fillStyle="#39546e";c.font="12px system-ui";c.fillText("50 mm",14,h-23);c.fillRect(14,h-16,.05*h/span,2)
  frozen.hidden=!stop
  frozen.textContent="화면 정지 · "+n(a[0],2)+" s"
  now.textContent=n(a[1],2)+" mm   ·   "+n(a[2])+"°   ·   접촉 "+trial.contacts[index]+" / 4"
 }
 return {choose,render}
}
function matrix(){
 const grid=$("matrix");grid.replaceChildren()
 element("div",grid,"cname","위치 / N")
 for(let j=0;j<21;j++)element("div",grid,"axis",j%4===0?String(j/2):"")
 let desc=[]
 for(let i=-1;i<=10;i++){
  const name=position(i)
  element("div",grid,"cname"+(i===selected?" selected":""),name)
  const forces=[]
  for(let j=0;j<=20;j++){
   const win=S.trials[i+1][j].passed
   if(win)forces.push(j/2)
   const el=element("div",grid,"cell"+(win?" kept":"")+(i===selected&&j===level?" sel":""))
   el.setAttribute("aria-hidden","true")
  }
  desc.push(name+" 통과한 힘 "+(forces.length?forces.join(", ")+" N":"없음"))
 }
 grid.setAttribute("aria-label",desc.join(". "))
}
function choose(){
 S=D.scenes[sceneKey];selected=+$("pos").value;level=+$("amp").value
 $("a").setAttribute("aria-pressed",String(sceneKey===6));$("b").setAttribute("aria-pressed",String(sceneKey===31))
 $("posLabel").textContent="비교할 P"+(S.index+1)+" 위치"
 $("posInfo").textContent=position(selected)+(selected===10||selected===0?" · "+n(S.delta*selected/10)+" mm":"")
 $("ampInfo").textContent=n(level/2)+" N"
 $("pos").setAttribute("aria-valuetext",n(S.delta*selected/10)+" mm")
 $("amp").setAttribute("aria-valuetext",n(level/2)+" N")
 $("story").textContent="기존·개선 파이프라인은 세 점을 똑같이 골랐습니다. P"+(S.index+1)+"만 같은 면에서 "+n(S.delta)+" mm 떨어져 있습니다. 원본은 네 점을 독립적으로 선택했습니다."
 ;[-1,0,selected].forEach((i,j)=>panels[j].choose(i))
 const trial=get(selected)
 const hint=trial.passed?"통과했습니다.":"실패했습니다. 원인은 "+trial.why.join(" 및 ")+"입니다."
 const wins=S.trials[selected+1].filter(z=>z.passed).length
 $("result").textContent=position(selected)+" 위치는 "+n(level/2)+" N에서 "+hint+"  21개 외력 중 "+wins+"개를 통과했습니다."
 matrix();request()
}
function paint(){
 if(!panels)return
 panels.forEach(p=>p.render())
 $("time").value=at
 const ref=[-1,0,selected].map(i=>get(i)).sort((a,b)=>b.frames.length-a.frames.length)[0]
 const ongoing=at<ref.frames.length
 const force=ongoing?ref.frames[at][3]/D.scales[3]:0
 $("clock").textContent=n(at/100,2)+" s   ·   "+(ongoing?"외력 "+n(force)+" N":"기록 종료")
 $("time").setAttribute("aria-valuetext",n(at/100,2)+" 초")
}
function stop(){playing=false;$("play").textContent=at===200?"다시 재생":"재생 0.25×"}
function tick(now){
 if(!playing)return
 at=Math.min(200,originAt+Math.floor((now-stamp)/40))
 paint()
 if(at>=200)stop();else requestAnimationFrame(tick)
}
async function start(){
 const bytes=Uint8Array.from(atob($("data").textContent),x=>x.charCodeAt(0))
 D=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).json()
 $("data").remove()
 const geo=new T.BufferGeometry()
 geo.setAttribute("position",new T.Float32BufferAttribute(D.mesh.v.map(v=>v/1e6),3));geo.setIndex(D.mesh.f);geo.computeVertexNormals()
 const stats=D.audit.trials.slice(0,3)
 $("comparison").textContent="전체 108조건에서 첫 예측으로 5 N을 버틴 횟수는 원본·초기·현재 순으로 "+stats.map(x=>x.strict).join(" / ")+"건입니다. 그중 모든 점이 맡은 손 부위의 관측 접촉 10 mm 이내인 경우는 "+stats.map(x=>x.near_strict).join(" / ")+"건입니다."
 $("app").hidden=false
 panels=[0,1,2].map(i=>panel(i,geo))
 $("wait").hidden=true;choose()
 for(const [id,k] of [["a",6],["b",31]])$(id).onclick=()=>{sceneKey=k;choose()}
 for(const id of ["amp","pos"])$(id).oninput=choose
 $("returnView").onclick=reset
 $("time").oninput=()=>{at=+$("time").value;stop();request()}
 $("play").onclick=()=>{
  if(playing){stop();return}
  if(at>=200||$("play").dataset.first!=="yes"){at=0;$("play").dataset.first="yes"}
  originAt=at;stamp=performance.now();playing=true;$("play").textContent="일시 정지";requestAnimationFrame(tick)
 }
 $("time").addEventListener("input",()=>{$("play").dataset.first="yes"})
 window.addEventListener("resize",request)
 document.body.dataset.ready=D.audit.n
}
start().catch(err=>{$("wait").hidden=false;$("wait").textContent="파일을 열 수 없습니다. WebGL 2를 켠 최신 브라우저에서 열어 주세요. "+err.message;console.error(err)})
