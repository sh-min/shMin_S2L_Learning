import * as THREE from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'

const $=id=>document.getElementById(id)
const V=(...v)=>new THREE.Vector3(...v)
const fixed=(a,n=2)=>Number(a).toFixed(n)
const plotColor=k=>getComputedStyle(document.documentElement).getPropertyValue('--'+k)
const setup=(canvas)=>{
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(window.devicePixelRatio||1,2)
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)
  }
  const ctx=canvas.getContext('2d')
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h)
  return [ctx,w,h]
}
const objectMats={},geo={}
let D,panels,sync=false,dirty=false,playing=false,at=0,prior=0
const state=(type,flag=false)=>'<span class="verdict'+(flag?' fail':'')+'">'+type+'</span>'
function material(name){
  if(objectMats[name])return objectMats[name]
  const grip=name.startsWith('grip_')
  let color=({top:0xc39b69,leg:0xc19964,socket:0x50606b,base:0xb99d79,lid:0xe1c597,tip:0x1657bf,rod:0x3f75bd})[name]
  if(grip)color=name.includes('silicone')?0x202630:name.includes('driver')||name.includes('spring')?0x667b8e:name.includes('coupler')?0x96adba:0x374655
  return objectMats[name]=new THREE.MeshStandardMaterial({color,side:THREE.DoubleSide,roughness:.7,metalness:grip?.18:.01,flatShading:!grip})
}
function mesh(name){
  const el=new THREE.Mesh(geo[name],material(name));el.matrixAutoUpdate=false;return el
}
function render(){
  if(dirty||!panels)return
  dirty=true
  requestAnimationFrame(()=>{dirty=false;for(const p of panels)p.paint(at)})
}
function setMat(el,a,i,scale=1e-6){
  const n=12*i
  el.matrix.set(a[n]*scale,a[n+1]*scale,a[n+2]*scale,a[n+3]*scale,
    a[n+4]*scale,a[n+5]*scale,a[n+6]*scale,a[n+7]*scale,
    a[n+8]*scale,a[n+9]*scale,a[n+10]*scale,a[n+11]*scale,0,0,0,1)
  el.matrixWorldNeedsUpdate=true
}
function findFrame(frames,t){
  if(t>=frames.at(-1)[0])return frames.at(-1)
  let i=Math.min(frames.length-1,Math.round(t/5))
  if(i&&Math.abs(frames[i-1][0]-t)<Math.abs(frames[i][0]-t))--i
  return frames[i]
}
class Pane{
 constructor(id){
  this.el=$(id)
  this.el.innerHTML='<div class="heading"></div><div class="render"><canvas class="g"></canvas><canvas class="marks"></canvas><span class="load"></span><span class="halt"></span></div><div class="read"></div><div class="forces"></div><div class="scale"></div><canvas class="chart" aria-label="시간에 따른 질량중심 이동량"></canvas><div class="foot"></div>'
  this.q=s=>this.el.querySelector('.'+s)
  const scene=this.scene=new THREE.Scene()
  this.main=new THREE.Group();scene.add(this.main)
  this.cam=new THREE.OrthographicCamera(-1,1,1,-1,.01,20)
  this.cam.up.set(0,0,1);this.cam.position.set(2,1,1);scene.add(this.cam)
  scene.add(new THREE.HemisphereLight(0xf4faff,0x959b9d,1.6))
  for(const [x,y,z,i] of [[-3,4,4,2.3],[4,-2,-1,.8],[1,3,-1,.83]]){
    const light=new THREE.DirectionalLight(0xfff9f4,i);light.position.set(x,y,z)
    this.cam.add(light);this.cam.add(light.target)
  }
  this.gl=new THREE.WebGLRenderer({canvas:this.q('g'),alpha:true,antialias:true,preserveDrawingBuffer:true})
  this.gl.setPixelRatio(Math.min(1.7,window.devicePixelRatio||1))
  this.ctrl=new OrbitControls(this.cam,this.q('g'));this.ctrl.minZoom=.16;this.ctrl.maxZoom=28
  this.ctrl.addEventListener('change',()=>{
    if(!panels||sync)return
    sync=true
    for(const pane of panels)if(pane!==this&&pane.r?.main===this.r?.main){
      pane.cam.position.copy(this.cam.position);pane.cam.zoom=this.cam.zoom
      pane.ctrl.target.copy(this.ctrl.target);pane.ctrl.update();pane.cam.updateProjectionMatrix()
    }
    sync=false;render()
  })
  const chart=this.q('chart')
  const seek=e=>{
    const rect=chart.getBoundingClientRect()
    pause();setTime((e.clientX-rect.left-42)/(rect.width-61)*2000)
  }
  chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);seek(e)}
  chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))seek(e)}
 }
 set(title,key){
  const r=this.r=D.scenes[key];this.key=key;this.main.clear()
  const badges=!r.pose?state('자세 이탈',true):!r.passed?state('접촉 기준 미달',true):!r.clear?state('유지 · 초기 겹침',true):!r.screen?state('유지 · 힘 초과',true):state('자세·접촉 유지')
  this.q('heading').innerHTML='<h2>'+title+'</h2>'+badges
  this.models=r.models.map(mesh)
  const holder=this.models[0]
  for(const m of r.sockets){
   const s=mesh('socket');setMat(s,m,0,1);holder.add(s)
  }
  for(let i=0;i<r.tipCount;i++){
    const sphere=mesh('tip'),rod=mesh('rod')
    rod.matrix.makeTranslation(0,0,-.025);sphere.add(rod);this.models.push(sphere)
  }
  for(const m of this.models)this.main.add(m)
  this.q('scale').innerHTML='<strong>이동량 (mm)</strong><span>최대 '+fixed(r.dist)+' mm　·　'+fixed(r.rot)+'°</span>'
  const goal=r.limit==null?'자세 기준 이내':fixed(r.limit,3)+'초에 자세 이탈'
  const frac=r.names.length&&r.frames.at(-1)[0]>=300?'전체 동시 접촉 '+fixed(100*r.fraction,1)+'%':'동시 접촉 판정 불가'
  this.q('foot').innerHTML='<span>'+goal+'</span><span>·　'+frac+'</span><span>·　'+(r.unexpected?'예상 밖 충돌':!r.clear?'초기 겹침':!r.screen?'접촉력 기준 초과':r.names.length?'접촉력 범위 이내':'도구 없음')+'</span>'
  this.q('read').innerHTML=['이동','회전','접촉 중'].map(s=>'<div><span>'+s+'</span><strong></strong></div>').join('')
  this.live=this.q('read').querySelectorAll('strong')
  this.q('forces').innerHTML=r.names.length?'<span>수직력 (N)</span>'+r.names.map(x=>'<b></b>').join(''):'지지 도구가 없습니다.'
  this.pads=this.q('forces').querySelectorAll('b')
  this.q('g').setAttribute('aria-label',title+' 장면')
  this.maxY=[1,2,4,6,10,15,20,25,35,50,75,100,150,200,300,400,500,600].find(v=>v>=r.dist*1.05)||Math.ceil(r.dist*1.1)
  this.dim=r.main==='leg'?.46:r.main==='top'?.83:1.02
  if(r.dist>200)this.dim+=.36
 }
 fit(){
  const isLeg=this.r.main==='leg',isBox=this.r.main==='base'
  const camera=isLeg?V(.55,1,.44):isBox?V(-.85,1.3,.78):V(.35,1,.42)
  this.ctrl.target.set(0,isLeg?.04:.025,this.wide?-.17:isBox?-.085:-.01)
  this.cam.position.copy(this.ctrl.target).add(camera.normalize().multiplyScalar(2.5))
  this.cam.zoom=1;this.ctrl.update()
  this.resize()
 }
 resize(){
  const el=this.q('render'),w=el.clientWidth,h=el.clientHeight,aspect=w/h
  this.gl.setSize(w,h,false)
  const dy=.5*this.dim*Math.max(1,1.48/aspect)
  Object.assign(this.cam,{left:-dy*aspect,right:dy*aspect,top:dy,bottom:-dy})
  this.cam.updateProjectionMatrix()
 }
 paint(t){
  const r=this.r,f=findFrame(r.frames,t)
  if(!f)return
  const [ms,mm,degree,force,pads,pose,points,com]=f
  this.models.forEach((el,i)=>setMat(el,pose,i))
  this.gl.render(this.scene,this.cam)
  const [c,w,h]=setup(this.q('marks'))
  function dot(x,y,size,color,active=true,jaw=false){
    c.save();c.translate(x,y);c.beginPath()
    if(jaw){c.rotate(Math.PI/4);c.rect(-size*.8,-size*.8,size*1.6,size*1.6)}
    else c.arc(0,0,size,0,2*Math.PI)
    c.lineWidth=1.7;c.strokeStyle=active?'white':color;c.fillStyle=active?color:'white';c.fill();c.stroke();c.restore()
  }
  const project=v=>{v.project(this.cam);return [(1+v.x)*w/2,(1-v.y)*h/2]}
  const pos=(a,i=0)=>V().fromArray(a,3*i).multiplyScalar(.000001)
  if($('human').checked){
    for(const [i,pts] of r.human)for(const vec of pts){
      const [x,y]=project(V(...vec).applyMatrix4(this.models[i].matrixWorld))
      c.beginPath();c.arc(x,y,6.6,0,Math.PI*2);c.strokeStyle='white';c.lineWidth=4;c.stroke();c.strokeStyle='#a20e6d';c.lineWidth=2;c.stroke()
    }
  }
  const [cx,cy]=project(pos(com)),[ix,iy]=project(pos(r.frames[0][7]))
  if(Math.hypot(ix-cx,iy-cy)>5){
    c.beginPath();c.setLineDash([3,2]);c.moveTo(ix,iy);c.lineTo(cx,cy);c.lineWidth=2;c.strokeStyle='#872e42';c.stroke();c.setLineDash([])
    dot(ix,iy,3,'#253e50',false)
  }
  if(force>.01){
    const [tx,ty]=project(pos(com).add(V(1,0,0)))
    c.save();c.translate(cx,cy);c.rotate(Math.atan2(ty-cy,tx-cx))
    const length=force*17
    c.beginPath();c.moveTo(0,0);c.lineTo(length,0);c.lineWidth=5;c.strokeStyle='#ab1f61';c.stroke()
    c.beginPath();c.moveTo(length+10,0);c.lineTo(length-4,-7);c.lineTo(length-4,7);c.fillStyle='#ab1f61';c.fill();c.restore()
  }
  dot(cx,cy,4.5,'#163247')
  for(let i=0;i<pads.length;i++){
    const [x,y]=project(pos(points,i)),jaw=r.names[i].startsWith('G')
    dot(x,y,jaw?6.2:5.5,jaw?'#db5a0b':'#165bd0',pads[i]>.1,jaw)
    const b=this.pads[i]
    b.className=pads[i]>(jaw?60:10)?'excess':pads[i]<=.1?'zero':jaw?'jaw':''
    b.textContent=r.names[i]+' '+fixed(pads[i],1)
  }
  const len=(r.main==='leg'?50:100),px=.001*len*h*this.cam.zoom/(this.cam.top-this.cam.bottom)
  if(px<w*.45){
    c.strokeStyle=c.fillStyle='#18364b';c.lineWidth=2
    c.beginPath();c.moveTo(17,h-20);c.lineTo(17,h-14);c.moveTo(17,h-17);c.lineTo(17+px,h-17);c.moveTo(17+px,h-20);c.lineTo(17+px,h-14);c.stroke()
    c.font='12px system-ui';c.fillText(len+' mm',16,h-26)
  }
  this.q('load').textContent=r.load==='pilot'?'기준 하중 1 N':force>.01?'횡력 '+fixed(force,1)+' N　→ +X':r.drive&&ms>=1350?'중력 · 횡력 종료':'중력만 작용'
  this.q('halt').textContent=ms===r.frames.at(-1)[0]&&r.stop!=='finished'?fixed(ms/1000,3)+' s에서 중단':''
  const read=(j,v,unit,bad)=>{this.live[j].className=bad?'over':'';this.live[j].innerHTML=v+' <small>'+unit+'</small>'}
  read(0,fixed(mm),'mm',mm>10);read(1,fixed(degree),'°',degree>10);read(2,pads.length?pads.filter(x=>x>.1).length:'—',pads.length?'/ '+pads.length:'',false)
  this.plot(f)
 }
 plot(f){
  const [c,w,h]=setup(this.q('chart')),r=this.r
  const x=t=>42+(w-61)*t/2000,y=n=>h-23-(h-37)*n/this.maxY
  c.lineWidth=1;c.font='11px system-ui';c.textAlign='right'
  const muted=plotColor('muted'),point=plotColor('teal')
  c.fillStyle=muted;c.strokeStyle=plotColor('line')
  for(const v of [0,this.maxY*.5,this.maxY]){
    c.fillText(v,35,y(v)+3);c.beginPath();c.moveTo(42,y(v));c.lineTo(w-19,y(v));c.stroke()
  }
  if(r.drive&&r.frames.at(-1)[0]>750){
    c.fillStyle=plotColor('force');c.globalAlpha=.12;c.fillRect(x(750),11,x(Math.min(1350,r.frames.at(-1)[0]))-x(750),h-34);c.globalAlpha=1
  }
  c.textAlign='center';c.fillStyle=muted
  for(let t of [0,500,1000,1500,2000])c.fillText(t===2000?'2 s':String(t/1000),x(t),h-6)
  if(this.maxY>=10){
    c.setLineDash([5,3]);c.strokeStyle=plotColor('amber');c.beginPath();c.moveTo(x(0),y(10));c.lineTo(x(2000),y(10));c.stroke();c.setLineDash([])
  }
  c.beginPath();c.lineWidth=2;c.strokeStyle=point
  for(let j=0;j<r.frames.length;j++){
    const a=r.frames[j];c[j?'lineTo':'moveTo'](x(a[0]),y(a[1]))
  }
  c.stroke();const cx=x(f[0]),cy=y(f[1])
  c.lineWidth=1;c.strokeStyle=muted;c.beginPath();c.moveTo(cx,8);c.lineTo(cx,h-21);c.stroke()
  c.beginPath();c.arc(cx,cy,4,0,2*Math.PI);c.fillStyle=point;c.fill()
 }
}
function pause(){playing=false;$('play').textContent='▶ 재생'}
function setTime(ms){
  at=Math.max(0,Math.min(2000,ms));$('timebar').value=5*Math.round(at/5)
  $('time').textContent=fixed(5*Math.round(at/5)/1000,3)+' / 2 s'
  $('timebar').setAttribute('aria-valuetext',$('time').textContent);render()
}
function advance(now){
  if(!playing)return
  setTime(at+(now-prior)*Number($('speed').value));prior=now
  if(at>=2000){pause();return}
  requestAnimationFrame(advance)
}
function toggle(){
  if(playing){pause();return}
  if(at>=2000)setTime(0)
  playing=true;$('play').textContent='Ⅱ 정지';prior=performance.now();requestAnimationFrame(advance)
}
function fit(){
  sync=true;for(const p of panels)p.fit();sync=false;render()
}
function choose(k,ms=0){
  pause();$('preset').value=String(k)
  const [label,a,b,c,d,desc]=D.pairs[k]
  $('desc').textContent=desc
  panels[0].set(a,b);panels[1].set(c,d)
  for(const p of panels)p.wide=p.r.dist>200
  if(D.compare){
    const wide=panels.some(p=>p.wide),dim=Math.max(...panels.map(p=>p.dim))
    for(const p of panels){p.dim=dim;p.wide=wide}
  }
  $('provenance').textContent=panels.map((p,i)=>(i?'오른쪽':'왼쪽')+'  '+p.r.id+'  /  '+p.r.model+'\n'+p.key+'/trace.npz\nSHA-256  '+p.r.trace).join('\n\n')
  fit();setTime(ms)
}
async function init(){
  const raw=Uint8Array.from(atob($('data').textContent),x=>x.charCodeAt(0))
  D=await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).json()
  $('data').remove()
  for(const [name,d] of Object.entries(D.geo)){
    const g=new THREE.BufferGeometry()
    g.setAttribute('position',new THREE.Float32BufferAttribute(d.v.map(x=>x/1e6),3))
    g.setIndex(d.f);g.computeVertexNormals();g.computeBoundingSphere()
    geo[name]=g
  }
  delete D.geo
  geo.tip=new THREE.SphereGeometry(.003,20,14)
  geo.rod=new THREE.CylinderGeometry(.0017,.0017,.045,16);geo.rod.rotateX(Math.PI/2)
  panels=['left','right'].map(x=>new Pane(x))
  $('preset').replaceChildren(...D.pairs.map(([name],i)=>new Option(name,i)))
  $('preset').onchange=()=>choose(Number($('preset').value))
  $('home').onclick=fit
  $('play').onclick=toggle
  $('reset').onclick=()=>{pause();setTime(0)}
  $('human').onchange=render
  $('timebar').oninput=()=>{pause();setTime(Number($('timebar').value))}
  window.addEventListener('resize',()=>{for(const p of panels)p.resize();render()})
  window.matchMedia('(prefers-color-scheme:dark)').addEventListener('change',render)
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()})
  choose(0)
  window.contactReplay={choose,seek:setTime,count:D.pairs.length,get heads(){return panels.map(p=>p.key)},get time(){return at}}
}
init().catch(e=>{$('error').textContent='장면을 열 수 없습니다. WebGL 2를 지원하는 최신 브라우저에서 다시 열어 주세요. '+e.message;console.error(e)})
