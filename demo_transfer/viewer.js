import {selectMode,showPairs} from './region_controls.js'
import * as THREE from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
const $=id=>document.getElementById(id), V=(...args)=>new THREE.Vector3(...args)
const mat=a=>new THREE.Matrix4().set(...a,0,0,0,1)
const fmt=(x,n=2)=>x==null?'—':x.toFixed(n)
const C={h:'#a21a72',G:'#d35208',P:'#145ccc',ink:'#233e54'}
const caption={thumb:'엄지',index:'검지',middle:'중지',ring:'약지',little:'소지',palm:'손바닥',lid:'뚜껑',base:'몸통',top:'상판',box:'경첩 상자'}
const kname=k=>'K'+String(k).padStart(2,'0')
const target=x=>caption[x]||x.replace('leg','다리 ')
const phases={grasp_leg:'다리 잡기',open_leg_gripper:'그리퍼 열기',lift_leg:'다리 들기',approach_socket:'소켓 접근',align_leg:'다리 정렬',insert_leg_s1:'다리 삽입 1단계',insert_leg_s2:'다리 삽입 2단계',unload_leg:'다리 놓기',reorient_tabletop:'상판 회전',assembled_and_released:'조립 후 놓기',lift_tabletop:'상판 들기',grip_support:'보조 지지',lift:'들기',reorient:'방향 변경',regrasp_tabletop:'상판 다시 잡기',initial:'초기 자세',release_side:'측면 놓기',grasp_lid:'뚜껑 잡기',open_start:'열기 시작',opening:'뚜껑 열기',opening_late:'열기 후반',open_done:'열기 완료',hold_final:'열린 상태 유지'}
const modes={grip:['Robotiq 3 · 4그룹','enriched',3,'enriched',4],point:['라운드팁 3 · 4그룹','round',3,'round',4]}
for(const n of [3,4]){
 modes['tools'+n]=['도구 비교 · '+n+'그룹','round',n,'enriched',n]
 modes['gn'+n]=['Robotiq 이전 · 현재 '+n,'mixed',n,'enriched',n]
 modes['pn'+n]=['라운드팁 이전 · 현재 '+n,'round_base',n,'round',n]
}
const aliases={enriched:'Robotiq',mixed:'이전 Robotiq',round:'라운드팁',round_base:'이전 라운드팁',axis8:'회전축 반영',local_enriched:'국소 표본',local_round:'국소 표본',local_axis8:'국소 표본 · 회전축',round_near:'거리 우선',local_round_near:'국소 · 거리 우선'}
let D,f,panels,geom={},materials={},dirty=false,sync=false
const opt=(id,items,val)=>{
 const el=$(id);el.replaceChildren(...items.map(x=>new Option(x[1],x[0])));el.value=String(val)
 if(el.selectedIndex<0)el.selectedIndex=0
}
function regionList(rs){
 const groups={}
 for(const r of rs){
  let [a,b,c]=r.split(':')
  const t=([ 'base','lid'].includes(a)?caption[a]+' · ':'')+(b==='left'?'왼손':'오른손')
  ;(groups[t]??=[]).push(caption[c])
 }
 return Object.keys(groups).map(k=>'<span class="side">'+k+'</span> '+groups[k].join('·')).join(' / ')
}
function prepare(){
 for(const [name,data] of Object.entries(D.geo)){
  const g=new THREE.BufferGeometry()
  g.setAttribute('position',new THREE.Float32BufferAttribute(data.v.map(x=>x/1e6),3))
  g.setIndex(data.f);g.computeVertexNormals();g.computeBoundingBox()
  geom[name]=g
 }
 delete D.geo
}
function surface(name,context=false){
 const id=name+context
 if(materials[id])return materials[id]
 const grip=name.startsWith('grip_')
 let color=0xb7cbd6
 if(name==='lid')color=0x97b9cb
 if(grip)color=name.includes('silicone')?0x252d33:name.includes('driver')||name.includes('spring')?0x697f90:name.includes('coupler')?0xa7b9c3:0x344454
 const material=new THREE.MeshStandardMaterial({color,roughness:grip?.57:.84,metalness:grip?.24:.04,flatShading:!grip,side:THREE.DoubleSide})
 if(context){material.transparent=true;material.opacity=.17;material.depthWrite=false;material.color.setHex(0x94a9b6)}
 return materials[id]=material
}
function queue(){
 if(dirty)return;dirty=true
 requestAnimationFrame(()=>{dirty=false;for(const p of panels)p.render()})
}
class Pane {
 constructor(id){
  this.el=$(id)
  this.el.innerHTML='<div class="head"></div><div class="scene"><canvas class="gl"></canvas><canvas class="marks"></canvas><span class="overlay"></span></div><div class="info"></div>'
  const find=s=>this.el.querySelector(s)
  this.head=find('.head');this.info=find('.info');this.area=find('.scene');this.overlay=find('.overlay')
  this.canvas=find('.marks')
  this.renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,canvas:find('.gl'),preserveDrawingBuffer:true})
  this.cam=new THREE.OrthographicCamera(-1,1,1,-1,.01,24);this.cam.up.set(0,0,1);this.cam.position.set(3,2,1)
  this.controls=new OrbitControls(this.cam,find('.gl'));this.controls.minZoom=.12;this.controls.maxZoom=25
  this.controls.addEventListener('change',()=>{
   if(sync||!panels)return
   sync=true
   for(const p of panels)if(p!==this){
    p.cam.position.copy(this.cam.position);p.controls.target.copy(this.controls.target);p.cam.zoom=this.cam.zoom
    p.cam.updateProjectionMatrix();p.controls.update()
   }
   sync=false;queue()
  })
  this.scene=new THREE.Scene()
  this.scene.add(new THREE.HemisphereLight(0xf5faff,0x8592a0,1.85))
  this.scene.add(this.cam)
  for(const [x,y,z,i] of [[-3,5,4,2.2],[3,.5,-2,1.4],[1,-3,1,.55]]){
   let l=new THREE.DirectionalLight(0xfff9f3,i);l.position.set(x,y,z);this.cam.add(l);this.cam.add(l.target)
  }
  this.group=new THREE.Group();this.scene.add(this.group)
 }
 add(name,T,isContext=false){
  const m=new THREE.Mesh(geom[name],surface(name,isContext));m.applyMatrix4(T)
  this.group.add(m)
 }
 set(mode,n,duo){
  this.group.clear()
  for(const [name,T,main] of f.meshes)if(main||$('nearby').checked)this.add(name,mat(T),!main)
  const pred=f.preds[mode]?.[n],raw=$('stage').value==='raw'
  const a=pred?.[$('stage').value]
  const v=D.compare&&pred?{...pred,rho:a?.rho}:pred
  this.a=a;this.active=-1
  let title=duo?n+'그룹':aliases[mode],code=v?.profile??'—'
  const chips=code.split('').map(s=>'<b class="'+(s==='G'?'gt':'pt')+'">'+s+'</b>').join(' ')
  const desc=code.startsWith('G')?'2F-85 + 팁 '+(n-1)+'개':'라운드팁 '+n+'개'
  title+='<span class="code">'+chips+'　'+(duo?desc:n+'그룹')+'</span>'
  let msg='접촉 영역 부족',kind='neutral'
  if(!v)msg='비교 대상 외'
  else if(!a&&v.status!=='not_enough_regions')msg='그리퍼 후보 없음'
  else if(a&&raw&&!Object.hasOwn(v,'rawRho')){msg='물리 검증 전'}
  else if(a&&raw&&v.rawRho==null){msg='첫 후보 · 하중 지지 실패';kind='warn'}
  else if(a&&raw){msg='첫 후보 · '+(a.near?'10 mm 이내':'10 mm 초과');kind=a.near?'':'warn'}
  else if(a&&v.rho==null){msg='기준 하중 지지 실패';kind='warn'}
  else if(a&&!a.near){msg='최대 거리 10 mm 초과';kind='warn'}
  else if(a){msg='하중 지지 · 10 mm 이내';kind=''}
  this.head.innerHTML='<h2>'+title+'</h2><span class="pill '+kind+'">'+msg+'</span>'
  this.overlay.textContent=!a?'시연 접촉만 표시':a.pair?'패드 간격 '+fmt(a.pair.width,1)+' mm':'라운드팁 '+n+'개'
  if(a?.sim){
   this.overlay.textContent='MuJoCo  ·  '+a.sim
   this.overlay.style.color=a.sim==='통과'?'var(--teal)':'var(--ochre)'
  }else this.overlay.style.color=''
  if(!a){
   this.info.innerHTML='<div class="empty">'+(v?.status==='not_enough_regions'?'이 대상에는 '+f.active+'개 영역이 있어 '+n+'그룹을 배정할 수 없습니다.':'이 조건의 예측이 없습니다.')+'</div>';return
  }
  if(a.pair&&$('robot').checked){
   const W=mat(a.pair.M)
   D.poses[a.pair.index].forEach((x,i)=>this.add(D.parts[i],W.clone().multiply(mat(x))))
  }
  let k=0
  this.names=a.groups.map(g=>g.tool==='G'?'G':'P'+(++k))
  const stat=(l,x,u)=>'<div><span>'+l+'</span><strong>'+x+'</strong><small> '+u+'</small></div>'
  const value=raw?v.rawRho:v.rho
  let stat1=stat(D.compare?'정적 여유 ρ':raw?'첫 후보 ρ':'외력 여유 ρ',fmt(value),'')
  this.info.innerHTML='<div class="stats">'+stat1+stat('평균 거리',fmt(a.mean,1),'mm')+stat('최대 거리',fmt(a.max,1),'mm')+'</div>'+
   '<table><thead><tr><th>대표점</th><th>시연 접촉 영역</th><th>거리 (mm)</th></tr></thead><tbody>'+
   a.groups.map((g,i)=>'<tr data-i="'+i+'"><td class="'+(g.tool==='G'?'gt':'pt')+'">'+(g.tool==='G'?'◆ ':'● ')+this.names[i]+'</td><td>'+regionList(g.regions)+'</td><td class="'+(g.distance>10?'ex':'')+'">'+fmt(g.distance,2)+'</td></tr>').join('')+'</tbody></table>'
  if(D.transfer&&a.force){
   const section=document.createElement('div')
   section.className='mj-results'
   section.textContent='MuJoCo　5 N 외력　·　✓ 통과　× 실패'
   for(const [i,tests] of a.force.entries()){
    const box=document.createElement('div')
    box.className='mj-axes'
    const title=document.createElement('b')
    title.textContent=(i===0?'팁당 5 N':'중력 배분')+'　'+tests.reduce((s,t)=>s+t,0)+'/6'
    box.append(title)
    for(const [j,axis] of ['+X','−X','+Y','−Y','+Z','−Z'].entries()){
     const cell=document.createElement('span')
     cell.textContent=axis+(tests[j]?' ✓':' ×')
     cell.classList.toggle('lost',!tests[j])
     box.append(cell)
    }
    section.append(box)
   }
   this.info.querySelector('.stats').after(section)
  }
  this.info.querySelectorAll('tr[data-i]').forEach((tr,i)=>tr.onclick=()=>{
   this.active=this.active===i?-1:i;this.info.querySelectorAll('tr[data-i]').forEach((t,j)=>t.classList.toggle('focus',j===this.active)); queue()
  })
 }
 resize(){
  this.w=this.area.clientWidth;this.h=this.area.clientHeight;this.scale=Math.min(devicePixelRatio,2)
  this.renderer.setPixelRatio(this.scale);this.renderer.setSize(this.w,this.h,false)
  this.canvas.width=Math.round(this.w*this.scale);this.canvas.height=Math.round(this.h*this.scale)
 }
 project(x){const v=V(...x).project(this.cam);return [(v.x+1)*this.w/2,(1-v.y)*this.h/2]}
 render(){
  this.renderer.render(this.scene,this.cam)
  const ctx=this.canvas.getContext('2d'),unit=this.w<430?.85:1
  ctx.setTransform(this.scale,0,0,this.scale,0,0);ctx.clearRect(0,0,this.w,this.h)
  const line=(p,q,col,width=1,dash=[])=>{
   ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.lineWidth=width;ctx.strokeStyle=col;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([])
  }
  const dot=(p,col,r,hollow=false,diamond=false)=>{
   ctx.save();ctx.translate(...p);ctx.scale(unit,unit);ctx.beginPath()
   if(diamond){ctx.rotate(Math.PI/4);ctx.rect(-r*.79,-r*.79,1.58*r,1.58*r)}
   else ctx.arc(0,0,r,0,2*Math.PI)
   ctx.lineWidth=hollow?4:3;ctx.strokeStyle='white';ctx.stroke()
   if(!hollow){ctx.fillStyle=col;ctx.fill()}else{ctx.lineWidth=2;ctx.strokeStyle=col;ctx.stroke()}
   ctx.restore()
  }
  const a=this.a,focus=a?.groups[this.active]
  if($('human').checked)for(const [r,x] of f.pts){
   ctx.globalAlpha=!focus||focus.regions.includes(r)?.93:.22
   dot(this.project(x),C.h,5,true)
  }
  ctx.globalAlpha=1
  const marks=[]
  if(a){
   if(D.transfer && this===panels[1] && $('movement').checked && panels[0].a){
    const signature=g=>[...g.regions].sort().join('|')
    for(const [i,g] of a.groups.entries()){
     const orig=panels[0].a.groups.find(h=>signature(g)===signature(h))
     if(!orig || (focus&&i!==this.active))continue
     const p=this.project(orig.x),q=this.project(g.x)
     if(Math.hypot(p[0]-q[0],p[1]-q[1])<6)continue
     line(p,q,'#ffffff',3);line(p,q,'#15517f',1.8,[4,3]);dot(p,'#15517f',4,true)
    }
   }
   for(const [i,g] of a.groups.entries())marks.push([this.project(g.x),D.transfer?(this===panels[0]?'#15517f':'#007666'):C[g.tool],this.names[i],i])
   if(a.pair){
    const p=this.project(a.pair.x)
    line(marks[0][0],p,'#fff',3.5);line(marks[0][0],p,C.G,1.75,[4,3])
    marks.push([p,C.G,'G′',0])
   }
  }
  let placed=[]
  for(const [p,col,name,i] of marks){
   if(p[0]<-4||p[1]<-4||p[0]>this.w+4||p[1]>this.h+4)continue
   ctx.globalAlpha=focus&&this.active!==i?.45:1
   const w=32*unit,h=22*unit
   let best=1e9,at
   for(const r of [38,59,78,100])for(let j=0;j<12;j++){
    const th=j*2*Math.PI/12,xy=[p[0]+Math.cos(th)*r,p[1]+Math.sin(th)*r]
    let cost=r+Math.abs(Math.sin(th))*6
    if(xy[0]<w/2+3||xy[0]>this.w-w/2-3||xy[1]<h/2+3||xy[1]>this.h-h/2-3)continue
    if(xy[0]>this.w-154&&xy[1]>this.h-48)cost+=400
    for(const m of placed)if(Math.abs(m[0]-xy[0])<w+6&&Math.abs(m[1]-xy[1])<h+6)cost+=500
    for(const [q] of marks)if(Math.hypot(q[0]-xy[0],q[1]-xy[1])<29)cost+=100
    for(const [,x] of f.pts){const q=this.project(x);if(Math.hypot(q[0]-xy[0],q[1]-xy[1])<25)cost+=28}
    if(cost<best){best=cost;at=xy}
   }
   if(!at)continue
   placed.push(at);line(p,at,'#ffffff',3);line(p,at,col,1.6)
   ctx.beginPath();ctx.roundRect(at[0]-w/2,at[1]-h/2,w,h,5)
   ctx.lineWidth=1.5;ctx.strokeStyle='white';ctx.stroke();ctx.fillStyle=col===C.G?'#b34305':col;ctx.fill()
   ctx.textAlign='center';ctx.textBaseline='middle';ctx.font='bold '+(13*unit)+'px Arial';ctx.fillStyle='white';ctx.fillText(name,at[0],at[1]+.7)
  }
  for(const [p,col,name,i] of marks){
   ctx.globalAlpha=focus&&this.active!==i?.45:1;dot(p,col,6.5,false,name[0]==='G')
  }
  ctx.globalAlpha=1
  const mm=this.w*this.cam.zoom/(this.cam.right-this.cam.left)/1000
  const length=[1,2,5,10,20,50,100,200,500,1000].filter(x=>x*mm<=this.w*.18).pop()||1
  const y=this.h-17,ex=17+length*mm
  line([17,y],[ex,y],C.ink,1.6);for(const x of [17,ex])line([x,y-4],[x,y+3],C.ink,1.6)
  ctx.font='12px Arial';ctx.fillStyle=C.ink;ctx.textAlign='left';ctx.textBaseline='bottom';ctx.fillText(length+' mm',17,y-6)
 }
}
function fit(close=false){
 sync=true
 const leg=f.target.startsWith('leg')
 const dir=leg?V(1.05,.75,.5):f.target==='box'?V(-.92,1.35,.78):V(.33,1.1,1.12)
 dir.normalize()
 const right=V().crossVectors(V(0,0,1),dir).normalize(),up=V().crossVectors(dir,right)
 const box=new THREE.Box3(),v=V()
 function expand(x){box.expandByPoint(v.set(x.dot(right),x.dot(up),x.dot(dir)))}
 for(const p of panels){
  p.resize()
  if(close){
   f.pts.forEach(([,x])=>expand(V(...x)))
   p.a?.groups.forEach(g=>expand(V(...g.x)))
   if(p.a?.pair)expand(V(...p.a.pair.x))
  }
  if(!close||box.isEmpty())for(const m of p.group.children){
   const x=V(),a=m.geometry.getAttribute('position')
   for(let i=0;i<a.count;i++)expand(x.fromBufferAttribute(a,i).applyMatrix4(m.matrix))
  }
 }
 const dim=box.getSize(V()),ctr=box.getCenter(V())
 const origin=right.clone().multiplyScalar(ctr.x).addScaledVector(up,ctr.y).addScaledVector(dir,ctr.z)
 const h=Math.max(.08,dim.y,...panels.map(p=>dim.x*p.h/p.w))*(close?1.44:1.13)
 for(const p of panels){
  const cam=p.cam,hw=h*p.w/(2*p.h)
  cam.position.copy(origin).addScaledVector(dir,6);cam.lookAt(origin)
  Object.assign(cam,{left:-hw,right:hw,top:h/2,bottom:-h/2,zoom:1});cam.updateProjectionMatrix()
  p.controls.target.copy(origin);p.controls.update()
 }
 sync=false;queue()
}
function refresh(){
 f=D.frames.find(r=>r.session===$('seq').value&&r.key===$('kf').value*1&&r.target===$('part').value)
 if(D.compare){
  const stage=$('stage').value
  for(const o of $('mode').options){
   const [,a,n,b,m]=modes[o.value]
   o.disabled=!Object.hasOwn(f.preds[a]?.[n]||{},stage)||!Object.hasOwn(f.preds[b]?.[m]||{},stage)
  }
  if($('mode').selectedOptions[0].disabled){
   const cur=$('mode').value
   const alternatives=[cur.slice(0,-1)+'3','raw'+cur.slice(-1),'raw3']
   const next=alternatives.find(key=>[...$('mode').options].some(o=>o.value===key&&!o.disabled))
   if(!next)throw Error('Missing displayed condition')
   $('mode').value=next
  }
 }
 const [name,a,n,b,m]=modes[$('mode').value]
 $('title').textContent=f.session.replace('_',' · ')+'　/　'+kname(f.key)+'　'+(phases[f.phase]||f.phase)+'　·　'+target(f.target)
 $('subtitle').textContent='사람 접촉 '+f.pts.length+'점　·　활성 영역 '+f.active+'개　·　'+(D.transfer?'같은 후보 수에서 ρ 최대 선택':'시연 추가 학습 전')
 const stage=$('stage').value
 $('nearby').disabled=f.target==='box';$('robot').disabled=!f.preds[a]?.[n]?.[stage]?.pair&&!f.preds[b]?.[m]?.[stage]?.pair
 panels[0].set(a,n,a===b);panels[1].set(b,m,a===b)
 $('origin').textContent='표시 조건　'+[a+' / '+(f.preds[a]?.[n]?.net||'—'),b+' / '+(f.preds[b]?.[m]?.net||'—')].join('　|　')+'　·　'+f.id
 if(D.regional)showPairs(D,f,$('mode').value,stage,modes,navigate)
 if(D.transfer&&D.dynamic){
  $('force').hidden=false
  $('force').textContent=stage.startsWith('clear_')?'기본 표면으로':'6방향 외력 보기'
  $('force').onclick=()=>{ $('stage').value=(stage.startsWith('clear_')?'fixed_':'clear_')+$('seed').value;refresh();fit(true) }
 }
 if(D.transfer)$('origin').textContent='표시 조건　'+f.id+'　·　초기 모델 '+name+'　·　시드 '+$('seed').value+'　·　좌우 각 '+panels[0].a.count+'개 후보 검사'
 else if(D.compare)$('origin').textContent='표시 조건　'+f.id+'　·　'+a+' / '+b+'　·　'+stage
 $('prev').disabled=$('kf').selectedIndex===0;$('next').disabled=$('kf').selectedIndex===$('kf').length-1
 fit()
}
function setFrame(targetName){
 const rows=D.frames.filter(x=>x.session===$('seq').value&&x.key===Number($('kf').value))
 const preferred=rows.find(r=>r.target===targetName)||rows.find(r=>r.target.startsWith('leg')&&targetName?.startsWith('leg'))||rows.find(r=>r.active>=3)||rows[0]
 opt('part',rows.map(r=>[r.target,target(r.target)]),preferred.target);refresh()
}
function setSeq(k=1,t){
 const keys=[...new Set(D.frames.filter(r=>r.session===$('seq').value).map(r=>r.key))]
 opt('kf',keys.map(x=>[x,kname(x)]),k)
 setFrame(t)
}
function navigate(id,mode=D.compare?'raw3':'grip',stage=D.regional?$('stage').value:D.compare?'fixed':'sel'){
 const row=D.frames.find(x=>x.id===id)
 if(!row||!modes[mode])throw Error('Unknown view '+id+' / '+mode)
 $('seq').value=row.session;$('stage').value=stage;$('mode').value=mode
 setSeq(row.key,row.target)
}
async function init(){
 const blob=Uint8Array.from(atob($('payload').textContent),c=>c.charCodeAt(0))
 D=await new Response(new Blob([blob]).stream().pipeThrough(new DecompressionStream('gzip'))).json()
 $('payload').remove()
 prepare()
 panels=['a','b'].map(x=>new Pane(x))
 const sessions=[...new Set(D.frames.map(x=>x.session))]
 opt('seq',sessions.map(s=>[s,s.replace('_',' · ')]),sessions[0])
 for(const [opt,base,label] of [['local_enriched','enriched','상판 표본 G'],['local_round','round','상판 표본 P'],['axis8','enriched','회전축 G'],['local_axis8','local_enriched','국소 회전축 G'],['round_near','round','거리 우선 P'],['local_round_near','local_round','국소 거리 P']]){
  if(D.modes.includes(opt)){
   modes[opt]=[aliases[opt]+' '+(opt.includes('round')?'P':'G')+' 3 · 4그룹',opt,3,opt,4]
   for(const n of [3,4])modes[opt+n]=[label+' 비교 '+n,base,n,opt,n]
  }
 }
 Object.assign(aliases,{focus8:'회전축 제외',local_focus8:'국소 · 회전축 제외'})
 if(D.modes.includes('focus8')&&D.modes.includes('axis8')){
  for(const n of [3,4]){
   modes['axiscontrol'+n]=['회전축 대조 · '+n+'그룹','focus8',n,'axis8',n]
   if(D.modes.includes('local_focus8')&&D.modes.includes('local_axis8'))modes['loccontrol'+n]=['국소 회전축 대조 · '+n,'local_focus8',n,'local_axis8',n]
  }
 }
 if(D.regional){
  selectMode(D,modes,aliases,opt,refresh)
 }else if(D.compare){
  for(const key of Object.keys(modes))delete modes[key]
  const choices=[['raw','첫 예측','original','tro'],['shared','원본 배정 고정','original','tro_net2'],['beam','빔 탐색 첫 후보','original_beam','tro_beam'],['best','ρ 재선택','original_lp','tro_lp'],['adapter','그리퍼 변환','g_original','g_tro']]
  const example=D.frames[0].preds
  if(example.runtime_original_lp)choices.push(['runtime','각 방법의 후보 선별 후 ρ','runtime_original_lp','runtime_tro_lp'])
  if(example.matched_original_lp)choices.push(
    ['rank','공통 평가기 1위','matched_original','matched_tro'],
    ['matched','공통 평가기 상위 중 최대 ρ','matched_original_lp','matched_tro_lp'])
  if(example.near_original_lp)choices.push(
    ['close','상위 8개에서 10 mm 우선','near_original','near_tro'],
    ['reserve','2개 우선 배정 후 10 mm 우선','near_original_lp','near_tro_lp'])
  for(const [key,label,left,right] of choices){
   aliases[left]='ConDexScale 원본'
   aliases[right]=key==='shared'?'개선 파이프라인 · 원본 배정':'개선 파이프라인'
   for(const n of [3,4])modes[key+n]=[label+' · '+n+'그룹',left,n,right,n]
  }
  opt('stage',[['fixed','기본 표면'],['clear','팁 접근 검사'],['adaptive','시연 주변 확대']],'fixed')
 }
 const used=new Set()
 const collect=(label,keys)=>{
  const node=document.createElement('optgroup');node.label=label
  for(const k of keys)if(modes[k]&&!used.has(k)){node.append(new Option(modes[k][0],k));used.add(k)}
  if(node.children.length)$('mode').append(node)
 }
 const countAb=base=>[base+'3',base+'4']
 if(D.transfer){
  collect('시연 파인튜닝 전후',[...countAb('ten'),...countAb('raw'),...countAb('local')])
  if(D.revised)collect('학습용 정답을 추가한 실험',[...countAb('mined10'),...countAb('mined30'),...countAb('margin10'),...countAb('margin30')])
 }else if(D.regional){
  collect('ConDexScale과 전체 네트워크',[...countAb('raw'),...countAb('r30'),...countAb('b0')])
  collect('학습용 정답 효과',[...countAb('b10'),...countAb('b30'),...countAb('pair')])
 }else if(D.compare){
  collect('첫 예측',[...countAb('raw'),...countAb('shared')])
  collect('동일 후보 수',[...countAb('beam'),...countAb('best')])
  collect('후보 생성과 선별 포함',countAb('runtime'))
  collect('원본 배정과 공통 샘플링',[...countAb('rank'),...countAb('matched')])
  collect('공통 샘플에서 손 접촉 거리 우선',[...countAb('close'),...countAb('reserve')])
  collect('공통 후처리',countAb('adapter'))
 }
 collect('대표점 수와 도구',['grip','point','tools3','tools4'])
 collect('기존 모델과 보강 모델',[...countAb('gn'),...countAb('pn')])
 collect('회전축 특징을 넣은 모델',['axis8',...countAb('axiscontrol'),...countAb('axis8')])
 collect('상판의 시연 주변 표본 확대',['local_enriched','local_round',...countAb('local_enriched'),...countAb('local_round')])
 collect('시연 주변 표본과 회전축 특징',['local_axis8',...countAb('loccontrol'),...countAb('local_axis8')])
 collect('라운드팁의 거리 조건',['round_near','local_round_near',...countAb('round_near'),...countAb('local_round_near')])
 collect('추가 비교',Object.keys(modes))
 $('mode').value=D.compare?'raw3':'grip'
 $('seq').onchange=()=>setSeq()
 $('kf').onchange=()=>setFrame($('part').value)
 for(const id of ['part','mode','stage','robot','nearby'])$(id).onchange=()=>refresh()
 for(const [id,step] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('kf').selectedIndex+=step;setFrame($('part').value)}
 $('human').onchange=queue;$('focus').onclick=()=>fit(true);$('reset').onclick=()=>fit()
 let timer
 window.onresize=()=>{clearTimeout(timer);timer=setTimeout(()=>fit(),80)}
 if(D.transfer){
   $('movement').onchange=queue
   navigate('261209_S1A2_K06_leg4','raw4',$('stage').value)
   if(D.revised&&$('updated'))$('updated').onclick=()=>{
     $('seed').value='3'
     $('seed').onchange()
     navigate('261209_S1A2_K06_leg4','margin304','clear_3')
     fit(true)
   }
   $('gain').onclick=()=>{ $('seed').value='3'; $('seed').onchange(); navigate('261209_S1A2_K04_leg4','raw4','fixed_3'); fit(true) }
   $('loss').onclick=()=>{ $('seed').value='3'; $('seed').onchange(); navigate('261209_S1A2_K06_leg4','raw4','fixed_3'); fit(true) }
   fit(true)
 }else if(D.regional)navigate('261209_S1A2_K06_leg4','raw4',$('stage').value)
 else navigate('261209_S1A2_K06_leg4')
 window.contactView={navigate,fit,frames:D.frames.map(x=>x.id),modes:Object.keys(modes),get current(){return f.id}}
}
init().catch(e=>{$('issue').textContent='표시 오류 · '+e.message+'　최신 Chrome에서 WebGL 2 사용을 확인하세요.';console.error(e)})
