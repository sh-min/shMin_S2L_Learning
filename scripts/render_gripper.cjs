/* S1A2 K03: reconstruct both mixed-tool predictions and their shared pad pair.
   Run after demo_transfer.webdata, demo_transfer.verify and demo_transfer.gravity. */
const { chromium } = require("playwright")
const { buildSync } = require("esbuild")
const fs = require("node:fs")
const path = require("node:path")
const { gunzipSync } = require("node:zlib")
const { createHash } = require("node:crypto")
const assert = require("node:assert/strict")

const source = path.resolve(process.argv[2] || "runs/demo_middle")
const dest = path.resolve(process.argv[3] || path.join(source, "s1_finetune/top_contacts"))
const id = "261209_S1A2_K03_top"
const file = rel => path.join(source, rel)
const text = rel => fs.readFileSync(file(rel), "utf8")
const archive = text("enriched/predictions.jsonl")
const hash = createHash('sha256').update(archive).digest('hex')
assert.equal(hash, JSON.parse(text("enriched/verified.json")).prediction_sha256)
const rows = archive.trim().split("\n").map(x=>JSON.parse(x)).filter(x=>x.id===id).sort((a,b)=>a.profile.length-b.profile.length)
assert.deepEqual(rows.map(q=>q.profile),["GPP","GPPP"])
const gravity=JSON.parse(text("mujoco/loads/enriched/261209_S1A2/margin.json"))
assert.equal(gravity.source,hash)
const loads=rows.map(q=>{
 const trial=gravity.rows.find(t=>t.id===q.id && t.profile===q.profile)
 assert.equal(trial.source,q.winner)
 return {weight:Math.hypot(...trial.task.w_ext.slice(3)),supported:trial.scores[trial.source]!==null}
})
assert(Math.abs(loads[0].weight-loads[1].weight)<1e-6)
assert.equal(JSON.parse(text("enriched/config.json")).task,"pilot_object_fixed_1N")
const payload = text("figures/contact-viewer.html").split('id="payload">')[1].split('<')[0]
const data = JSON.parse(gunzipSync(Buffer.from(payload,'base64')))
const frame = data.frames.find(q=>q.id===id)
const pair = rows.map(q=>q.selected.gripper.mesh_pair_m)
const dist = (a,b)=>1000*Math.hypot(...a.map((x,j)=>x-b[j]))
assert.deepEqual(pair[0],pair[1])
assert.deepEqual(rows[0].selected.gripper.T_world_from_native,rows[1].selected.gripper.T_world_from_native)
const gap=dist(...pair[0])
assert(Math.abs(gap-24.3)<0.001)
for(const [i,row] of rows.entries()){
 const visual=frame.preds.enriched[3+i]
 assert(Math.abs(visual.rho-row.rho)<1e-6)
 assert.equal(visual.sel.groups.length,i+3)
 assert(dist(visual.sel.pair.x,pair[i][1])<.001)
 for(const [j,q] of row.selected.groups.entries()){
  assert(dist(visual.sel.groups[j].x,q.mesh_xyz_m)<.001)
  assert.deepEqual(visual.sel.groups[j].regions,q.regions)
 }
}
const p=frame.preds.enriched[3].sel.pair
const parts=data.parts
const scene={parts,pose:data.poses[p.index],base:p.M,frame,gap,rows,loads,
 geo:Object.fromEntries([...new Set(['top',...parts])].map(k=>[k,data.geo[k]]))}
const bundle=buildSync({stdin:{contents:'import * as T from "three"; window.THREE=T;',resolveDir:process.cwd()},nodePaths:(process.env.NODE_PATH||"").split(path.delimiter).filter(Boolean),bundle:true,format:'iife',write:false,minify:true}).outputFiles[0].text

async function main(){
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'/usr/bin/google-chrome',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-dev-shm-usage','--disable-background-networking']})
 try{
  const page=await browser.newPage({viewport:{width:1260,height:1430},deviceScaleFactor:2,offline:true,locale:'ko-KR'})
  const errors=[]
  page.on('pageerror',e=>errors.push(String(e)))
  await page.setContent('<!doctype html><html lang="ko"><meta charset="utf-8"><title>S1 상판의 그리퍼 접점</title><body><main></main></body></html>')
  await page.addScriptTag({content:bundle})
  await page.addStyleTag({path:path.join(__dirname,'gripper.css')})
  const outcome=await page.evaluate(async s=>{
   const T=window.THREE
   const root=document.querySelector('main')
   const create=(tag,parent,cls,html='')=>{
    const e=document.createElement(tag);e.className=cls;e.innerHTML=html;parent.appendChild(e);return e
   }
   create('header',root,'','<div><div class="kicker">261209 S1A2　 /　 K03　 /　 상판</div><h1>그리퍼로 잡는 위치와 라운드팁 접점</h1></div><div class="aside">Robotiq 2F-85<br>자체 시연 파인튜닝 전</div>')
   create('section',root,'legend','<span class="hand">○　사람의 왼손 접점</span><span class="grip">◆　그리퍼의 두 패드</span><span class="tip">●　라운드팁</span><span class="muted">상판을 위에서 본 모습</span>')
   const panels=create('div',root,'panels')
   const V=(...q)=>new T.Vector3(...q)
   const matrix=a=>new T.Matrix4().set(...a,0,0,0,1)
   const scene=new T.Scene()
   const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true})
   renderer.setPixelRatio(2)
   renderer.setClearColor(0xf2f6f8,1)
   const geometries={}
   for(const [key,v] of Object.entries(s.geo)){
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.Float32BufferAttribute(v.v.map(x=>x/1e6),3))
    g.setIndex(v.f);g.computeVertexNormals()
    geometries[key]=g
   }
   function mesh(name,transform){
    const board=name==='top'
    const color=board?0xb3cad6:name.includes('silicone')?0x282f36:name.includes('coupler')?0x889ba3:name.includes('spring')?0x617580:0x304553
    const m=new T.Mesh(geometries[name],new T.MeshStandardMaterial({color,metalness:board?0:.19,roughness:.7,side:T.DoubleSide,flatShading:board}))
    m.applyMatrix4(transform);scene.add(m)
   }
   mesh('top',new T.Matrix4())
   s.parts.forEach((key,i)=>mesh(key,matrix(s.base).multiply(matrix(s.pose[i]))))
   scene.add(new T.HemisphereLight(0xf6fbff,0xa1aeba,1.9))
   const cam=new T.OrthographicCamera(-1,1,1,-1,.001,12)
   scene.add(cam)
   for(const [x,y,z,i] of [[-3,4,4,2.25],[3,1,-2,1.25],[1,-3,1,.6]]){
    const light=new T.DirectionalLight(0xfafdff,i)
    light.position.set(x,y,z)
    cam.add(light);cam.add(light.target)
   }
   const names={palm:'손바닥',index:'검지',middle:'중지',thumb:'엄지',ring:'약지',little:'새끼손가락'}
   const vector=r=>V(...r)
   await document.fonts.ready
   const first=s.rows[0].selected.gripper.mesh_pair_m
   function render(div,width,height,center,view,up,visibleWidth){
    const half=visibleWidth*.5
    Object.assign(cam,{left:-half,right:half,top:half*height/width,bottom:-half*height/width})
    cam.position.copy(center).addScaledVector(view.clone().normalize(),3)
    cam.up.copy(up);cam.lookAt(center);cam.updateProjectionMatrix()
    renderer.setSize(width,height,false);renderer.render(scene,cam)
    const c=create('canvas',div,'map')
    c.width=width*2;c.height=height*2
    const ctx=c.getContext('2d');ctx.drawImage(renderer.domElement,0,0);ctx.scale(2,2)
    const at=x=>{const p=vector(x).project(cam);return [(1+p.x)*width/2,(1-p.y)*height/2]}
    const mark=(a,label,color,offset=[0,0],square=false)=>{
     const [x,y]=at(a), [dx,dy]=offset
     if(x<1||y<1||x>width-1||y>height-1)throw Error('projected point outside image')
     if(label){
      const w=label.length>4?78:37
      const u=x+dx,v=y+dy
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.lineWidth=1.75;ctx.strokeStyle=color;ctx.stroke()
      ctx.beginPath();ctx.roundRect(u-w/2,v-13,w,26,6)
      ctx.fillStyle=color;ctx.fill()
      ctx.fillStyle='white';ctx.font='600 14px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(label,u,v)
     }
     ctx.beginPath()
     if(square){ctx.moveTo(x,y-8);ctx.lineTo(x+8,y);ctx.lineTo(x,y+8);ctx.lineTo(x-8,y);ctx.closePath()}
     else ctx.arc(x,y,label?6:5,0,Math.PI*2)
     ctx.fillStyle=label?color:'white';ctx.fill()
     ctx.strokeStyle=label?'white':color;ctx.lineWidth=2.2;ctx.stroke()
    }
    return {mark,at}
   }
   for(const [i,q] of s.rows.entries()){
    const card=create('div',panels,'view')
    create('div',card,'label','<strong>그리퍼 1대와 팁 '+(2+i)+'개</strong><span>'+q.profile+'　/　접점 '+(4+i)+'개</span>')
    const {mark}=render(card,573,492,V(0,.078,.01),V(0,0,1),V(0,1,0),.96)
    for(const [,a] of s.frame.pts)mark(a,'','#aa3971')
    q.selected.groups.forEach((g,j)=>mark(g.mesh_xyz_m,j===0?'G1, G2':'P'+j,j===0?'#bd4904':'#125cbb',[[58,30],[54,-20],[33,43],[-48,26]][j],j===0))
    const body=create('div',card,'list')
    q.selected.groups.forEach((g,j)=>{
     const regions=g.regions.map(x=>names[x.split(':').pop()]).join(', ')
     create('div',body,'line','<b class="'+(j===0?'grip':'tip')+'">'+(j===0?'G':'P'+j)+'</b><span>'+regions+'</span><span>'+g.distance_mm.toFixed(1)+' mm</span>')
    })
    create('div',card,'score','<span>기준 하중 1 N에서 정적 외력 여유</span><b>ρ '+q.rho.toFixed(3)+' N</b>')
   }
   const close=create('div',root,'close')
   const detail=create('div',close,'detail')
   const c=vector(first[0]).lerp(vector(first[1]),.5)
   const dir=V(...[s.base[1],s.base[5],s.base[9]])
   const upper=V(0,0,1)
   const look=dir.clone().addScaledVector(upper,.054)
   const {mark}=render(detail,634,318,c.clone().addScaledVector(V(s.base[2],s.base[6],s.base[10]),-.035),look,upper,.24)
   mark(first[0],'G1','#bd4904',[54,-52],true)
   mark(first[1],'G2','#bd4904',[54,52],true)
   const note=create('div',close,'note')
   create('div',note,'kicker','두 구성의 공통 접점　 /　 옆에서 본 모습')
   create('h2',note,'','패드가 물고 있는 상판 두께는 '+s.gap.toFixed(1)+' mm')
   for(const [j,x] of first.entries()){
    create('div',note,'coord','<b>G'+(j+1)+'</b><span>'+(j===0?'윗면':'아랫면')+'</span><span>('+x.map(n=>(1000*n).toFixed(1)).join(', ')+') mm</span>')
   }
   create('p',note,'','상판 좌표계에서 두 점의 X와 Y가 같아 위에서 보면 겹칩니다. 힘 계산에는 두 패드의 접점을 각각 사용합니다.')
   const verdict=s.loads.map((v,i)=>s.rows[i].profile+' '+(v.supported?'지지 가능':'지지 불가')).join(', ')
   create('footer',root,'','<strong>거리 기준</strong>　담당 손 부위에서 가장 가까운 시연 접점까지의 3차원 거리입니다. 그리퍼의 거리는 첫 패드 G1을 기준으로 합니다.<br><strong>실제 무게</strong>　위 접점을 그대로 두고 상판 자중 '+s.loads[0].weight.toFixed(2)+' N을 적용한 정적 평형 판정은 '+verdict+'입니다.')
   renderer.dispose()
   return {canvas:root.querySelectorAll('canvas').length,h:root.scrollHeight,w:root.scrollWidth}
  },scene)
  assert.equal(outcome.canvas,3)
  assert.deepEqual(errors,[])
  fs.mkdirSync(dest,{recursive:true})
  await page.locator('main').screenshot({path:path.join(dest,'K03-gripper.png'),scale:'device'})
  if(process.env.S2L_PANEL_DIR){
   fs.mkdirSync(process.env.S2L_PANEL_DIR,{recursive:true})
   const maps=await page.locator('canvas.map').all()
   for(const [i,map] of maps.entries()){
    await map.screenshot({path:path.join(process.env.S2L_PANEL_DIR,['gpp.jpg','gppp.jpg','side.jpg'][i]),type:'jpeg',quality:86,scale:'css'})
   }
  }
  console.log(id,outcome,'pad distance (mm)',gap)
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
