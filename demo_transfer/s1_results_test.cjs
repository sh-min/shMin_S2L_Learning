const path=require('path')
const {pathToFileURL}=require('url')
const {chromium}=require('playwright')
const fs=require('fs')
const assert=require('node:assert/strict')
const folder=process.env.S1_DIR||path.join(__dirname,'../runs/demo_middle/s1_finetune')
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--disable-dev-shm-usage','--disable-background-networking']})
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1440,height:1060}})
  const errors=[]
  page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
  page.on('pageerror',e=>errors.push(e.message))
  await page.goto(pathToFileURL(path.join(folder,'s1-results.html')).href)
  const check=async()=>{
   const a=await page.evaluate(()=>{
    const val=id=>document.getElementById(id).value
    const rows=id=>Array.from(document.querySelectorAll('#'+id+' tbody tr'),r=>Array.from(r.cells,c=>c.textContent))
    return {static:rows('static'),force:rows('dynamic'),count:document.querySelector('#description').textContent,foot:document.querySelector('#gravity').textContent,
    extra:!document.querySelector('#revision').hidden,links:Array.from(document.querySelectorAll('nav a'),a=>a.getAttribute('href')),
    seed:val('seed'),width:document.documentElement.scrollWidth-innerWidth}
   })
   assert.deepEqual(errors,[])
   assert.equal(a.static.length,a.extra?7:3)
   assert(a.width<=1,JSON.stringify([a.width,a.seed]))
   assert(a.links.every(f=>fs.existsSync(path.join(folder,f))),JSON.stringify(a.links))
   assert(!JSON.stringify(a).includes('undefined')&&!JSON.stringify(a).includes('NaN'))
   return a
  }
  const a=await check()
  assert(a.count.startsWith('106조건'))
  assert.equal(a.static[1][1],'2.396→1.786')
  assert.equal(a.static[1][4],'23 / 66 / 17')
  if(a.extra){
   assert.equal(a.static[5][1],'2.164→3.609')
   assert.equal(a.static[6][1],'2.396→3.701')
   assert.equal(a.static[6][4],'95 / 10 / 1')
   assert.equal(a.static[6][6],'25.2%→0.6%')
   for(const f of ['s1-revised.pdf','s1-revised-mujoco.mp4'])
    assert.equal(a.links.includes(f),fs.existsSync(path.join(folder,f)))
  }
  assert.equal(a.force[1][2],'53.6%→50.5%')
  assert.deepEqual(a.force[1].slice(4,6),['26회','3회'])
  assert(a.foot.includes('1152회 모두 실패'))
  if(!process.env.S1_DIR)await page.screenshot({path:path.join(folder,'s1-results.png'),fullPage:true})
  await page.selectOption('#axisGroup','horizontal')
  const horizontal=await check()
  assert(horizontal.foot.includes('504회'))
  assert.equal(horizontal.force[1][2],'30.4%→25.8%')
  if(a.extra){
   assert.equal(horizontal.force[4][2],'30.4%→63.3%')
   assert.equal(horizontal.force[6][2],'30.4%→62.7%')
   if(!process.env.S1_DIR)await page.locator('#dynamic').screenshot({path:path.join(folder,'s1-horizontal.png')})
  }
  for(const group of ['vertical','px','nx','py','ny','pz','nz']){
   await page.selectOption('#axisGroup',group)
   const single=await check()
   assert(single.foot.includes(group==='vertical'?'252회':'126회'))
   if(a.extra && group==='nx')assert.equal(single.force[6][6],'8회→63회')
   if(a.extra && group==='py')assert.equal(single.force[6][6],'13회→71회')
  }
  await page.selectOption('#axisGroup','six')
  assert.deepEqual((await check()).force,a.force)
  for(const width of [1240,1080,1061,1040,920,881,880,730,420,391,390,320]){
   await page.setViewportSize({width,height:900})
   await check()
  }
  await page.selectOption('#points','4점')
  const b=await check()
  assert(b.count.startsWith('52조건')&&b.static[1][3].includes('32.5'))
  await page.selectOption('#part','다리')
  await page.selectOption('#policy','중력 배분')
  await page.selectOption('#surface','팁 접근 가능')
  await page.selectOption('#seed','3')
  await page.locator('#details summary').click()
  await page.waitForFunction(()=>document.querySelectorAll('#examples tbody tr').length===21)
  await page.selectOption('#order','lose')
  await check()
  await page.selectOption('#part','상판')
  const c=await check()
  assert(c.count.startsWith('31조건')&&c.foot.includes('186회 모두 실패')&&c.force.every(r=>r[1]==='상판'))
  await page.selectOption('#points','3점')
  await page.selectOption('#seed','37')
  const t=await check()
  assert(t.count.startsWith('33조건'))
  console.log('Numbers, fractions, filters, links and viewport checks passed',a.static.length)
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
