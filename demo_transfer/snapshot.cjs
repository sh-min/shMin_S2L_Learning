const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
const {chromium}=require('playwright')
const compare=process.argv.includes('compare')
const dest=path.resolve(__dirname,'../runs/demo_middle',compare?'condex':'figures')
const cases=compare?[
 ['leg','261209_S1A2_K06_leg4','raw3'],
 ['leg4','261209_S1A2_K06_leg4','raw4'],
 ['counterexample','261209_S1A2_K27_leg2','raw3'],
 ['clear-k31','261209_S1A2_K31_leg2','raw4','clear'],
 ['clear-k06','261209_S1A2_K06_leg4','raw4','clear'],
 ['top','261209_S1A2_K06_top','raw4'],
 ['top-adaptive','261209_S1A2_K06_top','raw4','adaptive'],
 ['shared','261209_S1A2_K06_leg4','shared3'],
 ['gripper','261209_S1A2_K06_leg4','adapter4'],
 ['beam-lp','261209_S1A2_K06_leg4','best3']
]:[
 ['leg','261209_S1A2_K06_leg4','grip'],
 ['top','261209_S1A2_K06_top','grip'],
 ['box','261127_S2_K05_box','grip'],
 ['round','261209_S1A2_K06_leg4','point'],
 ['tools','261209_S1A2_K06_leg4','tools4'],
]
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-dev-shm-usage']})
 try{
 const screen=await browser.newPage({viewport:{width:1420,height:990},deviceScaleFactor:process.argv.includes('check')?1:1.5})
 let errors=[]
 screen.on('pageerror',e=>{errors.push(e.message);console.log('error',e.message)})
 screen.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text());if(msg.type()!=='warning')console.log(msg.text().slice(0,150))})
 screen.on('request',req=>{if(!req.url().startsWith('file:'))errors.push(req.url().slice(0,120))})
 await screen.goto(pathToFileURL(path.join(dest,'contact-viewer.html')).href)
 await screen.waitForFunction(()=>window.contactView,{},{timeout:16000})
 const modes=await screen.evaluate(()=>contactView.modes)
 if(modes.includes('runtime4'))cases.push(['runtime-k06','261209_S1A2_K06_leg4','runtime4','fixed'])
 if(modes.includes('matched3'))cases.push(['matched-k06','261209_S1A2_K06_leg4','matched3','fixed'])
 if(modes.includes('local_enriched4'))cases.push(['top-local','261209_S1A2_K06_top','local_enriched4'])
 if(modes.includes('local_round_near4'))cases.push(['top-round','261209_S1A2_K06_top','local_round_near4'])
 if(modes.includes('axis84'))cases.push(['leg-axis','261209_S1A2_K06_leg4','axis84'])
 if(modes.includes('axiscontrol4')){
  cases.push(['leg-raw','261127_S1B2_K32_leg2','axiscontrol4','raw'])
  cases.push(['leg-counterexample','261209_S1A2_K04_leg4','axiscontrol4','raw'])
 }
 const settle=()=>screen.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))))
 async function check(name,preview=false){
  await settle()
  const result=await screen.evaluate(()=>({id:contactView.current,overflow:Math.max(document.body.scrollWidth-innerWidth,0),size:document.body.scrollHeight,title:document.getElementById('title').textContent,issue:document.getElementById('issue').textContent,heads:[...document.querySelectorAll('.head')].map(x=>x.textContent)}))
  console.log(name,JSON.stringify(result))
  if(result.issue||result.overflow>1)errors.push(name)
  if(name){
   const file=preview?'/tmp/tro-'+name+'.png':path.join(dest,name+'.png')
   await screen.screenshot({path:file,fullPage:true})
  }
 }
 const preview=process.argv.includes('check')
 for(const [name,id,mode,stage] of cases){
  await screen.evaluate(([i,m,s])=>contactView.navigate(i,m,s),[id,mode,stage])
  await check(name,preview)
  if(compare&&!preview&&['leg','counterexample'].includes(name)){
    for(const pane of ['a','b']){
      const panel=screen.locator('#'+pane+' .scene')
      await panel.screenshot({path:path.join(dest,'panel-'+name+'-'+pane+'.png')})
    }
  }
 }
 await screen.evaluate(compare=>{
  if(contactView.frames.length!==(compare?213:286))throw Error('Missing frames')
  let options=Array.from(document.getElementById('mode').options).map(x=>x.value)
  if(options.length!==contactView.modes.length||new Set(options).size!==options.length)throw Error('Missing comparison mode')
  for(const m of contactView.modes)contactView.navigate('261209_S1A2_K06_top',m)
  contactView.navigate('261209_S1A2_K06_leg4')
  if(compare){
   const expected=10+(options.includes('runtime3')?2:0)+(options.includes('matched3')?4:0)+(options.includes('reserve3')?4:0)
   if(options.length!==expected)throw Error('Comparison option count')
   const status=[...document.querySelectorAll('.overlay')].map(x=>x.textContent)
   if(!status[0].includes('자세 이탈')||!status[1].includes('통과'))throw Error('Unexpected MuJoCo result '+status)
   if(document.querySelectorAll('.info tr[data-i]').length!==6)throw Error('Missing contact data')
  }
 },compare)
 await screen.locator('#a tr[data-i="1"]').click()
 if(await screen.locator('#a tr.focus').count()!==1)throw Error('Row highlight failed')
 await screen.locator('#stage').selectOption(compare?'adaptive':'raw')
 await screen.locator('#focus').click()
 await screen.locator('#next').click()
 await screen.locator('#nearby').check()
 await screen.locator('#robot').uncheck({timeout:2000}).catch(()=>{})
 await screen.locator('#human').uncheck()
 await screen.locator('#reset').click()
 await check(null)
 await screen.locator('#seq').selectOption(compare?'261127_S1B2':'261127_S2')
 await screen.locator('#mode').selectOption(compare?'adapter3':'grip')
 await screen.locator('#stage').selectOption(compare?'fixed':'sel')
 await screen.locator('#human').check()
 await check(null)
 await screen.evaluate(compare=>contactView.navigate('261209_S1A2_K06_leg4',compare?'adapter4':'grip'),compare)
 await screen.locator('#robot').check()
 await screen.locator('#nearby').uncheck()
 if(compare){
  await screen.locator('#stage').selectOption('clear')
  if(await screen.locator('#mode').inputValue()!=='raw4')throw Error("Invalid 2F-85 filter")
  if(modes.includes('runtime4')){
   await screen.evaluate(()=>contactView.navigate('261209_S1A2_K06_leg4','runtime4','fixed'))
   await screen.locator('#stage').selectOption('adaptive')
   if(await screen.locator('#mode').inputValue()!=='raw4')throw Error("Runtime stage mismatch")
  }
  if(modes.includes('matched3')){
   await screen.evaluate(()=>contactView.navigate('261209_S1A2_K06_leg4','matched3','fixed'))
   if(await screen.locator('.overlay').evaluateAll(es=>es.some(e=>!e.textContent.includes('MuJoCo'))))throw Error('Missing matched status')
  }
  if(modes.includes('reserve3')){
   for(const what of ['close3','reserve4','matched4'])for(const surface of ['fixed','clear']){
    await screen.evaluate(([w,s])=>contactView.navigate('261209_S1A2_K06_leg4',w,s),[what,surface])
    if(await screen.locator('#mode').inputValue()!==what||await screen.locator('#stage').inputValue()!==surface)throw Error('Near mode mismatch')
    if(await screen.locator('.overlay').evaluateAll(es=>es.some(e=>!e.textContent.includes('MuJoCo'))))throw Error('Missing simulation record '+what+' '+surface)
   }
  }
  await screen.locator('#stage').selectOption('fixed')
  await screen.locator('#mode').selectOption('adapter4')
 }
 for(const width of [820,390,320]){
  await screen.setViewportSize({width,height:850})
  await screen.waitForTimeout(160)
  await check(preview?'view'+width:null,true)
 }
 if(errors.length)throw Error(JSON.stringify(errors))
 console.log('PASS')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
