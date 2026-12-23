const path=require("path"),{pathToFileURL}=require("url")
const {chromium}=require("playwright")
const compare=process.argv.includes("compare")
const folder=path.resolve(__dirname,"../runs/demo_middle",compare?"condex":"mujoco")
const fs=require("fs")
;(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME||"/usr/bin/google-chrome",args:["--enable-unsafe-swiftshader","--use-angle=swiftshader","--disable-dev-shm-usage"]})
 const errors=[],checks=[]
 try{
 const page=await browser.newPage({viewport:{width:1440,height:980},deviceScaleFactor:1,colorScheme:"light"})
 page.on("pageerror",e=>errors.push(e.message))
 page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url().slice(0,100))})
 page.on("console",msg=>{if(msg.type()==="error")errors.push(msg.text().slice(0,260))})
 await page.goto(pathToFileURL(path.join(folder,"mujoco-viewer.html")).href)
 await page.waitForFunction(()=>window.contactReplay||document.querySelector("#error").textContent,{},{timeout:15000})
 if(await page.locator("#error").textContent())throw new Error(await page.locator("#error").textContent())
 const settle=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))))
 async function check(k,ms,shot){
  await page.evaluate(([i,t])=>contactReplay.choose(i,t),[k,ms]);await settle()
  const status=await page.evaluate(()=>{
    const a=[...document.querySelectorAll("article")]
    const gl=a.map(el=>{
     const c=el.querySelector("canvas.g"),g=c.getContext("webgl2")
     if(!g||g.isContextLost())return -1
     const out=new Uint8Array(c.width*c.height*4)
     g.readPixels(0,0,c.width,c.height,g.RGBA,g.UNSIGNED_BYTE,out)
     let count=0
     for(let i=3;i<out.length;i+=28)count+=Number(out[i]>20)
     return Math.round(7000*count/(c.width*c.height))/10
    })
    return {width:innerWidth,overflow:document.body.scrollWidth-innerWidth,
       spill:[...document.querySelectorAll(".heading,.forces,.read,.note,button")].filter(el=>el.scrollWidth>el.clientWidth+1).map(el=>el.className),
       cards:a.map(el=>el.querySelector(".heading").innerText),gl,
       sources:contactReplay.heads,values:a.map(el=>el.querySelector(".read").innerText),error:document.querySelector("#error").textContent}
  })
  if(status.error||status.overflow>1||status.spill.length||status.gl.some(v=>v<=.1))errors.push(["layout",k,status])
  checks.push({k,ms,...status});console.log(k,ms,status.gl,status.overflow,status.spill)
  if(shot)await page.screenshot({path:path.join(folder,shot+".png"),fullPage:true})
 }
 const count=await page.evaluate(()=>contactReplay.count)
 const shots=compare?{0:"viewer-compare",1:"viewer-four",2:"viewer-reverse",9:"viewer-gripper",12:"viewer-clear-k06",13:"viewer-clear-k31"}:{0:"viewer-improved",1:"viewer-second",4:"viewer-overview",5:"viewer-top",8:"viewer-gripper",15:"viewer-box"}
 for(let k=0;k<count;k++){
  await page.locator("#human").setChecked(k===5)
  await check(k,compare?([5,6,11].includes(k)?170:k===0?860:k>=12?875:1000):k===8?105:k===5?170:k===2?90:1000,shots[k])
 }
 await page.selectOption("#preset","0")
 await page.locator("#play").click()
 await page.waitForFunction(()=>contactReplay.time>10)
 await page.locator("#play").click()
 await page.locator("#reset").click()
 if(await page.evaluate(()=>contactReplay.time!==0))throw Error("Reset failed")
 await page.locator("#left .chart").click({position:{x:260,y:20}})
 if(await page.evaluate(()=>contactReplay.time<250))throw Error("Seeking failed")
 await page.selectOption("#speed",".1");await page.locator("#home").click()
 await page.setViewportSize({width:390,height:870});await check(0,1000,"viewer-mobile")
 await page.setViewportSize({width:320,height:700});await check(6,1125)
 await page.emulateMedia({colorScheme:"dark"})
 await page.setViewportSize({width:1130,height:848});await check(2,1000)
 fs.writeFileSync(path.join(folder,"viewer-check.json"),JSON.stringify({checks,errors},null,2))
 if(errors.length)throw new Error("Viewer checks failed")
 } finally {console.log("issues",JSON.stringify(errors).slice(0,850));await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
