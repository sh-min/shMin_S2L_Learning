const fs=require("fs"),path=require("path"),{pathToFileURL}=require("url")
const {chromium}=require("playwright")
const dir=path.join(__dirname,"../runs/demo_middle/condex")
;(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME||"/usr/bin/google-chrome",
   args:["--enable-unsafe-swiftshader","--use-angle=swiftshader","--disable-dev-shm-usage","--disable-background-networking"]})
 const errors=[]
 try{
   const page=await browser.newPage({viewport:{width:1450,height:1030},offline:true})
   page.setDefaultTimeout(100000)
   page.on("pageerror",e=>errors.push(String(e)))
   page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url().slice(0,80))})
   await page.goto(pathToFileURL(path.join(dir,"network-viewer.html")).href)
   await page.waitForFunction(()=>window.contactView || document.querySelector("#issue").textContent)
   const meta=JSON.parse(fs.readFileSync(path.join(dir,"network-viewer.json"),"utf8"))
   const verify=async()=>{
     const snapshot=await page.evaluate(()=>({
       id:window.contactView?.current,err:document.querySelector("#issue").textContent,n:window.contactView?.frames.length,
       rows:[...document.querySelectorAll("article")].map(n=>n.querySelectorAll("tr[data-i]").length),
       desc:document.querySelector("#contrast").textContent,
       labels:[...document.querySelectorAll("article h2")].map(n=>n.textContent),
       stage:document.querySelector("#stage").value,seed:document.querySelector("#seed").value,
       width:document.documentElement.scrollWidth,client:innerWidth
     }))
     if(snapshot.err||!snapshot.id||snapshot.n!==213||snapshot.rows[0]<3||snapshot.rows[0]!==snapshot.rows[1]||
       !snapshot.desc.includes("현재 ρ 차이")||!snapshot.stage.endsWith("_"+snapshot.seed)||snapshot.width>snapshot.client+1||
       snapshot.labels.length!==2||snapshot.labels.some(x=>x.includes("undefined"))) throw Error(JSON.stringify(snapshot))
     console.log(snapshot.id,snapshot.stage,snapshot.rows.join("/"),snapshot.desc)
     return snapshot
   }
   const first=await verify()
   await page.screenshot({path:path.join(dir,"network-viewer.png")})
   for(const v of ["better","worse","closer"]){
      const start=await page.evaluate(()=>contactView.current)
      await page.locator("#"+v).click()
      const x=await verify()
      if(start===x.id)throw Error("Unchanged example")
   }
   await page.selectOption("#mode","pair3")
   await page.selectOption("#stage","near_3")
   for(const seed of meta.seeds){
      await page.selectOption("#seed",String(seed))
      await verify()
   }
   await page.evaluate(()=>contactView.navigate("261209_S1A2_K06_top","b104","greedy_"+
        document.getElementById("seed").value))
   await verify()
   await page.locator("#a tr[data-i]").first().click()
   await page.locator("#focus").click()
   await page.setViewportSize({width:390,height:900})
   await page.waitForTimeout(400)
   await verify()
   if(errors.length)throw Error(JSON.stringify(errors))
   console.log("Offline checks passed",first.id)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
