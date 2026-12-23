/* Render the paired views from a fresh offline viewer, retaining searchable type in the PDF. */
const {chromium}=require("playwright"),{pathToFileURL}=require("node:url")
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict')
// Usage: node scripts/render_top.cjs [path to the output of s1_top_contacts]
async function main(){
 const dest=process.argv.slice(2).find(arg=>arg!=='--sample')||'runs/demo_middle/s1_finetune/top_contacts'
 process.chdir(path.resolve(dest))
 fs.mkdirSync('work',{recursive:true})
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'/usr/bin/google-chrome',headless:true,args:['--disable-dev-shm-usage','--disable-background-networking','--disable-extensions','--disable-gpu']})
 try{
 const context=await browser.newContext({viewport:{width:1056,height:1620},deviceScaleFactor:2,offline:true,locale:'ko-KR',colorScheme:'light'})
 const page=await context.newPage()
 const errors=[]
 page.on('pageerror',e=>errors.push(String(e)))
 page.on('request',r=>{if(r.url().startsWith('http'))errors.push(r.url().slice(0,60))})
 await page.goto(pathToFileURL(path.resolve('top-viewer.html')).href)
 const frame=page.mainFrame()
 await frame.locator('#s1topcontact canvas[data-frame="3"]').first().waitFor()
 const setup=await frame.evaluate(()=>({
    keys:[...document.querySelector('#topkey').options].map(o=>o.value),
    width:document.querySelector('#s1topcontact').clientWidth,
    rules:[...document.querySelectorAll('style')].map(s=>s.textContent).join(' ')
 }))
 let w=setup.width+80,h=Math.ceil(w*Math.SQRT2)
 const book=await context.newPage()
 await book.setViewportSize({width:w,height:h+4})
 book.on('pageerror',e=>errors.push(String(e)))
 await book.setContent('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>S1 상판의 라운드팁 접점 비교</title></head><body><div id="s1topcontact"></div></body></html>')
 await book.addStyleTag({content:setup.rules})
 await book.addStyleTag({content:[
  '@page{size:'+w+'px '+h+'px;margin:0}',
  'html,body{border:none!important;margin:0!important;padding:0!important;background:var(--background);-webkit-print-color-adjust:exact;print-color-adjust:exact;font-size:15.5px}',
  '#s1topcontact{display:block;width:'+w+'px;margin:0;padding:0;max-width:none;font-family:"Noto Sans CJK KR","Noto Sans KR",sans-serif}',
  '.plate{width:'+w+'px;height:'+(h-1)+'px;box-sizing:border-box;padding:32px 40px 28px;display:flex;flex-direction:column;justify-content:space-between;break-after:page;break-inside:avoid}',
  '.plate:last-child{break-after:auto}',
  '.mast,.sub,.stage{display:flex;gap:10px;align-items:baseline;justify-content:space-between}',
  '.mast h1{font-size:27px;font-weight:650;letter-spacing:-.045em;line-height:1.45;margin:0}',
  '.mast strong{margin-right:16px;font-weight:700;color:var(--pre)}',
  '.mast span{font-weight:500;color:var(--muted-foreground);font-size:15px}',
  '.sub{margin-top:12px;font-size:16px}.sub .legend{margin-bottom:0!important}',
  '.stage{margin-bottom:8px}.stage h2{font-size:20px;letter-spacing:-.025em;font-weight:650;margin:0}.stage span{color:var(--muted-foreground);font-size:14px}',
  '.plate .canvasbox img{display:block;width:100%;height:100%;position:absolute;inset:0}',
  '#s1topcontact .plate .row{padding:5px 0}',
  '#s1topcontact .plate .titleband h3{font-size:18px}',
  '.foot{border-top:1px solid var(--border);padding-top:11px;line-height:1.7;font-size:14px}',
  '.foot b{font-weight:600;margin-right:9px}.foot .note{color:var(--muted-foreground)}',
  '.foot .bottom{display:flex;justify-content:space-between;align-items:baseline;gap:10px}',
  '.foot .page{font-variant-numeric:tabular-nums;white-space:nowrap}'
 ].join(' ')})
 async function collect(k,mode){
  const plate=await frame.evaluate(async({k,mode})=>{
    const root=document.querySelector('#s1topcontact')
    const one=s=>root.querySelector(s)
    const change=(id,v)=>{const e=one('#'+id);e.value=v;e.dispatchEvent(new Event('change'))}
    change('topkey',k);change('topseed','3');change('toprank',mode);change('topsurface','clear')
    let sections=[],ok4=!one('#tip4').disabled
    for(const [i,n] of (ok4?[3,4]:[3,3]).entries()){
      one('#tip'+n).click()
      const look=(!ok4&&i)?'tilt':'top'
      one('[data-look='+look+']').click()
      await new Promise(res=>requestAnimationFrame(()=>requestAnimationFrame(res)))
      const orig=one('.group')
      const c=orig.cloneNode(true)
      for(const [j,cn] of Array.from(c.querySelectorAll('canvas')).entries()){
        const real=orig.querySelectorAll('canvas')[j]
        if(real.dataset.frame!==k||real.dataset.count!==String(n)||real.dataset.valid!=='true')throw Error('bad projection '+[k,n,j,mode])
        const img=document.createElement('img')
        img.src=real.toDataURL('image/png')
        img.setAttribute('alt',real.getAttribute('aria-label'))
        cn.replaceWith(img)
      }
      let title=look==='tilt'?'같은 3점을 사선에서 본 모습':'라운드팁 '+n+'개'
      let detail=look==='tilt'?'이 키프레임에는 4점 예측이 없음':one('#topcontext').textContent
      sections.push('<div><div class="stage"><h2>'+title+'</h2><span>'+detail+'</span></div>'+c.outerHTML+'</div>')
    }
    const legend=one('.legend').cloneNode(true)
    legend.querySelector('#tophand').removeAttribute('id')
    return {legend:legend.outerHTML,sections:sections.join(''),foot:one('#topdyn').textContent}
  },{k,mode})
  const tag='K'+k.padStart(2,'0'),type=mode?'네트워크 첫 후보':'정적 ρ로 선택한 최종 접점'
  const num=String(setup.keys.indexOf(k)+1).padStart(2,'0')
  const head='<header><div class="mast"><h1><strong>'+tag+'</strong>상판 접촉점의 파인튜닝 전후 비교</h1><span>261209 S1A2　/　시드 3　/　팁 접근 가능 표면</span></div><div class="sub">'+plate.legend+'<b>'+type+'</b></div></header>'
  const tail='<footer class="foot"><div><b>거리 기준</b>각 팁이 맡은 손 부위에서 가장 가까운 시연 접점까지의 3차원 거리. 가려진 접점도 같은 위치에 투영했습니다.</div><div class="bottom"><span class="note">'+plate.foot+(mode?' 후보의 순위는 네트워크가 정하며, 표의 ρ는 각 후보를 별도로 채점한 값입니다.':'')+'</span><span class="page">'+(mode?'':num+' / '+setup.keys.length)+'</span></div></footer>'
  const check=await book.evaluate(async({head,body,tail,id})=>{
    const sheet=document.createElement('article')
    sheet.id=id;sheet.className='plate';sheet.innerHTML=head+body+tail
    document.querySelector('#s1topcontact').appendChild(sheet)
    await Promise.all([...sheet.querySelectorAll('img')].map(m=>m.decode()))
    await document.fonts.ready
    let items=[...sheet.children].map(x=>x.getBoundingClientRect())
    let gaps=items.slice(1).map((r,i)=>r.top-items[i].bottom)
    return {minGap:Math.min(...gaps),over:sheet.scrollHeight-sheet.clientHeight,excess:sheet.scrollWidth-sheet.clientWidth,px:items[3].bottom-sheet.getBoundingClientRect().top}
  },{head,body:plate.sections,tail,id:tag})
  if(check.over||check.excess||check.minGap<4)throw Error('print overflow '+tag+JSON.stringify(check))
  if(k==='3')console.log(tag,mode,check)
  if(k==='3'||(!mode&&['6','20'].includes(k))){
   await book.locator('#'+tag).screenshot({path:tag+(mode?'-network':'')+'.png',scale:'device',timeout:10000})
  }
 }
 await collect('3',1)
 await book.evaluate(()=>document.querySelector('#s1topcontact').replaceChildren())
 let keys=process.argv.includes('--sample')?['3','1']:setup.keys
 for(const k of keys)await collect(k,0)
 await book.pdf({path:process.argv.includes('--sample')?'work/check.pdf':'all-frames.pdf',printBackground:true,preferCSSPageSize:true,tagged:true,outline:true})
 assert.deepEqual(errors,[])
 console.log('Pages prepared',keys.length)
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
