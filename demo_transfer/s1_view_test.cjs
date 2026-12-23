const fs = require('fs')
const path = require('path')
const {pathToFileURL} = require('url')
const {chromium} = require('playwright')
const assert = require('node:assert/strict')
const dir = process.env.S1_DIR || path.join(__dirname, '../runs/demo_middle/s1_finetune')
const meta = JSON.parse(fs.readFileSync(path.join(dir, 's1-viewer.json'), 'utf8'))
const prefix = '261209_S1A2_'
async function check() {
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME || '/usr/bin/google-chrome',
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-dev-shm-usage','--disable-background-networking']})
  const errors = []
  try {
    const page = await browser.newPage({viewport:{width:1470,height:1060},offline:true})
    page.setDefaultTimeout(60000)
    page.on('pageerror', e=>errors.push(String(e)))
    page.on('request', r=>{if (!r.url().startsWith('file:'))errors.push(r.url().slice(0,100))})
    await page.goto(pathToFileURL(path.join(dir,'s1-viewer.html')).href)
    await page.waitForFunction(()=>window.contactView || document.getElementById('issue').textContent)
    async function verify(){
      const state=await page.evaluate(()=>{
        const g=id=>document.getElementById(id)
        return {key:window.contactView?.current,n:window.contactView?.frames.length,err:g('issue').textContent,
          counts:['a','b'].map(id=>g(id).querySelectorAll('tr[data-i]').length),
          labels:['a','b'].map(id=>g(id).querySelector('h2')?.textContent),
          scores:['a','b'].map(id=>g(id).querySelector('.stats strong')?.textContent),
          stage:g('stage').value,seed:g('seed').value,mode:g('mode').value,delta:Number(g('contrast').dataset.change),
          windowWidth:innerWidth,width:document.documentElement.scrollWidth}
      })
      assert(!state.err && state.key && state.n===54 && state.n===meta.frames, JSON.stringify(state))
      assert(state.counts.every(n=>n===Number(state.mode.slice(-1))),JSON.stringify(state))
      assert(state.labels[0].includes('파인튜닝 전') && state.labels[1].includes('파인튜닝 후'))
      assert(state.stage.endsWith('_'+state.seed) && state.width<=state.windowWidth+1,JSON.stringify(state))
      assert(Math.abs((parseFloat(state.scores[1])||0)-(parseFloat(state.scores[0])||0)-state.delta)<0.0101)
      return state
    }
    const capture=async name=>{
      if(process.env.S1_DIR)return
      await page.waitForTimeout(400)
      await page.screenshot({path:path.join(dir,name+'.png')})
    }
    const a=await verify()
    assert.equal(a.key,prefix+'K06_leg4')
    assert(a.delta < -6.4)
    await capture('s1-viewer')
    if(meta.sources.s1_transfer_forces){
      await page.locator('#force').click()
      assert.equal((await verify()).stage,'clear_3')
      assert.equal(await page.locator('.mj-axes span').count(),24)
      const py=async id=>page.locator(id+' .mj-axes').first().locator('span').nth(2).innerText()
      assert.equal(await py('#a'),'+Y ✓')
      assert.equal(await py('#b'),'+Y ×')
      await capture('s1-six-axes')
      await page.locator('#force').click()
      assert.equal(await page.locator('.mj-axes span').count(),0)
      assert.deepEqual(await verify(),a)
    }
    await page.locator('#gain').click()
    const b=await verify()
    assert.equal(b.key,prefix+'K04_leg4')
    assert(b.delta>1.0)
    await capture('s1-gain')
    await page.locator('#loss').click()
    assert.deepEqual(await verify(),a)
    for(const action of ['better','worse','closer']){
      const el=page.locator('#'+action)
      const first=await verify()
      assert(await el.isEnabled())
      await el.click()
      const next=await verify()
      assert(next.key!==first.key)
      if(action==='better')assert(next.delta>0)
      if(action==='worse')assert(next.delta<0)
    }
    await page.locator('#loss').click()
    if(meta.revised){
      await page.locator('#updated').click()
      const revision=await verify()
      assert.equal(revision.key,prefix+'K06_leg4')
      assert.equal(revision.mode,'margin304')
      assert.equal(revision.stage,'clear_3')
      assert.equal(await page.locator('#b .mj-axes').first().locator('span').nth(2).innerText(),'+Y ✓')
      await page.locator('#loss').click()
      const baseline=await verify()
      for(const method of ['mined10','mined30','margin10','margin30']){
        await page.selectOption('#mode',method+'4')
        const update=await verify()
        if(method.endsWith('30'))assert.equal(update.scores[0],baseline.scores[0])
        await page.locator('#force').click()
        assert.equal(await page.locator('.mj-axes span').count(),24)
        if(method==='margin30')await capture('s1-revised-view')
        await page.locator('#force').click()
      }
    }
    await page.selectOption('#mode','ten3')
    for(const seed of meta.seeds) {
      await page.selectOption('#seed',String(seed))
      await verify()
      await page.selectOption('#stage','clear_'+seed)
      await verify()
    }
    await page.evaluate(()=>window.contactView.navigate('261209_S1A2_K06_top','local4','clear_37'))
    await verify()
    await page.locator('#a tr[data-i]').first().click()
    await page.locator('#focus').click()
    await page.locator('#movement').uncheck()
    await page.locator('#nearby').check()
    await page.setViewportSize({width:390,height:900})
    await page.waitForTimeout(400)
    await verify()
    await page.locator('#gain').click()
    assert.equal((await verify()).key,b.key)
    await page.setViewportSize({width:320,height:870})
    await page.waitForTimeout(400)
    await verify()
    assert.deepEqual(errors,[])
    console.log('Offline rendering verified',a.scores,b.scores,meta.conditions,meta.seeds)
  }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1})
