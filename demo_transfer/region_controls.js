// Controls for the offline comparison of the complete-network predictions.
export function selectMode(D, modes, aliases, opt, refresh) {
  const seed = document.getElementById('seed')
  const stage = document.getElementById('stage')
  if(D.transfer) {
    Object.assign(aliases,{before10:'파인튜닝 전',before30:'파인튜닝 전',after10:'파인튜닝 후',after30:'파인튜닝 후',local30:'파인튜닝 후'})
    for(const k of Object.keys(modes))delete modes[k]
    for(const [id,text,l,r] of [
      ['raw','30 mm','before30','after30'],
      ['ten','10 mm','before10','after10'],
      ['local','30 mm 거리 강조','before30','local30']]){
      for(const n of [3,4])modes[id+n]=[text+' · '+n+'점',l,n,r,n]
    }
    if(D.revised){
      for(const [setting,caption] of [['mined','정답 추가'],['margin','거리 완화']]){
        for(const radius of [10,30]){
          const key=setting+radius
          aliases[key]='파인튜닝 후'
          for(const n of [3,4])modes[key+n]=[radius+' mm '+caption+' · '+n+'점','before'+radius,n,key,n]
        }
      }
    }
    opt('seed',D.regional.map(n=>[n,String(n)]),D.regional[0])
    const setSurface=key=>opt('stage',D.surfaces.map(id=>[id+'_'+seed.value,id==='fixed'?'기본 표면':'팁 접근 가능 표면']),key+'_'+seed.value)
    setSurface('fixed')
    seed.onchange=()=>{setSurface(stage.value.split('_')[0]);refresh()}
    return
  }
  Object.assign(aliases, {original:'ConDexScale 원본',one_axis_metric:'기존 파이프라인',one_region10:'개선 파이프라인 (10 mm)',one_region30:'개선 파이프라인 (30 mm)'})
  for(const k of Object.keys(modes))delete modes[k]
  for(const [name,label,a,b] of [
    ['raw','원본과 10 mm','original','one_region10'],
    ['r30','원본과 30 mm','original','one_region30'],
    ['b10','기존과 10 mm','one_axis_metric','one_region10'],
    ['b30','기존과 30 mm','one_axis_metric','one_region30'],
    ['pair','10 mm와 30 mm','one_region10','one_region30'],
    ['b0','원본과 기존','original','one_axis_metric']]){
    for(const n of [3,4])modes[name+n]=[label+' · '+n+'점',a,n,b,n]
  }
  opt('seed', D.regional.map(n=>[n,String(n)]),D.regional[0])
  function setOptions(policy){
    opt('stage',[['best','ρ 최대'],['near','10 mm 우선'],['greedy','첫 예측']].map(([id,text])=>[id+'_'+seed.value,text]),policy+'_'+seed.value)
  }
  setOptions('best')
  seed.onchange=()=>{setOptions(stage.value.split('_')[0]);refresh()}
}

export function showPairs(D, current, mode, stage, modes, navigate) {
  const [,a,n,b,m]=modes[mode]
  const delta=x=>(x>1e-8?'+':'')+(Math.abs(x)<1e-8?'0.000':x.toFixed(3))
  const list=[]
  for(const row of D.frames) {
    const x=row.preds[a]?.[n]?.[stage],y=row.preds[b]?.[m]?.[stage]
    if(!x||!y)continue
    if(x.count!==y.count)throw Error('Different budgets')
    const d=(y.rho??0)-(x.rho??0)
    list.push({id:row.id,x,y,d,closer:y.near&&y.rho!=null&&!(x.near&&x.rho!=null)})
  }
  const sel=list.find(z=>z.id===current.id)
  const avg=key=>list.reduce((s,z)=>s+(z[key].rho??0),0)/list.length
  document.getElementById('contrast').textContent='현재 ρ 차이  '+delta(sel.d)+'　·　'+n+'점 전체 '+list.length+'조건 평균  '+avg('x').toFixed(3)+' → '+avg('y').toFixed(3)+'　·　좌우 각 '+sel.x.count+'개 검사'
  if(D.transfer){
    const out=document.getElementById('contrast')
    out.textContent='이 장면  ρ '+delta(sel.d)+'　·　최대 거리 '+delta(sel.y.max-sel.x.max)+' mm　·　'+n+'점 '+list.length+'조건의 평균 ρ  '+avg('x').toFixed(3)+' → '+avg('y').toFixed(3)
    out.dataset.change=String(sel.d)
  }
  for(const [id,text,filter] of [
    ['better','ρ 상승',v=>v.d>1e-8],['worse','ρ 하락',v=>v.d< -1e-8],['closer','근접 개선',v=>v.closer]]){
    const btn=document.getElementById(id),subset=list.filter(filter)
    btn.textContent=text+' '+subset.length+'건 ›'
    btn.disabled=!subset.length
    btn.onclick=()=>{if(subset.length)navigate(subset[(subset.findIndex(r=>r.id===current.id)+1)%subset.length].id,mode,stage)}
  }
}
