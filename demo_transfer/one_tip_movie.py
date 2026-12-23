"""Three-way time-aligned playback of six verified free-body MuJoCo trials."""
import argparse
import subprocess
import numpy as np
from PIL import Image,ImageDraw
from .mj_movie import View,label,DARK,MUTED,PALE,TEAL,STROKE,BLUE,PW,PH,W,H,FPS
from .one_tip import DIR,MOV,SYSTEM
from .one_tip_summary import collect

NAMES=("ConDexScale 원본","기존 파이프라인","개선 파이프라인")
RUNS=("Net1 + Net2","focused","prn_stats")
COLS=(34,551,1068)
CW=498
CROP=(PW-CW)//2
WARN="#b43731"
PINK="#9e2562"
YELLOW="#bd5a00"
GOLD="#ffb937"
NOTE="#274564"
PATH=DIR.parent/"one-tip"
CAMERA=([.008,0,-.003],[.13,-1.,.19],.364)
def scene(k,info,by):
    slots=[]
    j=info["config"]["index"]
    for i,m in SYSTEM.items():
        v=View(MOV/("K%02d"%k)/m,camera=CAMERA)
        last=np.flatnonzero(v.ms>=90.)
        stop=int(last[0]) if len(last) else v.rows-1
        v.render(0)
        pos=v.coord(v.d.body(v.r["tips"][j]).xpos)-[CROP,0]
        slots.append(dict(view=v,stop=stop,origin=pos,record=by[i,5.],pos=i,j=j,cache={}))
    return slots

def panel(s,ref,t,annotate=False):
    v=s["view"]
    now=min(v.rows-1,int(round(t/v.r["dt"])))
    k=min(s["stop"],now)
    if k not in s["cache"]:
        s["cache"].clear()
        pic=v.render(k).crop((CROP,0,CROP+CW,PH))
        pos=v.coord(v.d.body(v.r["tips"][s["j"]]).xpos)-[CROP,0]
        s["cache"][k]=pic,pos
    base,pos=s["cache"][k]
    pic=base.copy()
    d=ImageDraw.Draw(pic)
    if s["pos"]>=0:
        a,b=pos
        for size,c,width in [(15,"white",5),(14,YELLOW,3)]:
            d.ellipse((a-size,b-size,a+size,b+size),outline=c,width=width)
        if annotate:
            x=51 if s["j"]==0 else 60
            e=max(30,b-29)
            d.line([(x+45,e),(x+85,e),(a-17,b)],fill=YELLOW,width=2)
            label(d,(x,e),"P%d"%(s["j"]+1),21,True,YELLOW)
            if s["pos"]==10:
                c,h=ref
                d.ellipse((c-9,h-9,c+9,h+9),outline=MUTED,width=2)
                x=max(c,a)+60
                d.line([(a+16,b),(x,b),(x,h),(c+12,h)],fill=YELLOW,width=2)
                for y in (b,h):d.line((x-5,y,x+5,y),fill=YELLOW,width=2)
                label(d,(x+10,(b+h)/2),"이동",16,True,YELLOW)
    if k<now:
        d.rounded_rectangle((14,13,205,49),radius=7,fill=DARK)
        label(d,(25,30),f"화면 정지   {v.t['time'][k]:.3f} s",17,True,"white")
    scale=.050*PH/CAMERA[2]
    d.line((32,PH-23,32+scale,PH-23),fill=MUTED,width=2)
    for x in [32,32+scale]:d.line((x,PH-27,x,PH-19),fill=MUTED,width=2)
    label(d,(32,PH-44),"50 mm",15,False,MUTED)
    return pic,k,now

def chart(d,x,y,level):
    passed=set(map(float,level["passing_forces"].split()))
    label(d,(x,y),"힘별 통과",16,True,NOTE)
    for i in range(21):
        lx=x+96+17*i
        ok=i/2 in passed
        d.rounded_rectangle((lx,y-8,lx+13,y+8),radius=2,fill=TEAL if ok else "#f2c9c4")
        if i in (0,10,20):
            label(d,(lx+7,y+24),str(i//2)+(" N" if i==20 else ""),14,True,NOTE,"mm")
        if i==10:d.polygon([(lx+1,y-18),(lx+12,y-18),(lx+7,y-11)],fill=DARK)
    hint=f"{level['n_pass']} / 21"
    label(d,(x,y+24),hint,15,True,MUTED)

def header(d,t1,t2,num):
    label(d,(34,35),"외력 시험    /    MUJOCO     •     261209_S1A2     /     4점 파지",17,True,TEAL)
    label(d,(1566,35),num,18,True,MUTED,"rm")
    label(d,(32,85),t1,36,True)
    label(d,(35,135),t2,21,False,MUTED)

def verdict(z):
    if z["strict"]:return f"통과    최대 이동 {z['max_mm']:.2f} mm",TEAL
    return f"실패    {round(z['first_exit']*2000)/2:g} ms에 자세 이탈",WARN

def chapter(k,info,slots,t):
    img=Image.new("RGB",(W,H),PALE)
    d=ImageDraw.Draw(img)
    cfg=info["config"]
    j=cfg["index"]
    move=f"두 파이프라인에서 P{j+1} 위치 차이는 {cfg['distance_mm']:.1f} mm입니다. 다른 세 점과 네 점의 법선은 같습니다."
    key=f"K{k:02d}   /   다리 {cfg['id'][-1]}"
    txt="개선 파이프라인만 버틴 장면" if k==6 else "개선 파이프라인만 놓친 장면"
    header(d,key+"     "+txt,move,("01" if k==6 else "02")+"   /   03")
    label(d,(1566,83),f"{t:.2f} s    /    2.00 s",26,True,DARK,"rm")
    label(d,(1566,134),"중력 유지    ·    수평 외력 최대 5 N",19,True,PINK,"rm")
    for n,(x,s) in enumerate(zip(COLS,slots)):
        d.rounded_rectangle((x,175,x+CW,793),radius=12,fill="white")
        label(d,(x+18,204),NAMES[n],24,True)
        label(d,(x+CW-17,204),RUNS[n],16,False,MUTED,"rm")
        pic,i,now=panel(s,slots[1]["origin"],t,t<.74)
        img.paste(pic,(x,232))
        v,z=s["view"],s["record"]
        exit_time=z["first_exit"]
        if t>=2 or (exit_time is not None and t+1.e-8>=exit_time):
            word,c=verdict(z)
        else:
            word="중력만 작용" if t<=.75 else ("외력 작용 중" if t<1.35 else "외력 제거 후")
            c=NOTE
        label(d,(x+18,681),word,22,True,c)
        label(d,(x+CW-16,681),"접촉  %d / 4"%int((v.t["force"][i]>.1).sum()),17,True,MUTED,"rm")
        chart(d,x+19,736,info["levels"][s["pos"]+1])
    x0,x1=37,1564
    pos=lambda v:x0+(x1-x0)*v/2.
    d.rounded_rectangle((x0,821,x1,836),radius=5,fill="#ccdae1")
    d.rectangle((pos(.75),821,pos(1.35),836),fill="#dc91b5")
    d.ellipse((pos(t)-10,818,pos(t)+10,839),fill=DARK)
    for v,word in [(0,"0 s"),(.75,"0.75 s   밀기 시작"),(1.35,"1.35 s   외력 제거"),(2.,"2 s")]:
        label(d,(pos(v),858),word,16,True,MUTED,("l" if v==0 else "r" if v==2 else "m")+"m")
    label(d,(35,900),"●  접촉 중     ○  비접촉",18,True,BLUE)
    label(d,(258,900),"◎  위치가 다른 팁",18,True,YELLOW)
    label(d,(475,900),"→  수평 외력",18,True,PINK)
    label(d,(708,900),"■  힘별 통과",18,True,TEAL)
    label(d,(894,900),"■",21,True,"#e6a29c")
    label(d,(919,900),"실패     0.5 N 간격으로 각각 처음부터 시험",18,False,MUTED)
    label(d,(1566,900),"재생  0.25×",18,True,DARK,"rm")
    label(d,(35,936),"이동 10 mm 또는 회전 10° 초과 시 자세 이탈   ·   이탈 후 이동 90 mm에서 해당 화면과 접촉 수 정지   ·   통과 판정에는 접촉 유지와 힘 제한도 적용",17,False,MUTED)
    return img

def overview(data,rows,audit):
    img=Image.new("RGB",(W,1090),PALE)
    d=ImageDraw.Draw(img)
    header(d,"같은 5 N으로 밀어도, 한 점의 위치에 따라 결과가 갈립니다",
      "기존 파이프라인과 개선 파이프라인이 네 점 중 한 점만 다르게 고른 두 사례입니다. 원본은 자체 예측한 네 점을 사용했습니다.","03   /   03")
    for col,(x,m) in enumerate(zip(COLS,SYSTEM.values())):
        label(d,(x+18,190),NAMES[col],24,True)
        label(d,(x+CW-17,190),RUNS[col],17,False,MUTED,"rm")
        for j,k in enumerate((6,31)):
            cfg=data[k][0]["config"]
            top=218+j*288
            pic1,pic2,z=rows[k][col]
            d.rounded_rectangle((x,top,x+CW,top+276),radius=10,fill="white")
            for num,p in enumerate((pic1,pic2)):
                xx=x+10+num*243
                img.paste(p.crop((16,0,CW-16,PH)).resize((235,212),Image.Resampling.LANCZOS),(xx,top+4))
            label(d,(x+20,top+22),f"K{k:02d}",18,True,NOTE)
            label(d,(x+CW-20,top+22),"5 N",17,True,PINK,"rm")
            if col>0:label(d,(x+20,top+49),"P%d"%(cfg["index"]+1),15,True,YELLOW)
            word,c=verdict(z)
            label(d,(x+18,top+245),word,22,True,c)
        d.rounded_rectangle((x,808,x+CW,938),radius=10,fill="white")
        z=next(z for z in audit["trials"] if z["method"]==m)
        label(d,(x+18,844),"전체 108조건 통과",18,False,MUTED)
        label(d,(x+CW-18,843),f"{z['strict']}건",27,True,DARK,"rm")
        label(d,(x+18,899),"통과한 건 중 시연점 10 mm 이내",18,False,MUTED)
        label(d,(x+CW-18,898),f"{z['near_strict']}건",27,True,TEAL,"rm")
    pair=next(r for r in audit["leg_pairs"] if r["method_a"]=="focused")
    label(d,(34,980),f"다리 {pair['n']}조건에서 개선 파이프라인만 통과한 경우는 {pair['only_current']}건, 기존 파이프라인만 통과한 경우는 {pair['only_original']}건입니다. 상판 66조건은 세 모델 모두 실패했습니다.",22,True,DARK)
    label(d,(35,1024),"각 칸 왼쪽은 밀기 전, 오른쪽은 1.10초 시점입니다. 이탈하면 이동 90 mm에서 화면을 멈췄습니다. 주황색 원은 위치가 달라진 팁입니다.",18,False,MUTED)
    label(d,(35,1060),"첫 예측   ·   접근 가능한 동일 표면   ·   3점 55조건, 4점 53조건   ·   중력과 수평 외력   ·   가상 라운드팁   ·   자세 한계 10 mm, 10°   ·   같은 키프레임을 반복 평가",17,False,MUTED)
    return img
def render(preview=False):
    data,audit=collect()
    proc=None
    if not preview:
        proc=subprocess.Popen(["ffmpeg","-nostdin","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
            "-s",f"{W}x{H}","-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","16",
            "-pix_fmt","yuv420p","-threads","2","-movflags","+faststart",str(PATH.with_suffix(".tmp.mp4"))],stdin=subprocess.PIPE)
    rows={}
    try:
        for k,(info,by,checks) in data.items():
            print("Rendering",k,flush=True)
            slots=scene(k,info,by)
            try:
                rows[k]=[(panel(s,slots[1]["origin"],.68)[0],panel(s,slots[1]["origin"],1.10)[0],s["record"]) for s in slots]
                for t,name in [(.68,"start"),(.92,"push"),(2.,"end")]:
                    chapter(k,info,slots,t).save(DIR/f"K{k:02d}/{name}.png")
                if proc:
                    count=8*FPS
                    for i in range(count+1):
                        out=chapter(k,info,slots,i/(4*FPS)).tobytes()
                        for _ in range(25 if i==0 else 45 if i==count else 1):proc.stdin.write(out)
            finally:
                for s in slots:s["view"].close()
        conclusion=overview(data,rows,audit)
        conclusion.save(PATH.with_suffix(".png"))
        if proc:
            screen=Image.new("RGB",(W,H),PALE)
            width=round(conclusion.width*H/conclusion.height)
            screen.paste(conclusion.resize((width,H),Image.Resampling.LANCZOS),((W-width)//2,0))
            out=screen.tobytes()
            for _ in range(6*FPS):proc.stdin.write(out)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():raise RuntimeError("Video encoding failed")
    if proc:PATH.with_suffix(".tmp.mp4").replace(PATH.with_suffix(".mp4"))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    render(**vars(p.parse_args()))
