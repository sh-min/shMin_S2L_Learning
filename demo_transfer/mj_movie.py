"""Render recorded MuJoCo states. No physics recomputation, geometrical morphing or interpolation."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess,json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
from .mj_scene import OUT,ASSET,DATA,shape,vals,grip_geometry,events
from .common import digest

W,H=1600,960
PW,PH=746,421
FPS=30
DARK="#12273B"
MUTED="#4b6277"
PALE="#eff4f6"
STROKE="#dae4e9"
TEAL="#007767"
AMBER="#b44213"
ORANGE="#ed6d18"
BLUE="#1762ce"

@lru_cache(maxsize=36)
def font(size,bold):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if bold else "Regular")+".ttc",size,index=1)

def label(draw,xy,txt,size=19,bold=False,color=DARK,align="lm"):
    draw.text(xy,txt,fill=color,font=font(size,bold),anchor=align)

def unit(v):
    v=np.array(v,float)
    return v/np.linalg.norm(v)

class View:
    def __init__(self,folder,overview=False,camera=None):
        self.path=folder
        self.r=json.loads((folder/"result.json").read_text())
        r=self.r
        assert digest(folder/"trace.npz")==r["trace_sha256"] and digest(folder/"scene.xml")==r["xml_sha256"]
        with np.load(folder/"trace.npz") as z:self.t=dict(z)
        root=ET.parse(folder/"scene.xml").getroot()
        if r["gripper_part"]:
            root.find("compiler").set("meshdir",str(ASSET/"assets"))
        main=shape(r["bodies"][0])
        self.main=main
        self.title={"top":"상판","leg":"다리 "+r["bodies"][0][3:],"base":"경첩 상자"}[main]
        if main=="leg":
            center=np.array([-.023,.042,0.]);direction=unit([.55,1.,.4]);scale=.358
        elif main=="top":
            center=np.array([-.03,.045,-.008]);direction=unit([.35,1.,.37]);scale=.59
        else:
            R=np.array(events("261127_S2")[r["id"][:-4]]["world_from_mesh"]["base"])[:3,:3]
            center=np.array([0.,0.,-.115]);direction=unit(R@[-.92,1.35,.78]);scale=1.12
        if camera is not None:
            position,view,scale=camera
            center,direction=np.array(position,dtype=float),unit(view)
        if overview:scale*=1.5;center[2]-=.095
        self.center=center;self.scale=scale
        right=unit(np.cross([0.,0.,1.],direction));up=unit(np.cross(direction,right))
        self.right,self.up=right,up
        vis=ET.SubElement(root,"visual")
        ET.SubElement(vis,"global",offwidth=str(PW*2),offheight=str(PH*2))
        ET.SubElement(vis,"quality",offsamples="4",shadowsize="2048")
        ET.SubElement(vis,"headlight",ambient=".49 .49 .5",diffuse=".49 .49 .49",specular=".11 .11 .11")
        ET.SubElement(vis,"map",znear=".005",zfar="40")
        asset=root.find("asset")
        for node in asset.findall("material"):
            if node.get("name")=="black":node.set("rgba",".135 .185 .245 1")
            node.set("specular",".24")
        ET.SubElement(asset,"texture",name="sky",type="skybox",builtin="gradient",rgb1=".85 .9 .94",rgb2=".935 .957 .975",width="256",height="256")
        world=root.find("worldbody")
        ET.SubElement(world,"camera",name="view",mode="fixed",projection="orthographic",fovy=str(scale),
                       pos=vals(center+1.5*direction),xyaxes=vals(np.r_[right,up]))
        ET.SubElement(world,"light",pos="0.3 -0.35 1",dir="-.3 .35 -1",type="directional",
                      diffuse=".56 .56 .52",specular=".18 .18 .18",castshadow="true")
        ET.SubElement(world,"light",pos="-.5 .2 .65",dir=".5 -.2 -.65",type="directional",
                      diffuse=".23 .26 .28",specular=".1 .11 .12",castshadow="false")
        for i,name in enumerate(r["bodies"]):
            node=root.find(".//body[@name='"+name+"']")
            for child in node.findall("geom"):
                if child.get("name","").startswith("sock") and "piece" in child.get("name",""):
                    child.attrib.update(group="2",rgba=".43 .48 .55 1")
            mesh="vis"+str(i)
            with np.load(DATA/("draw/"+shape(name)+".npz")) as z:
                v=z["v"];f=z["f"]
            ET.SubElement(asset,"mesh",name=mesh,vertex=vals(v),face=" ".join(map(str,f.reshape(-1))),
                          smoothnormal="false",inertia="shell")
            ET.SubElement(node,"geom",type="mesh",name=mesh,mesh=mesh,group="2",mass="0",contype="0",conaffinity="0",
                          rgba=".72 .56 .37 1" if i==0 else ".86 .73 .56 1")
        for name in r["tips"]:
            node=root.find(".//body[@name='"+name+"']")
            length=scale*.12
            ET.SubElement(node,"geom",type="capsule",fromto=f"0 0 -.003 0 0 {-length}",size=".0019",
                         group="2",mass="0",contype="0",conaffinity="0",rgba=".16 .36 .61 1")
        m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        self.m=m
        self.d=mj.MjData(m)
        self.opt=mj.MjvOption()
        self.opt.geomgroup[:]=[1,1,1,0,0,0]
        self.renderer=mj.Renderer(m,PH,PW)
        self.idx=[m.body(b).id for b in r["bodies"]]
        self.rows=len(self.t["time"])
        self.ms=self.t["mm"].max(axis=1)
        self.degs=self.t["deg"].max(axis=1)
        self.plot_scale=max(12.,float(self.ms.max())*1.14)

    def coord(self,x):
        offset=(np.array(x)-self.center)*PH/self.scale
        return np.array([PW/2+offset@self.right,PH/2-offset@self.up])

    def render(self,k):
        m,d=self.m,self.d
        d.qpos[:]=self.t["qpos"][k]
        d.qvel[:]=self.t["qvel"][k]
        d.ctrl[:]=self.t["ctrl"][k]
        mj.mj_forward(m,d)
        if not np.allclose(d.xipos[self.idx],self.t["com"][k],atol=2.e-7):raise ValueError("Trace mismatch")
        self.renderer.update_scene(d,camera="view",scene_option=self.opt)
        img=Image.fromarray(self.renderer.render())
        dr=ImageDraw.Draw(img)
        active=self.t["force"][k]>.1
        points=[]
        if self.r["gripper_part"]:
            g=grip_geometry(m,d)
            points.extend([x+.010*d.geom_xmat[q[0]].reshape(3,3)[:,2] for x,q in zip(g["points"],g["pad_geoms"])])
        points.extend(d.body(n).xpos for n in self.r["tips"])
        for i,x in enumerate(points):
            a,b=self.coord(x)
            if a<0 or b<0 or a>PW or b>PH:continue
            jaw=i<2 and self.r["gripper_part"]
            col=ORANGE if jaw else BLUE
            fill=col if active[i] else "#f6fafa"
            if jaw:
                pts=[(a-8,b),(a,b-8),(a+8,b),(a,b+8)]
                dr.polygon(pts,fill=fill,outline="white" if active[i] else col,width=2)
            else:dr.ellipse((a-6,b-6,a+6,b+6),fill=fill,outline="white" if active[i] else col,width=2)
        com=self.coord(d.xipos[self.idx[0]])
        initial=self.coord(self.t["com"][0,0])
        if np.linalg.norm(com-initial)>6:
            dr.line([tuple(initial),tuple(com)],fill="#97334f",width=2)
            dr.ellipse((*list(initial-6),*list(initial+6)),outline="#97334f",width=2)
        a,b=com
        dr.ellipse((a-4,b-4,a+4,b+4),fill="#132648",outline="white",width=1)
        force=self.t["push_n"][k]
        if force>=.05:
            vec=unit([np.dot(self.right,self.r["axis"]),-np.dot(self.up,self.r["axis"])])
            end=com+vec*(25+force*18)
            normal=np.array([-vec[1],vec[0]])
            dr.line([tuple(com),tuple(end)],fill="white",width=9)
            dr.line([tuple(com),tuple(end)],fill="#9e2562",width=5)
            dr.polygon([tuple(end+9*vec),tuple(end-8*vec+normal*9),tuple(end-8*vec-normal*9)],fill="#9e2562")
        length=50 if self.main=="leg" else 100
        right=20+PH*(length/1000.)/self.scale
        dr.line((20,PH-19,right,PH-19),DARK,2)
        for x in (20,right):dr.line((x,PH-23,x,PH-15),DARK,2)
        label(dr,(20,PH-39),str(length)+" mm",15)
        return img

    def close(self):
        self.renderer.close()
def compose(vs,t,num,total,caption,condition):
    img=Image.new("RGB",(W,H),PALE)
    dr=ImageDraw.Draw(img)
    label(dr,(40,31),"외력 시험    /    MUJOCO   •   "+caption,17,True,TEAL)
    label(dr,(39,83),condition,35,True)
    label(dr,(1560,37),f"시뮬레이션 {t:04.2f} / 2.00 s    ·    0.25×",21,True,align="rm")
    load=max(v.t["push_n"][min(v.rows-1,int(round(t/v.r["dt"])))] for v in vs)
    compare=any(v.r["nominal_load"]=="pilot" for v in vs)
    direct=all(v.r["mode"].startswith("condex/") for v in vs)
    box=all(v.main=="base" for v in vs)
    update=all(v.main=="top" for v in vs) and any(v.r.get("tip_norm_cap_n") is not None for v in vs)
    state="중력만 작용" if t<.75 else "측면 외력" if t<1.35 else "외력 제거 후"
    text="추가 외력 없음" if compare else state+f"    {load:.1f} N"
    if direct:
        text="양쪽 기록 종료" if all(t>v.t["time"][-1]+.001 for v in vs) else ("중력만 작용" if t<.75 else f"+X 외력    {load:.1f} N" if t<1.35 else "외력 제거 후")
    if box and load>0:text=f"오른쪽 외력    {load:.1f} N"
    label(dr,(1560,84),text,25,True,"#982156" if load>0. else MUTED,"rm")
    for vi,v in enumerate(vs):
        x=38+vi*776
        r=v.r
        k=min(int(round(t/r["dt"])),v.rows-1)
        cut=t>v.t["time"][-1]+.001
        tr=v.t
        card=x+760
        dr.rounded_rectangle((x,133,card,836),radius=17,fill="white",outline=STROKE,width=1)
        title=v.title+"    ·    "+f'{sum(r["mass_kg"].values()):.3f} kg'
        if compare:title="모델 기준 하중   ·   1 N" if r["nominal_load"]=="pilot" else "실물 크기 상판의 중력   ·   17.52 N"
        if box:title="경첩 상자   ·   "+r["id"].split("_")[2]+"   "+("열기 도중" if "K05" in r["id"] else "열기 완료")
        if update:title=("기존 예측" if vi==0 else "실물 하중 반영")+"   ·   최대 이동 "+f'{r["max_mm"]:.2f} mm'
        if direct:
            name="ConDexScale 원본" if r["mode"].endswith("/original") else "개선 파이프라인"
            title=name+"    ·    "+v.title+f'   {sum(r["mass_kg"].values()):.3f} kg'
        label(dr,(x+21,170),title,24,True)
        failed=r["first_limit_s"] is not None and t+1.e-9>=r["first_limit_s"]
        status="관측 범위 이탈" if cut else "자세 기준 초과" if failed else "자세 유지 중" if t<1.999 else "자세 유지"
        col=AMBER if failed or cut else TEAL
        dr.rounded_rectangle((card-185,148,card-18,192),22,fill="#fff0dc" if failed else "#e1f3eb")
        label(dr,(card-101,169),status,19,True,col,"mm")
        img.paste(v.render(k),(x+7,205))
        if cut:
            dr.rounded_rectangle((x+27,223,x+342,265),10,fill=DARK)
            label(dr,(x+184,243),f"기록 종료  {r['time_s']:.3f} s   ·   마지막 상태",16,True,"white","mm")
        on=int((tr["force"][k]>.1).sum())
        vals_show=[("링크 최대 이동" if box else "질량중심 이동",f"{v.ms[k]:.2f} mm",v.ms[k]>10.),("링크 최대 회전" if box else "회전",f"{v.degs[k]:.2f}°",v.degs[k]>10.),("접촉 유지",f"{on} / {len(r['support_names'])}",False)]
        for j,(text,value,over) in enumerate(vals_show):
            xx=x+[22,297,535][j]
            label(dr,(xx,649),text,17,False,MUTED)
            label(dr,(xx,685),value,27,True,AMBER if over else DARK)
        left=x+23;right=x+638;bottom=809
        maxplot=v.plot_scale
        dr.rectangle((left,719,right,bottom),fill="#f5f8fa")
        if r["actual_peak_push_n"]>0:dr.rectangle((left+(right-left)*.375,719,left+(right-left)*.675,bottom),fill="#f5e6ed")
        yy=lambda mm:bottom-86*min(mm,maxplot)/maxplot
        for px in range(left,right,13):dr.line((px,yy(10),min(px+7,right),yy(10)),fill="#aa6b28",width=2)
        label(dr,(right+9,yy(10)),"10 mm",15,True,"#9c5612")
        lo=int(max(0,k-1)); ids=np.linspace(0,k,max(2,int(k*r["dt"]*310))).astype(int)
        line=[(left+(right-left)*float(tr["time"][i])*.5,yy(v.ms[i])) for i in ids]
        dr.line(line,fill=TEAL if not failed else AMBER,width=4,joint="curve")
        a,b=line[-1]
        dr.line((a,719,a,bottom),fill="#81919e",width=1)
        dr.ellipse((a-4,b-4,a+4,b+4),fill=col)
        for txt,mul in [("0",0),("1",.5),("2 s",1)]:
            label(dr,(left+(right-left)*mul,821),txt,14,False,MUTED,"mm")
        label(dr,(right+9,733 if direct else 738 if yy(10)>762 else 784),"20 mm" if direct else "이동량",15,False,MUTED)
    label(dr,(41,870),"●  접촉 중" if direct else "◆  그리퍼 패드",18,True,BLUE if direct else "#b94910")
    label(dr,(224,870),"○  비접촉" if direct else "●  라운드팁",18,True,BLUE)
    label(dr,(390,870),"− −  10 mm 기준" if compare else "→  외력 방향" if direct else "◀  외력 작용 구간",18,True,"#902547")
    label(dr,(628,870),"색이 찬 기호는 접촉력이 0.1 N을 넘은 지점입니다. 가려진 점도 표시합니다.",18,False,MUTED)
    note="고정된 그리퍼 베이스  ·  구동식 팁  ·  자유 물체  ·  중력 9.81 m/s²  ·  자세 기준은 이동 10 mm, 회전 10°"
    if compare:note="초기 겹침을 제거한 동일 자세  ·  왼쪽은 물체 좌표계의 −z 하중, 오른쪽은 질량중심에 작용하는 중력  ·  허용 이동 10 mm, 회전 10°"
    if box:note="공유 CAD로 재구성한 자유 경첩 모델  ·  몸체와 뚜껑 각 1 kg 가정  ·  초기 겹침 제거  ·  손의 잡기 보조와 받침대 없음"
    if update:note="동일한 모델과 실물 중력  ·  오른쪽은 시연점 근처를 촘촘히 탐색하고 팁마다 합력 명령을 9.75 N으로 제한  ·  기준 10 mm, 10°"
    if direct:note="동일한 2,048개 표면점과 라운드팁 제어  ·  자세 기준 10 mm, 10°  ·  그래프는 20 mm에서 잘라 표시  ·  450 mm 초과 시 기록 종료"
    label(dr,(41,914),note,18,False,DARK)
    label(dr,(1560,914),f"{num} / {total}",19,True,MUTED,"rm")
    return img

def render(out,chapters,preview=False):
    path=Path(out)
    path.parent.mkdir(exist_ok=True,parents=True)
    proc=None
    if not preview:
        cmd=["ffmpeg","-nostdin","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
              "-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","16","-pix_fmt","yuv420p",
              "-threads","3","-movflags","+faststart",str(path.with_suffix(".tmp.mp4"))]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for j,(names,caption,title) in enumerate(chapters,1):
            vs=[View(OUT/name) for name in names]
            if all(v.r["mode"].startswith("condex/") for v in vs):
                for v in vs:v.plot_scale=20.
            if all(v.main=="top" for v in vs) and any(v.r.get("tip_norm_cap_n") is not None for v in vs):
                common=max(v.plot_scale for v in vs)
                for v in vs:v.plot_scale=common
            try:
                for sec,suffix in [(1.,"push"),(2.,"end")]:
                    pic=compose(vs,sec,j,len(chapters),caption,title)
                    pic.save(path.with_name(path.stem+f"-{j}-{suffix}.png"))
                print("render",j,names,flush=True)
                if preview:continue
                last=8*FPS
                if all(v.r["mode"].startswith("condex/") for v in vs):
                    last=min(last,int(np.ceil(max(v.r["time_s"] for v in vs)*4*FPS))+1)
                for i in range(last+1):
                    pic=compose(vs,i/(4*FPS),j,len(chapters),caption,title)
                    raw=pic.tobytes()
                    for _ in range(18 if i==0 else 44 if i==last else 1):proc.stdin.write(raw)
            finally:
                for v in vs:v.close()
    finally:
        if proc:proc.stdin.close();rc=proc.wait()
    if proc:
        if rc:raise RuntimeError("Could not encode movie")
        path.with_suffix(".tmp.mp4").replace(path)
        print(path,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--preview",action="store_true")
    p.add_argument("--kind",choices=["hold","load","box","clear","weight","condex","condex-clear"],default="hold")
    args=p.parse_args()
    chapters=[]
    for profile in ("GPPP","GPP"):
        names=[f"controls/{t}_{profile}_enriched_all" for t in ("leg4","top")]
        caption="261209  S1A2    /    K06    •    "+profile
        title=f"다리와 상판의 지지 시험     {len(profile)}그룹   ·   Robotiq 2F-85 + 라운드팁 {len(profile)-1}개"
        chapters.append((names,caption,title))
    if args.kind=="load":
        chapters=[([f"clear/top_{p}_pilot_0",f"clear/top_{p}_gravity_0"],
                   "261209  S1A2    /    K06    •    "+p,
                   f"상판에 가하는 하중에 따른 차이     {len(p)}그룹") for p in ["GPPP","GPP"]]
    if args.kind=="box":
        chapters=[(["s2/K05_GPPP","s2/K07_GPPP"],"261127  S2    /    GPPP",
                   "경첩 상자의 두 자세     4그룹   ·   Robotiq 2F-85 + 라운드팁 3개")]
    if args.kind=="clear":
        chapters=[([f"clear/leg4_{p}_gravity_5",f"clear/top_{p}_gravity_5"],
                    "261209  S1A2    /    K06    •    "+p,
                   f"초기 겹침을 제거한 뒤의 지지 시험     {len(p)}그룹") for p in ["GPPP","GPP"]]
    if args.kind=="weight":
        chapters=[([f"match/{k}_axis8_standard",f"tip_norm/{k}_9.75"],
                    "261209  S1A2    /    "+k+"    •    GPPP    /    AXIS8",
                    "상판 유지 시험     1.786 kg   ·   Robotiq 2F-85 + 라운드팁 3개") for k in ("K06","K04")]
    if args.kind=="condex":
        chapters=[([f"condex/fixed_free/{k}_{part}_{p}_{m}" for m in ("original","tro")],
                   "261209  S1A2    /    "+k+"    •    "+p,
                   f"첫 예측으로 물체 지지하기     라운드팁 {len(p)}개") for k,part,p in [
                       ("K06","leg4","PPP"),("K06","leg4","PPPP"),("K27","leg2","PPP"),("K06","top","PPP")]]
    if args.kind=="condex-clear":
        chapters=[([f"condex/clear_free/{k}_{part}_PPPP_{m}" for m in ("original","tro")],
                   "261209  S1A2    /    "+k+"    •    PPPP",
                   "팁 접근 검사 후 첫 예측     라운드팁 4개") for k,part in [
                       ("K06","leg4"),("K31","leg2"),("K08","leg4")]]
    render(OUT/(args.kind+"-comparison.mp4"),chapters,args.preview)

if __name__=="__main__":main()
