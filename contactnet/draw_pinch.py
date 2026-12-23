"""Static scientific figure of a real prediction with the native 2F-85 mesh."""
import argparse
from pathlib import Path
import json
import numpy as np
from . import draw_pipeline as g
from .draw_contacts import View,LEFT,RIGHT,BLUE
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/robotiq_study/figures"


def orient(v):
    return np.asarray(v)[...,[2,1,0]]*np.array([1,-1,1])


def predicted(sc,method,name,profile,eye):
    with np.load(OUT/f"{name}-{method}-{profile}.npz",allow_pickle=False) as z:
        r=json.loads(str(z["record"]))
        if r["meta"]!=json.loads(str(sc["metadata"])):
            raise ValueError("Observation changed")
        s=r["out"][method]
        points=np.concatenate((s["gripper"]["pair_xyz_m"],s["tips_xyz_m"]))
        if len(points)!=len(profile)+1:
            raise ValueError("Unexpected fingertip count")
        verts=sc["vertices"]
        color=np.full(verts.shape,[188,205,217])
        color[int(sc["lid_start"]):]=[134,170,203]
        display=dict(vertices=np.concatenate((verts,orient(z["vertices"]))),
                     faces=np.concatenate((sc["faces"],z["faces"]+len(verts))),
                     vertex_colors=np.concatenate((color,z["colors"])),
                     surface=orient(points),contacts=np.empty((0,3)),slots=np.empty(0,int))
        view=View(display,eye,536,423)
        return view,s,r


def markers(view,x,y):
    center=np.array([x-view.w/2,y-view.h/2])
    coords=view.anchors[:,:2]+center
    for k,point in enumerate(coords[:2]):
        g.dot(*point,6.6,g.orange,g.white,1.8)
    p=coords[:2].mean(0)
    offset=45 if p[1]>y else -45
    close_tip=np.any(np.linalg.norm(coords[2:]-p,axis=1)<52)
    dest=p+[-26 if close_tip else 0,offset]
    for point in coords[:2]:
        g.path([point,dest],g.orange,2.)
    g.dot(*dest,14,g.orange,g.white,2)
    g.word(*dest,"G",17,g.white,700)
    points=coords[2:]
    for i,point in enumerate(points):
        group=np.flatnonzero((points[:,1]>y)==(point[1]>y))
        order=np.argsort(points[group,0])
        index=np.flatnonzero(group[order]==i)[0]
        dx=46*(index-(len(group)-1)/2)
        dy=50 if point[1]>y else -50
        end=point+np.array([dx,dy])
        if np.linalg.norm(end-dest)<40:
            end[0]=dest[0]+41
        g.path([point,end],g.white,4.)
        g.path([point,end],BLUE,2.)
        g.dot(*point,5.7,BLUE,g.white,1.5)
        g.dot(*end,13,BLUE,g.white,1.6)
        g.word(*end,str(i+1),16,g.white,700)


def draw(name,method,filename):
    f=ROOT/"runs/arctic_study/figures/scene-32.npz"
    with np.load(f) as z:
        sc=dict(z)
    meta=json.loads(str(sc["metadata"]))
    eye=(.64,.78,1.)
    hands=View(sc,eye,454,404,True)
    pred=[predicted(sc,method,name,p,eye) for p in ("GPP","GPPP")]
    def page():
        g.box(0,0,1700,966,g.white)
        g.word(52,55,"노트북을 잡는 양손 접촉을 그리퍼와 라운드팁으로 옮긴 결과",36,g.ink,700,"left",1180)
        g.word(1648,54,"ARCTIC   /   Robotiq 2F-85",21,g.blue,700,"end")
        g.word(52,114,f"{meta['sequence']}     ·     프레임 {meta['frame']}     ·     관절각 {np.rad2deg(meta['angle_rad']):.1f}°",21,g.muted,400,"left")
        for x,tone,t in [(821,LEFT,"왼손 접촉"),(989,RIGHT,"오른손 접촉"),(1183,g.orange,"G  두 손가락"),(1398,BLUE,"숫자  라운드팁")]:
            g.dot(x,115,5.7,tone)
            g.word(x+16,115,t,19,g.muted,500,"left")
        g.path([(52,156),(1648,156)],g.ink,2.5)
        for x in (521,1099):g.path([(x,186),(x,787)],g.line,1.4)
        g.word(275,213,"원본 시연",26,g.ink,700)
        hands.show(275,460)
        g.word(275,702,"본체를 잡고 화면을 지지",23,g.ink,700)
        g.word(275,752,"모든 접촉 위치를 겹쳐 표시",20,g.muted)
        for idx,(x,(view,s,row)) in enumerate(zip((810,1380),pred)):
            g.word(x,213,f"그리퍼 1개   +   라운드팁 {idx+2}개",26,g.ink,700)
            view.show(x,460)
            markers(view,x,460)
            status=f"ρ  {s['beam']:.3f}" if s["support"] else "하중 지지 실패"
            g.word(x,702,status,29,g.blue if s["support"] else g.orange,700)
            width=1000*s["gripper"]["width_at_contact_m"]
            g.word(x,752,f"개구 폭 {width:.1f} mm    ·    시연과 평균 거리 {s['dbest']:.2f} mm",20,g.muted)
        g.path([(52,810),(1648,810)],g.line,1.7)
        g.word(52,853,"그리퍼 하나를 두 손가락의 접촉력으로 계산했다. 두 손가락의 법선력 합은 최대 80 N, 라운드팁은 하나당 최대 10 N으로 설정했다.",21,g.muted,400,"left",1590)
        g.word(52,903,"같은 프레임에서 최대 8개 후보의 평형을 검사했다. 가려진 접촉점도 표시했다. 로봇 팔의 도달 가능성이나 실제 장비의 파지 성공은 확인하지 않았다.",20,g.muted,400,"left",1590)
    g.OUT=OUT
    g.export(filename,1700,966,page,("pdf","png"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",default="mixed_eval")
    p.add_argument("--method",default="mixed")
    p.add_argument("--output",default="laptop-robotiq")
    a=p.parse_args()
    draw(a.name,a.method,a.output)
