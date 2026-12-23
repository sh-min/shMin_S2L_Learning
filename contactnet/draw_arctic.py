"""Plot one ARCTIC validation frame with the actual link-specific predictions."""
from pathlib import Path
import argparse
import json
import numpy as np
from . import draw_pipeline as g
from .draw_contacts import View,legend

R=Path(__file__).resolve().parents[1]/"runs/arctic_study"


def render(index,method,title,target):
    with np.load(R/f"figures/scene-{index}.npz") as file:
        sc=dict(file)
    meta=json.loads(str(sc["metadata"]))
    rec=list(map(json.loads,(R/method/"metrics.jsonl").open()))[index:index+2]
    if not all(r["meta"]==meta for r in rec):
        raise ValueError("Example mismatch")
    view=(.64,.78,1.)
    scene=View(sc,view,500,404,True)
    obj=View(sc,view,470,404)
    def diagram():
        g.box(0,0,1680,924,g.white)
        g.word(54,54,"관절 물체의 두 링크에 나누어 배정한 접촉점",38,g.ink,700,"left")
        g.word(1620,56,"ARCTIC    /    "+title,20,g.blue,700,"end")
        degrees=np.rad2deg(meta["angle_rad"])
        g.word(54,116,f"{meta['sequence']}     ·     프레임 {meta['frame']}     ·     관절각 {degrees:.1f}°",22,g.muted,400,"left")
        legend(1062,117)
        g.path([(54,162),(1626,162)],g.ink,2.5)
        for i in (565,1101):
            g.path([(i,190),(i,771)],g.line,1.3)
        g.word(300,212,"양손 접촉 복원",26,g.ink,700)
        scene.show(300,438)
        g.word(300,688,"왼손은 본체, 오른손은 화면",24,g.ink,700)
        count=np.bincount(sc["links"])
        g.word(300,737,f"접촉 정점   본체 {count[0]}개   ·   화면 {count[1]}개",21,g.muted)
        for x,r in zip([830,1366],rec):
            m=len(r["profile"])
            result=r["out"]["base"]
            chosen=result["selected"][result["best"] or 0]
            num=sum(j<2048 for j in chosen["anchors"])
            g.word(x,212,f"{m}점 예측     /     본체 {num}개  +  화면 {m-num}개",24,g.ink,700)
            obj.show(x,438,chosen,leaders=True)
            feasible=chosen["rho"] is not None
            txt=f"ρ  {chosen['rho']:.3f}" if feasible else "하중 지지 실패"
            g.word(x,688,txt,28,g.blue if feasible else "#B33222",700)
            g.word(x,737,f"시연 영역과 평균 거리  {chosen['distance_mm']:.2f} mm",21,g.muted)
        g.path([(54,792),(1626,792)],g.line,1.5)
        g.word(54,830,"물체 전체의 힘·모멘트 균형과 경첩 축 방향 토크를 함께 검사했다. 하중 지지에 실패하면 첫 후보를 표시한다.",21,g.muted,400,"left")
        g.word(54,872,"실험 가정    /    두 링크의 표면 중심에 각각 0.5 N을 가하고, 힌지 마찰은 0으로 둔다. 양손 접촉은 메시 간 거리와 법선으로 추정한다.",20,g.muted,400,"left")
    g.OUT=R/"figures"
    g.export(target,1680,924,diagram,("pdf","png"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--method",default="before")
    p.add_argument("--title",default="HOT3D 가중치로 예측")
    p.add_argument("--target",default="laptop-before")
    p.add_argument("--index",type=int,default=32)
    args=p.parse_args()
    render(args.index,args.method,args.title,args.target)
