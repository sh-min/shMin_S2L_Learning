"""Static summary of measured HOT3D validation results. No retraining."""
import json
from pathlib import Path
import subprocess
from . import draw_pipeline as g

R=Path(__file__).resolve().parents[1]/"runs"
H=R/"hot3d_study"
A=R/"arctic_study"


def read(path):
    return [json.loads(x) for x in path.open()]


def get(row,key):
    return sum(d[key] for d in row["val"]["decoded"].values())/2


def chart():
    models=[
        ("pre_mix","초기 모델","가린 접촉 영역 복원 후 양손 학습"),
        ("relation_mix","접촉점 관계 추가","거리·법선·모멘트 입력"),
        ("mined_relation","훈련 조합 보강","물리 계산으로 채점한 후보 추가"),
        ("focused","학습 비중 조정","ρ가 높고 시연과 가까운 조합 강조"),
        ("closure","마지막 점의 힘 분배","앞서 고른 점에 따른 하중 분배 추정"),
        ("ahead","남은 그룹까지 고려","아직 고르지 않은 점의 위치도 추정"),
        ("prn_stats","그룹 선택에 물리 입력","분할별 근사 힘 분배 통계량"),
    ]
    results=[[d["metrics"] for d in read(H/k/"fit.jsonl")] for k,_,_ in models]
    sel=[max(ms,key=lambda m:m["score"]) for ms in results]
    g.box(0,0,1640,1090,g.white)
    g.word(55,53,"힘 분배를 고려한 뒤 외력에 대한 여유가 커졌다",39,g.ink,700,"left")
    g.word(1585,53,"HOT3D    /    양손 검증",21,g.blue,700,"end")
    g.word(55,110,"검증 관측 218건에 3점과 4점을 각각 적용했다. 추가 후보 생성이나 별도 평가기 없이 모델별로 최대 8개 조합을 확인했다.",22,g.muted,400,"left")
    g.path([(55,150),(1585,150)],g.ink,2.4)
    for x,s in ((68,"모델 변경"),(390,"최대 8개 중 최고 ρ의 평균"),(1183,"첫 후보 ρ"),(1330,"지지율"),(1508,"선택 에포크")):
        g.word(x,187,s,21,g.ink,700,"left" if x<1000 else "mid")
    g.box(49,535,1542,54,"#EAF3FD")
    for j in range(4):
        x=390+j*215
        g.path([(x,220),(x,594)],g.line,1)
        g.word(x,621,str(j),18,g.muted)
    for i,((_,name,_),s) in enumerate(zip(models,sel)):
        y=241+i*53.5
        v=s["score"]
        tone=g.blue if i>=4 else g.teal if i in (2,3) else "#63849A"
        g.word(68,y,name,23,g.ink,700 if i in (0,6) else 400,"left")
        g.box(390,y-13,215*v,26,tone)
        g.word(405+215*v,y,f"{v:.3f}",22,tone,700,"left")
        g.word(1183,y,"%.3f"%get(s,"top1_rho_all"),22,g.ink,500)
        g.word(1330,y,"%.1f%%"%(100*get(s,"beam_feasible_rate")),22,g.ink,500)
        g.word(1508,y,f"{results[i].index(s)+1} / 6",20,g.ink,500)
    g.path([(55,653),(1585,653)],g.line,1.5)
    g.word(60,702,"접촉점 수별 평균 ρ",25,g.ink,700,"left")
    g.word(850,702,"에포크에 따른 평균 ρ",25,g.ink,700,"left")
    for x in (387,1196):
        for i,(color,lab) in enumerate([("#63849A","초기 모델"),(g.blue,"그룹 선택에 물리 입력")]):
            xx=x+i*144
            g.box(xx,695,19,13,color)
            g.word(xx+28,701,lab,18,g.muted,500,"left")
    for j,(p,name) in enumerate([("PPP","3점"),("PPPP","4점")]):
        y=797+j*112
        g.word(60,y,name,23,g.ink,700,"left")
        for idx,col in [(0,"#63849A"),(-1,g.blue)]:
            v=sel[idx]["val"]["decoded"][p]["beam_rho_all"]
            yy=y+(-19 if not idx else 19)
            g.box(141,yy-10,135*v,20,col)
            g.word(152+135*v,yy,f"{v:.3f}",20,col,700,"left")
    def px(x):return 925+x*104
    def py(y):return 946-(y-1.4)*132
    for tick in [1.5,2.,2.5,2.75]:
        g.path([(911,py(tick)),(1470,py(tick))],g.line,1)
        g.word(885,py(tick),f"{tick:g}",18,g.muted)
    for i in range(6):
        g.word(px(i),970,str(i+1),18,g.muted)
    for idx,col in [(0,"#63849A"),(-1,g.blue)]:
        pts=[(px(j),py(m["score"])) for j,m in enumerate(results[idx])]
        g.path(pts,col,3.7)
        for x,y in pts:g.dot(x,y,5.3,col)
        g.word(1464,pts[-1][1],"%.3f"%results[idx][-1]["score"],20,col,700,"left")
    g.path([(55,1002),(1585,1002)],g.line,1.4)
    g.word(55,1042,"각 모델은 평균 ρ가 가장 높은 검증 에포크를 선택했다. 하중을 지지하지 못하면 ρ를 0으로 집계했다. 두 조건 모두 점당 법선력 한도는 10 N이다.",20,g.muted,400,"left",1525)


def report(files,dest):
    subprocess.run(["pdfunite",*[str(f) for f in files],str(dest)],check=True)


if __name__=="__main__":
    from .draw_mixed import flow,transfer,validation,G
    hf=H/"figures"
    g.export("training-pipeline",1640,1150,g.art)
    g.export("validation-hot3d",1640,1090,chart,("png","pdf"))
    g.export("mixed-pipeline",1640,1090,flow)
    g.export("validation-arctic",1640,1090,transfer,("png","pdf"))
    g.export("validation-robotiq",1640,1090,validation,("png","pdf"))
    report([hf/(name+".pdf") for name in ("training-pipeline","mixed-pipeline","validation-hot3d","contact-comparison","validation-arctic")]+
           [A/"figures/laptop-before.pdf",A/"figures/laptop-after.pdf",hf/"validation-robotiq.pdf",G/"figures/laptop-local.pdf"],hf/"training-overview.pdf")
