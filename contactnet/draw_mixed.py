"""Publication-size schematics and measurements for the ARCTIC and 2F-85 experiments."""
import json
from pathlib import Path
from . import draw_pipeline as g
R=Path(__file__).resolve().parents[1]/"runs"
H=R/"hot3d_study"
A=R/"arctic_study"
G=R/"robotiq_study"

def laptop(x,y):
    lid=[(x-58,y+19),(x+40,y+41),(x+35,y-36),(x-63,y-57)]
    # Show the base extending towards the observer.
    base=[lid[0],lid[1],(x+5,y+62),(x-93,y+40)]
    g.path(base+[base[0]],g.ink,2,"#DCE7EF")
    for j in range(3):
        a=x-51-j*8
        b=y+27+j*5
        g.path([(a,b),(a+77,b+16)],g.muted,1.4)
    g.path(lid+[lid[0]],g.ink,2,"#C3DBEF")
    inset=[(x+(a-x)*.83,y-6+(b-y+6)*.82) for a,b in lid]
    g.path(inset+[inset[0]],g.muted,1.5,g.white)
    g.path(lid[:2],g.blue,4.)
    for a,b in lid[:2]:g.dot(a,b,5.5,g.blue)
    for j,(a,b) in enumerate([(28,-23),(26,-12),(-68,35),(-48,39)]):
        g.dot(x+a,y+b,5,g.orange if j<2 else g.teal,g.white,1)

def grip(x,y):
    # Two opposed pads close on one body. P contacts are separate tools.
    g.box(x-31,y-62,62,30,"#365972",g.ink,1.3)
    g.box(x-19,y-69,38,7,"#B6CBD7",g.ink,1.3)
    for side in (-1,1):
        def p(a,b):return x+side*a,y+b
        g.path([p(10,-33),p(48,-10),p(52,23)],g.ink,13)
        g.path([p(10,-33),p(48,-10),p(52,23)],"#9DB7CB",10)
        for a,b in [(10,-33),(48,-10)]:
            g.dot(*p(a,b),6,g.white,g.ink,2.2)
        g.box(x+side*46-7,y+5,14,37,g.orange,g.ink,1.2)
    g.box(x-38,y+14,76,50,"#DDEAF5",g.ink,1.6)
    for side in (-1,1):
        g.dot(x+side*38,y+29,5.5,g.orange,g.white,1.5)
        g.dot(x+side*18,y+64,6.8,g.blue,g.white,1.5)

def heading(t,tag,sub):
    g.box(0,0,1640,1090,g.white)
    g.word(55,54,t,38,g.ink,700,"left",1200)
    g.word(1585,54,tag,20,g.blue,700,"end",337)
    g.word(55,113,sub,22,g.muted,400,"left",1520)
    g.path([(55,150),(1585,150)],g.ink,2.5)

def flow():
    heading("라운드팁에서 그리퍼까지, 양손 모델의 전이 과정","MIDDLE   /   모델과 정답",
            "먼저 라운드팁으로 같은 물체를 지지하는 법을 학습한다. 이어 그리퍼 한 대를 포함한 조합을 따로 학습하고 힘 조건별로 평가한다.")
    xs=[209,602,1001,1403]
    for i,(func,x) in enumerate(zip((lambda x,y:g.cylinder(x,y,True),laptop,grip,lambda x,y:g.network(x,y,g.purple)),xs)):
        func(x,278)
        if i: g.arrow([(xs[i-1]+128,280),(x-126,280)],g.blue,2.8)
    for x,(t,d,hue) in zip(xs,[
        ("HOT3D 라운드팁","강체 관측 2,175건",g.blue),
        ("ARCTIC 전이","단일 링크 844건 + 두 링크 1,214건",g.teal),
        ("두 데이터셋 혼합","그리퍼를 배치할 수 있는 3,815건",g.orange),
        ("그룹과 대표점 예측","PRN은 그룹, CAN은 앵커를 선택",g.purple)]):
        g.word(x,395,t,25,hue,700)
        g.word(x,439,d,19,g.muted,400,"mid",367)
    g.path([(55,490),(1585,490)],g.line,1.8)
    g.word(55,535,"한 장면에서 유지하는 두 가지 장비 조합",26,g.ink,700,"left")
    g.word(826,535,"그리퍼 한 대는 실제로 두 지점에 닿는다",26,g.ink,700,"left")
    for i,labels in enumerate((["G","P","P"],["G","P","P","P"])):
        y=618+94*i
        for j,k in enumerate(labels):
            col=g.orange if j==0 else g.blue
            g.dot(89+66*j,y,24,col)
            g.word(89+66*j,y,k,22,g.white,700)
        g.word(363,y,f"그룹 {3+i}개   ·   접촉력 작용점 {4+i}개",22,g.ink,500,"left")
    g.path([(767,525),(767,764)],g.line,1.3)
    for j,(title,body) in enumerate([
        ("입력","접촉 부위, 표면점·법선, 관절과 하중, 유효한 그리퍼 자세"),
        ("출력","그룹별 접촉점과 법선, 양쪽 패드 위치, 개구 폭, 장착 자세"),
        ("힘 한도","라운드팁당 10 N, 패드 쌍 합계 80 N 또는 비교용 10 N"),
        ("배정","그리퍼 담당 그룹을 탐색하고 로봇 팔 배정은 이후에 수행")]):
        y=594+j*49
        g.word(827,y,title,20,g.muted,700,"left")
        g.word(953,y,body,20,g.ink,400,"left",619)
    g.box(0,795,1640,210,"#F1F6FD")
    for x,t,d in [(228,"훈련용 조합 생성","여러 분할과 접촉점을 함께 유지"),
                  (620,"고정점 물리 계산","평형과 마찰 조건에서 ρ 산출"),
                  (1018,"후보 평가기 학습","접촉점 조합의 지지 여부와 ρ 추정"),
                  (1412,"추론 후 물리 검증","선택한 최대 8개만 다시 계산")]:
        g.word(x,860,t,23,g.ink,700)
        g.word(x,915,d,19,g.muted,400,"mid",338)
    for x in [423,820,1217]:
        g.arrow([(x-32,860),(x+32,860)],g.purple)
    g.word(55,1045,"G는 Robotiq 2F-85, P는 라운드팁이다. 같은 모델에서 장비 조합별로 후보를 따로 유지한다. 그리퍼 힘은 시뮬레이션 가정이며 실측은 남아 있다.",20,g.muted,400,"left",1520)

if __name__=="__main__":
    g.export("mixed-pipeline",1640,1090,flow)
def results(path):
    return json.loads(path.read_text())

def transfer():
    heading("두 링크에 접촉할 때의 개선이 컸다","ARCTIC   /   라운드팁",
            "검증 참가자 s05의 34개 시퀀스에서 관측 290건을 골랐다. 한 링크에만 접촉한 장면과 두 링크에 동시에 접촉한 장면을 나눠 비교했다.")
    g.word(58,204,"같은 장면에서 최대 8개 조합을 검증한 평균 ρ",26,g.ink,700,"left")
    data=[results(A/n/"summary.json") for n in ("before","transfer_eval","ar_control")]
    keys=["base","base","sample128"]
    colors=["#66859C",g.teal,g.blue]
    labels=["전이 전","전이 후","전이 후 + 평가기와 128개 추가 후보"]
    for x,t,c in zip([812,992,1175],labels,colors):
        g.box(x,197,19,14,c)
        g.word(x+32,204,t,19,g.muted,500,"left",361)
    for j,(scene,label,count) in enumerate([("single_link","한 링크",126),("hinge","두 링크",164)]):
        x=65+j*785
        g.word(x,281,f"{label}    ·    {count}건",24,g.ink,700,"left")
        g.word(x+647,281,"지지율",19,g.muted)
        for a in range(6):
            xx=x+85+a*82
            g.path([(xx,325),(xx,688)],g.line,1.)
            g.word(xx,713,str(a),18,g.muted)
        for k,p in enumerate(("PPP","PPPP")):
            g.word(x,393+k*197,str(len(p))+"점",24,g.ink,700,"left")
            for h,(s,key,c) in enumerate(zip(data,keys,colors)):
                r=s["scenes"][scene][key][p]
                y=344+49*h+197*k
                width=82*r["beam"]
                g.box(x+85,y-11,width,22,c)
                g.word(x+96+width,y,f"{r['beam']:.3f}",19,c,700,"left")
                g.word(x+647,y,f"{r['support']*100:.1f}%",20,g.ink)
    g.path([(55,760),(1585,760)],g.line,1.5)
    g.word(61,819,"전이만 적용한 효과",24,g.ink,700,"left")
    g.word(855,819,"평가기와 추가 후보의 효과",24,g.ink,700,"left")
    for x,key,sub in [(61,"transfer","전체 평균의 95% 구간에는 0이 포함된다."),(855,"sample","평균 거리는 1.95 mm에서 3.89 mm로 늘었다.")]:
        z=results(A/f"comparisons/arctic_{key}.json")["results"]["all"]["metrics"]["beam"]
        g.word(x,888,f"Δρ  {z['delta']:+.3f}     [{z['ci95'][0]:+.3f}, {z['ci95'][1]:+.3f}]",29,g.teal if key=="transfer" else g.blue,700,"left")
        g.word(x,947,sub,21,g.muted,400,"left")
    g.path([(55,1004),(1585,1004)],g.line,1.5)
    g.word(55,1045,"대괄호는 같은 시퀀스의 모든 관측을 함께 뽑은 부트스트랩 10,000회의 95% 구간이다. 지지율은 기준 하중을 지지할 수 있는 조합이 있는 비율이다.",20,g.muted,400,"left",1518)

def validation():
    heading("후보 평가와 시연 거리로 본 그리퍼 조합의 성능","2F-85   /   검증",
            "그리퍼 한 대와 라운드팁 2개 또는 3개를 사용했다. 두 힘 조건에서 각 방법이 선택한 최대 8개 조합의 ρ를 구하고 모든 질의에 대해 평균했다.")
    order=[("mixed_eval","mixed","matched","기본 빔"),
           ("adaptive_eval","mixed","adapted_10","힘 조건 학습"),
           ("mixed_rank","local","low_local","시연 근처 우선"),
           ("mixed_step","local","low_local","근처에서 한 점 수정"),
           ("mixed_step","combined","low_combined","예측 ρ 우선")]
    cache={n:results(G/n/"summary.json")["stats"] for n,_,_,_ in order}
    for x,t in [(66,"후보 생성과 선택"),(373,"기본 80 N의 평균 ρ"),(907,"비교 10 N의 평균 ρ"),(1390,"그리퍼 거리"),(1537,"지지율")]:
        g.word(x,195,t,21,g.ink,700,"left" if x<1300 else "mid")
    for i,(data,tag) in enumerate([("hot3d","HOT3D     ·     436건"),("arctic","ARCTIC     ·     580건")]):
        y=248+i*360
        g.box(55,y-19,1530,42,g.light)
        g.word(67,y,tag,20,g.ink,700,"left")
        for j,(folder,regular,small,label) in enumerate(order):
            yy=y+64+j*59
            a,b=(cache[folder][data+"/all"][method]["combined"] for method in (regular,small))
            g.word(67,yy,label,22,g.ink,700 if j==3 else 400,"left")
            for x,s,v,col in [(373,27.9,a["beam"],g.blue),(907,66,b["beam"],g.teal)]:
                g.box(x,yy-11,v*s,22,col)
                g.word(x+11+v*s,yy,f"{v:.2f}",21,col,700,"left")
            g.word(1390,yy,f"{a['gdist']:.1f} mm",20,g.ink)
            g.word(1537,yy,f"{a['support']*100:.1f}%",20,g.ink)
    g.path([(55,955),(1585,955)],g.line,1.5)
    g.word(56,990,"오른쪽 두 열은 기본 힘 조건이다. 그리퍼 거리는 첫 패드에서 시연 부위까지의 거리다. 근처 우선 방식은 가능한 경우 각 그룹의 이탈을 10 mm로 제한한다.",20,g.muted,400,"left",1528)
    g.word(56,1039,"처음 두 행은 빔만 사용했다. 나머지 세 행은 기본 모델에 평가기와 추가 탐색을 적용했다. 그리퍼 자세가 없는 ARCTIC의 100건도 평균 ρ에 0으로 넣었다.",20,g.muted,400,"left",1528)
