"""Static, reproducible Korean research figures. Run with /usr/bin/python3."""
from pathlib import Path
import math
import random
import cairo
import gi
gi.require_version("Pango","1.0")
gi.require_version("PangoCairo","1.0")
from gi.repository import Pango,PangoCairo

OUT=Path(__file__).resolve().parents[1]/"runs/hot3d_study/figures"
OUT.mkdir(exist_ok=True,parents=True)
ink="#122D41"
muted="#485F70"
line="#BBCBD4"
teal="#007968"
blue="#1855B1"
purple="#723D9E"
orange="#BD4C10"
light="#EEF4F7"
white="#FFFFFF"


def color(s):
    c.set_source_rgb(*(int(s[i:i+2],16)/255 for i in (1,3,5)))


def word(x,y,s,size=21,tone=ink,weight=400,anchor="mid",maxw=None):
    layout=PangoCairo.create_layout(c)
    font=Pango.FontDescription("Noto Sans CJK KR")
    font.set_absolute_size(size*Pango.SCALE)
    font.set_weight(Pango.Weight.BOLD if weight>=600 else Pango.Weight.NORMAL)
    layout.set_font_description(font)
    layout.set_text(s,-1)
    w,h=layout.get_pixel_size()
    if maxw and w>maxw:
        return word(x,y,s,size*maxw/w,tone,weight,anchor)
    c.move_to(x-(w/2 if anchor=="mid" else w if anchor=="end" else 0),y-h/2)
    color(tone)
    PangoCairo.show_layout(c,layout)
    c.new_path()


def finish(fill=None,stroke=None,width=2):
    if fill:
        color(fill)
        c.fill_preserve()
    if stroke:
        color(stroke)
        c.set_line_width(width)
        c.stroke()
    else:
        c.new_path()


def path(pts,tone=muted,w=2,fill=None,dashes=()):
    c.set_dash(dashes)
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    if fill:
        c.close_path()
    finish(fill,tone,w)
    c.set_dash([])


def box(x,y,w,h,fill,stroke=None,lw=1):
    c.rectangle(x,y,w,h)
    finish(fill,stroke,lw)


def dot(x,y,r,fill,edge=None,lw=1):
    c.new_path()
    c.arc(x,y,r,0,math.tau)
    finish(fill,edge,lw)


def arrow(points,tone=muted,w=2.4,dashes=(),head=10):
    path(points,tone,w,dashes=dashes)
    (a,b),(x,y)=points[-2:]
    phi=math.atan2(y-b,x-a)
    ends=[(x-head*math.cos(phi+p),y-head*math.sin(phi+p)) for p in (-.57,.57)]
    path([ends[0],(x,y),ends[1]],tone,w)


def cylinder(x,y,both=False,mask=False,stars=0):
    for t in (0,1):
        c.save()
        c.translate(x,y+(-39 if t else 39))
        c.scale(1,.32)
        c.arc(0,0,57,0,math.tau)
        c.restore()
        finish(white if t else "#DDEBF2",ink,1.8)
        if not t:
            box(x-57,y-39,114,78,"#E9F2F7")
            for j in (-57,57):
                path([(x+j,y-39),(x+j,y+39)],ink,1.8)
            for j in (-37,-14,14,37):
                path([(x+j,y-28),(x+j,y+49)],"#C1D4DE",1)
            for j in (-16,9,31):
                c.move_to(x-57,y+j)
                c.curve_to(x-40,y+20+j,x+40,y+20+j,x+57,y+j)
                finish(None,"#B1C6D2",1.1)
    for j in range(4):
        dot(x-47+j*23,y-40+(j%2)*5,1.9,line)
    if stars:
        pts=[(-50,-14),(13,-31),(47,21),(-22,35)]
        for j,(a,b) in enumerate(pts[:stars]):
            dot(x+a,y+b,10,blue,white,2)
            word(x+a,y+b-1,str(j+1),12,white,700)
        return
    rng=random.Random(6)
    for k,(a,b) in enumerate([(-43,-9),(-32,21),(-19,30)]+([(48,-10),(36,16),(28,-28)] if both else [])):
        for _ in range(14):
            dx,dy=rng.gauss(0,5),rng.gauss(0,5)
            if k==1 and mask:
                continue
            dot(x+a+dx,y+b+dy,2.8,teal if k<3 else orange)
    if mask:
        box(x-49,y+7,40,33,white)
        path([(x-49,y+7),(x-9,y+7),(x-9,y+40),(x-49,y+40),(x-49,y+7)],teal,2,dashes=[4,3])
        word(x-29,y+22,"?",21,teal,700)


def stack(x,y,tone=blue,sheets=3):
    c.save()
    c.translate(x-35,y-11+(sheets-2)*9)
    c.transform(cairo.Matrix(1,.22,-.52,.62,0,0))
    for i in range(sheets):
        box(-11,0,122,62,white,muted,1.6)
        for k in range(8):
            for j in range(4):
                box(-5+k*14,6+j*13,11,10,tone if (k+3*j+i)%5==0 else "#D1E1EA")
        c.translate(-13,-25)
    c.restore()


def network(x,y,tone=blue):
    layers=[[(x+i*38-57,y+(j-(n-1)/2)*23) for j in range(n)] for i,n in enumerate((4,5,5,3))]
    for a,b in zip(layers,layers[1:]):
        for j,p in enumerate(a):
            for k,q in enumerate(b):
                if abs(k-j)<=2:
                    path([p,q],line,1.3)
    for i,layer in enumerate(layers):
        for j,(a,b) in enumerate(layer):
            dot(a,b,6.6,tone if i%2==0 else white,tone,2)


def grouping(x,y):
    for k in range(3):
        for j in range(6):
            tone=[blue,teal,purple,orange][[[0,1,1,0,2,2],[0,0,1,2,1,2],[0,0,1,1,2,3]][k][j]]
            dot(x-55+j*19,y-30+30*k,7.2,tone)
        box(x+58,y-33+30*k,[42,28,15][k],6,blue)
    path([(x-69,y-46),(x-69,y-15)],ink,2)


def wrench(x,y):
    p=[(x-55,y-23),(x+12,y-39),(x+53,y-15),(x-14,y+1)]
    q=[(a,b+55) for a,b in p]
    for j in range(4):
        path([p[j],q[j]],muted,1.5)
    for pts in (p,q):
        path(pts+[pts[0]],muted,1.5)
        for a,b in pts:
            dot(a,b,4.2,blue)
    arrow([(x,y-58),(x,y+19)],orange,4)
    word(x+76,y+3,"ρ",30,blue,700)


def caption(x,y,title,detail,width=275):
    word(x,y,title,24,ink,700,maxw=width)
    word(x,y+36,detail,19,muted,maxw=width)


def stage(n,y,en,ko,status,tone):
    box(55,y-50,5,126,tone)
    word(78,y-42,n+"   "+en,20,tone,700,"left")
    word(78,y+2,ko,28,ink,700,"left")
    word(78,y+50,status,20,tone,700,"left")


def art(arctic_status="관절 물체 전이 완료"):
    box(0,0,1640,1150,white)
    word(55,54,"양손 접촉을 대표점 3개 또는 4개로 줄이는 학습 과정",40,ink,700,"left")
    word(1585,54,"별도 실험    /    HOT3D + ARCTIC",20,muted,700,"end")
    word(55,111,"HOT3D로 표면과 양손 접촉을 학습한 뒤 ARCTIC으로 관절 물체를 학습한다. 두 데이터셋을 합쳐 Robotiq 2F-85와 라운드팁의 조합을 학습한다.",22,muted,400,"left",1515)
    path([(55,149),(1585,149)],ink,2.6)
    stage("01",244,"PRE","사전학습","완료",teal)
    xs=[399,742,1088,1433]
    cylinder(xs[0],238)
    cylinder(xs[1],238,mask=True)
    network(xs[2],238,teal)
    stack(xs[3],238,teal)
    for a,b in zip(xs,xs[1:]):
        arrow([(a+104,238),(b-104,238)],teal)
    for x,(title,detail) in zip(xs,[
        ("한 손과 물체 하나","훈련 관측 31,508건"),
        ("접촉 부위 하나 가리기","나머지 접촉과 표면을 입력"),
        ("가린 영역 복원","표면 패치 128개의 분포 예측"),
        ("공통 인코더 저장","검증 손실이 가장 낮은 9에포크")]):
        caption(x,327,title,detail,326)
    box(0,439,1640,419,"#F1F6FD")
    arrow([(1433,387),(1433,414),(624,414),(624,485)],teal,2.4)
    box(923,394,210,39,white)
    word(1028,411,"가중치로 초기화",20,teal,700)
    stage("02",558,"MIDDLE","양손 학습","라운드팁 3개·4개",blue)
    xs=[352,624,893,1164,1449]
    cylinder(xs[0],553,True)
    network(xs[1],553)
    grouping(xs[2]-13,553)
    cylinder(xs[3],553,stars=4)
    wrench(xs[4]-12,553)
    for a,b in zip(xs,xs[1:]):
        arrow([(a+100,553),(b-100,553)],blue)
    for x,(title,detail) in zip(xs,[
        ("양손이 한 물체에 접촉","HOT3D 훈련 2,175건"),
        ("공통 인코더","접촉·물체·하중 특징 추출"),
        ("PRN  그룹 선택","최대 8개 분할 중 상위 2개"),
        ("CAN  대표점 예측","분할별 최대 4개 조합 생성"),
        ("물리 검증","최대 8개 조합에서 ρ 최대화")]):
        caption(x,645,title,detail,260)
    box(267,748,1297,82,white)
    word(78,725,"+ ARCTIC",19,blue,700,"left")
    word(78,756,arctic_status,18,blue,500,"left",175)
    word(78,803,"+ 2F-85 혼합 학습",19,blue,700,"left",185)
    box(267,748,5,82,purple)
    word(293,788,"훈련용 정답",21,purple,700,"left")
    word(567,788,"시연에서 여러 조합 생성",20,ink,500)
    arrow([(704,788),(751,788)],purple)
    word(906,788,"물리 계산으로 지지 여부와 ρ 산출",19,ink,500,maxw=280)
    arrow([(1065,788),(1110,788)],purple)
    word(1338,788,"유효 조합을 여러 개 유지해 PRN·CAN 학습",19,ink,500,maxw=390)
    arrow([(893,748),(893,709)],purple,2)
    arrow([(1164,748),(1164,709)],purple,2)
    word(1450,716,"선택적으로 평가기 사용",16,muted,500)
    arrow([(1165,852),(1165,905)],blue,2.3,[5,5])
    word(1142,879,"검증으로 선택한 모델",18,blue,700,"end")
    stage("03",949,"FINE","미세조정","미실시",muted)
    for x,(title,detail) in zip([416,805,1168,1459],[
        ("우리 시연 데이터","demo_share_261127  ·  261209"),
        ("접촉·물체 좌표 정렬","장면별 하중과 정답 준비"),
        ("양손 모델 미세조정","자체 시연으로 모델 갱신"),
        ("별도 시연 평가","실제 과제의 성능 확인")]):
        caption(x,930,title,detail,317)
    for a,b in [(570,651),(948,1008),(1308,1348)]:
        arrow([(a,946),(b,946)],muted,2.2,[6,5])
    path([(55,1047),(1585,1047)],line,1.7)
    word(55,1094,"ρ는 기준 하중에 더해 버틸 수 있는 힘 교란의 배율이다. 물체 좌표계 −z 방향 1 N을 기준으로 했다.",21,muted,400,"left")
    word(1585,1094,"검증 관측   HOT3D 218건   ·   ARCTIC 290건",19,blue,700,"end")


def export(name,w,h,draw,exts=("pdf","png","svg"),scale=1.75):
    global c
    for fmt in exts:
        target=str(OUT/f"{name}.{fmt}")
        if fmt=="png":
            surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,round(w*scale),round(h*scale))
        elif fmt=="svg":
            surface=cairo.SVGSurface(target,w,h)
        else:
            surface=cairo.PDFSurface(target,w,h)
        c=cairo.Context(surface)
        if fmt=="png":
            c.scale(scale,scale)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        draw()
        if fmt=="png":
            surface.write_to_png(target)
        surface.finish()

if __name__=="__main__":
    export("training-pipeline",1640,1150,art)
