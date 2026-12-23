"""Render object and hand surfaces, projected contacts, and actual predicted anchors."""
import json
import math
import numpy as np
import cairo
from . import draw_pipeline as g

LEFT="#007D72"
RIGHT="#C65612"
BLUE="#1548AA"


def frame(eye,up=(0,1,0)):
    unit=lambda x:x/np.linalg.norm(x)
    w=unit(np.array(eye,float))
    u=unit(np.cross(up,w))
    return np.stack((u,np.cross(u,w),w),axis=1)


def geometry(sc,eye,width,height,include_hands):
    v=[sc["vertices"]]
    f=[sc["faces"]]
    colors=[(175,196,210)]
    if include_hands:
        for j in range(2):
            tri=sc["hand_faces"]
            f.append((tri[j] if tri.ndim==3 else tri)+(len(v[0])+j*len(sc["hands"][j])))
            v.append(sc["hands"][j])
        colors.extend([(49,161,150),(226,146,85)])
    vertices=np.concatenate(v)
    triangles=np.concatenate(f)
    cam=frame(eye)
    centered=vertices@cam
    origin=(centered.min(0)+centered.max(0))*.5
    scale=.91*min(width/np.ptp(centered[:,0]),height/np.ptp(centered[:,1]))
    def project(points):
        return (points @ cam - origin)*scale+[width/2,height/2,0]
    pts=project(vertices)
    cols=np.concatenate([np.repeat([co],len(s),0) for co,s in zip(colors,v)])
    if "vertex_colors" in sc:
        cols[:len(v[0])]=sc["vertex_colors"]
    if "lid_start" in sc:
        cols[int(sc["lid_start"]):len(v[0])]=[138,165,201]
    edges=pts[triangles]
    norm=np.cross(edges[:,1]-edges[:,0],edges[:,2]-edges[:,0])
    mean=np.zeros_like(pts)
    for j in range(3):
        np.add.at(mean,triangles[:,j],norm)
    mean/=np.maximum(np.linalg.norm(mean,axis=-1,keepdims=True),1.e-12)
    mean*=np.where(mean[:,2:3]<0,-1.,1.)
    key=np.array([-.46,-.69,.55])
    lighting=.72+.35*(mean@key).clip(0)+.09*mean[:,2]
    specular=18*(mean @ np.array([-.24,-.36,.90])).clip(0)**14
    rgb=np.minimum(252,cols*lighting[:,None]+specular[:,None])
    return pts,triangles,rgb,project


def rasterize(pts,triangles,rgb,w,h):
    """Orthographic triangle z-buffer with smooth vertex lighting."""
    rgba=np.zeros((w*h,4),np.uint8)
    depths=np.full(w*h,-np.inf)
    for start in range(0,len(triangles),1900):
        tr=triangles[start:start+1900]
        p=pts[tr]
        lo=np.floor(p[:,:,:2].min(1)).astype(int)
        size=np.ceil(p[:,:,:2].max(1)).astype(int)-lo+1
        area=np.prod(size,1)
        t=np.repeat(np.arange(len(tr)),area)
        u=np.arange(len(t))-np.repeat(np.cumsum(area)-area,area)
        sx=lo[t,0]+u%size[t,0]
        sy=lo[t,1]+u//size[t,0]
        e=p[:,1]-p[:,0]
        d=p[:,2]-p[:,0]
        denom=e[:,0]*d[:,1]-e[:,1]*d[:,0]
        ax=sx-p[t,0,0]
        ay=sy-p[t,0,1]
        with np.errstate(divide="ignore",invalid="ignore"):
            a=(ax*d[t,1]-ay*d[t,0])/denom[t]
            b=(ay*e[t,0]-ax*e[t,1])/denom[t]
            valid=(a>=0)&(b>=0)&(a+b<=1)&(sx>=0)&(sy>=0)&(sx<w)&(sy<h)
        t,a,b=t[valid],a[valid],b[valid]
        px=(sx[valid]+w*sy[valid])
        dep=p[t,0,2]+a*e[t,2]+b*d[t,2]
        np.maximum.at(depths,px,dep)
        sel=dep==depths[px]
        k=tr[t[sel]]
        col=rgb[k[:,0]]*(1-a[sel,None]-b[sel,None])+rgb[k[:,1]]*a[sel,None]+rgb[k[:,2]]*b[sel,None]
        rgba[px[sel],:3]=col[:,::-1]
        rgba[px[sel],3]=255
    return rgba.reshape(h,w,4),depths.reshape(h,w)


class View:
    def __init__(self,sc,eye,w,h,hands=False,scale=2):
        self.w,self.h,self.ratio=w,h,scale
        points,tr,col,project=geometry(sc,eye,w*scale,h*scale,hands)
        raw,self.depth=rasterize(points,tr,col,w*scale,h*scale)
        self.image=cairo.ImageSurface.create_for_data(raw,cairo.FORMAT_ARGB32,w*scale,h*scale)
        self.centers=project(sc["contacts"])/scale
        self.sides=sc["slots"]//6
        self.anchors=project(sc["surface"])/scale
        self.px_per_mm=np.linalg.norm(project(np.array([.001,0,0]))-project(np.zeros(3)))/scale

    def show(self,cx,cy,proposal=None,leaders=False):
        c=g.c
        c.save()
        c.translate(cx-self.w/2,cy-self.h/2)
        c.save()
        c.scale(1/self.ratio,1/self.ratio)
        c.set_source_surface(self.image,0,0)
        c.paint()
        c.restore()
        for (x,y,z),s in zip(self.centers,self.sides):
            g.dot(x,y,4.3,LEFT if s==0 else RIGHT,g.white,1.1)
        if proposal:
            coords=self.anchors[proposal["anchors"]]
            for j,(x,y,z) in enumerate(coords,1):
                d=self.depth[int(round(y*self.ratio)),int(round(x*self.ratio))]/self.ratio
                hidden=z<d-1.5*self.px_per_mm
                if leaders:
                    cluster=np.flatnonzero((coords[:,1]<self.h/2)==(y<self.h/2))
                    order=np.argsort(coords[cluster,0])
                    index=int(np.flatnonzero(cluster[order]==j-1)[0])
                    dx=48*(index-(len(order)-1)/2)
                    dy=52 if y>self.h/2 else -52
                    g.path([(x,y),(x+dx,y+dy)],g.white,4.)
                    g.path([(x,y),(x+dx,y+dy)],BLUE,1.8)
                    g.dot(x,y,5.,BLUE,g.white,1.5)
                    x+=dx
                    y+=dy
                g.dot(x,y,12.7,g.white)
                if hidden:
                    c.set_dash([3,2])
                    g.dot(x,y,10.8,g.white,BLUE,2.6)
                    c.set_dash([])
                else:
                    g.dot(x,y,10.8,BLUE)
                g.word(x,y-1,str(j),14,BLUE if hidden else g.white,700)
        c.restore()


def legend(x,y):
    g.dot(x,y,6,LEFT)
    g.word(x+16,y,"왼손 접촉",19,g.ink,500,"left")
    g.dot(x+125,y,6,RIGHT)
    g.word(x+141,y,"오른손 접촉",19,g.ink,500,"left")
    g.dot(x+277,y,11,BLUE)
    g.word(x+277,y-1,"1",14,g.white,700)
    g.word(x+298,y,"대표점",19,g.ink,500,"left")
    g.c.set_dash([3,2])
    g.dot(x+393,y,10,g.white,BLUE,2.5)
    g.c.set_dash([])
    g.word(x+393,y-1,"2",14,BLUE,700)
    g.word(x+413,y,"가려진 대표점",19,g.ink,500,"left")


def load(scene,eye,hand_eye):
    with np.load(g.OUT/f"scene-{scene}.npz") as data:
        d=dict(data)
    return json.loads(str(d["metadata"])),json.loads(str(d["results"])),View(d,eye,290,279),View(d,hand_eye,388,282,True)


def compare(scenes):
    g.box(0,0,1740,1110,g.white)
    g.word(48,49,"실제 양손 접촉에서 고른 대표점",39,g.ink,700,"left")
    legend(1122,51)
    g.word(48,103,"HOT3D 검증 예시  /  각 조건에서 최대 8개 조합을 물리 계산으로 확인했다. ρ가 클수록 견딜 수 있는 외력의 범위가 넓다.",21,g.muted,400,"left")
    g.path([(48,139),(1692,139)],g.ink,2)
    cols=[601,903,1220,1532]
    g.word(245,178,"시연에서 복원한 양손",23,g.ink,700)
    for x,txt in zip(cols,["초기  ·  3점","개선  ·  3점","초기  ·  4점","개선  ·  4점"]):
        g.word(x,178,txt,24,g.blue if "개선" in txt else g.ink,700)
    g.path([(48,207),(1692,207)],g.line,1.3)
    for k,(meta,results,obj,hands) in enumerate(scenes):
        y=207+394*k
        g.box(762,y+2,282,389,"#F2F7FD")
        g.box(1391,y+2,295,389,"#F2F7FD")
        g.path([(450,y+15),(450,y+373)],g.line,1)
        g.path([(1061,y+15),(1061,y+373)],g.line,1)
        hands.show(245,y+157)
        label="머그컵" if k==0 else "보온병"
        clip=meta["clip"].split("-")[-1].split(".")[0]
        g.word(245,y+316,label+("  ·  개선 사례" if k==0 else "  ·  성능 하락 사례"),24,g.ink,700)
        g.word(245,y+354,f"클립 {clip}    프레임 {meta['frame']}",19,g.muted)
        for x,j in zip(cols,[0,2,1,3]):
            p=results[j]
            obj.show(x,y+151,p)
            good=p["rho"] is not None
            number=f"ρ  {p['rho']:.3f}" if good else "하중 지지 실패"
            g.word(x,y+316,number,25,g.ink if good else "#BB3621",700)
            g.word(x,y+354,f"평균 거리  {p['distance_mm']:.2f} mm",19,g.muted)
        g.path([(48,y+394),(1692,y+394)],g.line,1.2)
    g.word(48,1034,"시연 접촉은 양손과 물체의 기하로 추정했다. 점선 원은 물체에 가려지는 대표점이다. 하중 지지 실패 시 1순위 조합을 표시했다.",19,g.muted,400,"left")
    g.word(48,1071,"평균 거리는 각 대표점에서 담당 그룹의 가장 가까운 시연 접촉까지 잰 값이다. 두 장면은 변화 양상을 보여주기 위해 골랐다.",19,g.muted,400,"left")
    g.word(1692,1054,"pre_mix   →   ahead",19,g.blue,700,"end")


if __name__=="__main__":
    scenes=[load(338,(-.32,.6,1.),(.3,.8,1.)),load(302,(.72,.28,1.),(.86,.34,1.))]
    g.export("contact-comparison",1740,1110,lambda:compare(scenes),("png","pdf"))
