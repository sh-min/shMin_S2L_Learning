"""Make a local WebGL viewer for the saved MuJoCo states without a server."""
import base64,html,json,gzip,subprocess,os
from pathlib import Path
import numpy as np
import mujoco as mj
from .mj_replay import load
from .mj_scene import OUT,grip_geometry,events
from .common import shape,ROOT,save_json,digest
from .webdata import vertices,NODE,CT,SOURCE

def pairs(compare=False):
    if compare:
        def paired(stem,title,info,right="tro",left="original",name="free",surface="fixed"):
            key="condex/"+surface+"_"+name+"/"+stem+"_"
            return [title,"ConDexScale 원본",key+left,"개선 파이프라인"+(" · 원본 배정" if right=="tro_net2" else ""),key+right,info]
        return [
         paired("K06_leg4_PPP","K06　다리 · 팁 3개","외력은 0.75초부터 커집니다. 왼쪽은 0.83초에 자세 한계를 넘어가고, 오른쪽의 최대 이동은 2.24 mm입니다. 양쪽의 제어와 외력은 같습니다."),
         paired("K06_leg4_PPPP","K06　다리 · 팁 4개","왼쪽은 이동 10 mm 이내에 머물지만 회전이 26°를 넘습니다. 오른쪽은 최대 1.54° 회전합니다."),
         paired("K27_leg2_PPP","K27　다리 · 원본만 통과","원본만 통과한 두 조건 중 하나입니다. 오른쪽은 외력을 받은 뒤 물체가 회전하면서 팁과 떨어집니다."),
         paired("K29_leg2_PPP","K29　다리 · 원본만 통과","원본만 통과한 나머지 한 조건입니다. 시연과의 거리만으로는 물체가 외력에 버틸지 판단하기 어렵습니다."),
         paired("K07_leg4_PPP","K07　다리 · 양쪽 통과","두 모델이 모두 유지에 성공한 조건입니다. 물체의 반응과 각 접촉점에 가해지는 힘을 확인할 수 있습니다."),
         paired("K06_top_PPP","K06　상판 · 팁 3개","상판 질량은 1.786 kg입니다. 양쪽 모두 측면 외력을 가하기 전에 중력만으로 자세 기준을 넘습니다."),
         paired("K06_top_PPPP","K06　상판 · 팁 4개","팁을 한 개 더 배정해도 상판을 지지하지 못합니다. 이 시험에서 상판은 옆 부품의 지지 없이 자유롭게 움직입니다."),
         paired("K06_leg4_PPP","K06　다리 · 원본 배정 고정","양쪽에 동일한 ConDexScale Net1의 손 영역 배정과 그룹 순서를 사용했습니다. 각 네트워크의 첫 대표점 예측을 비교합니다.",right="tro_net2"),
         paired("K06_leg4_PPP","K06　다리 · ρ 재선택","같은 수의 후보에서 정적 외력 여유가 가장 큰 후보를 선택했습니다. 네트워크의 첫 예측과 별도 조건입니다.",right="tro_lp",left="original_lp"),
         paired("K06_leg4_GPP","K06　다리 · 2F-85 변환과 팁 2개","두 모델의 예측 중 한 지점을 같은 규칙으로 Robotiq 2F-85로 바꿨습니다. 원본에 그리퍼 출력이 없어 별도로 비교한 조건입니다.",name="gripper"),
         paired("K06_leg4_GPPP","K06　다리 · 2F-85 변환과 팁 3개","양쪽 모두 통과합니다. 그리퍼 첫 패드와 팁 기준으로 시연과의 최대 거리는 왼쪽 27.61 mm, 오른쪽 3.07 mm입니다.",name="gripper"),
         paired("K06_top_GPPP","K06　상판 · 2F-85 변환과 팁 3개","같은 그리퍼 변환을 적용한 조건입니다. 1.786 kg의 상판을 중력 아래 지지하기 어렵습니다.",name="gripper"),
         paired("K06_leg4_PPPP","접근 검사　K06 · 현재 모델만 통과","반경 3 mm 팁이 접근하기 어려운 표면점을 교체했습니다. 양쪽 모두 팁 4개를 배정합니다. 왼쪽은 회전하며 떨어집니다.",surface="clear"),
         paired("K31_leg2_PPPP","접근 검사　K31 · 원본만 통과","기본 표면에서 왼쪽이 선택했던 이음새 쪽 표본을 제외했습니다. 두 모델 모두 시연과의 최대 거리가 10 mm 이내입니다. 오른쪽은 횡력을 버티지 못합니다.",surface="clear"),
         paired("K08_leg4_PPPP","접근 검사　K08 · 양쪽 통과","접근 검사 후 두 모델 모두 통과한 예시입니다. 왼쪽은 기본 표면에서 처음에 겹쳤던 다리 이음새 안쪽의 점을 피할 수 있게 됐습니다.",surface="clear"),
         paired("K06_leg4_PPP","접근 검사　K06 · 팁 3개","팁 접근 검사 후 양쪽 모두 버티지 못했습니다. 기본 표면에서 같은 K06의 3개 팁을 쓴 결과와 비교할 수 있습니다.",surface="clear"),
        ]
    leg="clear/leg4_GPP_gravity_5"
    leg4="clear/leg4_GPPP_gravity_5"
    top="sockets_clear/top_GPP_gravity_5"
    top4="sockets_clear/top_GPPP_gravity_5"
    g="start/leg4_GPP_gripper"
    rows=[
      ["K06　상판 · 기존과 하중 반영","기존 예측　G + 3P","match/K06_axis8_standard","하중 반영　G + 3P","tip_norm/K06_9.75","같은 네트워크로 상판을 잡습니다. 오른쪽은 실물 하중을 입력하고 시연점 주변을 촘촘히 탐색한 뒤 각 팁의 합력 명령을 9.75 N으로 제한했습니다. 시연 영역과 대표점의 최대 거리는 9.14 mm입니다."],
      ["K04　상판 · 기존과 하중 반영","기존 예측　G + 3P","match/K04_axis8_standard","하중 반영　G + 3P","tip_norm/K04_9.75","양쪽 모두 같은 무게와 외력입니다. 오른쪽은 실제 중력과 무게중심을 반영해 시연 부근에서 후보를 다시 골랐습니다. 대표점의 최대 거리는 7.38 mm입니다."],
      ["K06　상판 · 같은 지점과 다른 제어","각 축 상한만 적용","tip_cap/K06_10","합력 명령 9.75 N 제한","tip_norm/K06_9.75","대표점과 그리퍼 자세는 같습니다. 왼쪽에서 팁의 순간 수직력이 10.41 N까지 올라가고 오른쪽은 9.83 N 이내입니다. 초반 0.1초 부근을 비교해 보세요."],
      ["K06　상판 · 제어를 맞춘 비교","기존 후보　G + 3P","match/K06_axis8","하중 반영 후보　G + 3P","tip_norm/K06_9.75","양쪽 모두 팁당 합력 명령을 9.75 N으로 제한했습니다. 기존 위치에서 힘만 줄이면 왼쪽처럼 상판을 놓칩니다. 시연점은 각 물체를 따라갑니다."],
      ["K06　다리와 상판 · 4그룹","다리 4　G + 3P",leg4,"상판　G + 3P",top4,"같은 시연에서 두 부품을 각각 자유물체로 시험했습니다. 질량은 다리 83 g, 소켓을 포함한 상판 1.786 kg입니다."],
      ["K14　상판 · 지지 위치 비교","기본 예측　G + 2P","mass_input/K14_enriched","하중 반영 · 거리 자유　G + 2P","mass_input/K14_x1_top_axis8_combined","오른쪽은 회전축 특징을 쓴 모델로 실물 중량을 반영하고 거리 제한을 풀었습니다. 그리퍼가 시연 영역에서 426 mm 벗어난 결과입니다. 시연점을 켜서 위치를 비교할 수 있습니다."],
      ["K05　상판 · 근거리 후보","기본 예측　G + 3P","mass_input/K05_enriched","하중 반영 · 근거리 우선　G + 3P","mass_input/K05_x1_top_axis8_local","오른쪽은 회전축 특징과 실물 중량을 반영한 모델입니다. 가장 먼 대표점이 시연 영역에서 22 mm 떨어졌고, 물체 이동은 10 mm를 조금 넘었습니다."],
      ["K06　다리와 상판 · 3그룹","다리 4　G + 2P",leg,"상판　G + 2P",top,"3그룹에서 G는 물체 양쪽에 닿는 패드 두 개를 함께 가리킵니다. 실제 힘을 읽는 지점은 모두 네 곳입니다."],
      ["K06　다리 · 팁의 역할","그리퍼 단독",g,"그리퍼 + 팁 2개",leg,"같은 그리퍼 자세에서 시작합니다. 0.1초 안에 물체가 얼마나 내려가는지 확인하세요."],
      ["K06　다리 · 초기 간격","이미 닿은 그리퍼","controls/leg4_GPP_enriched_gripper","초기 겹침을 없앤 그리퍼",g,"왼쪽은 패드가 약 0.074 mm 겹칩니다. 오른쪽은 시작 폭을 0.50 mm 넓혔습니다. 최종 접촉과 전체 기간의 최대 이동량을 구분합니다."],
      ["K06　다리 · 3그룹과 4그룹","그리퍼 + 팁 2개",leg,"그리퍼 + 팁 3개",leg4,"두 경우 모두 처음에 패드가 물체와 겹치지 않도록 열었습니다. 팁이 먼저 닿고 그리퍼가 닫힙니다."],
      ["K06　다리 · 라운드팁만","팁 3개","start/leg4_PPP","팁 4개","start/leg4_PPPP","시연점 근처를 우선한 라운드팁 전용 모델입니다. 자세 판정은 질량중심 이동과 회전을 모두 봅니다."],
      ["K06　상판 · 3그룹과 4그룹","그리퍼 + 팁 2개",top,"그리퍼 + 팁 3개",top4,"상판은 중력만 작용하는 초기부터 움직입니다. 힘이 측정되어도 물체가 제자리에 머문다는 보장은 없습니다."],
      ["K06　상판 · 하중 바꾸기","기준 하중 1 N","sockets_clear/top_GPPP_pilot_0","실물 중량 17.52 N","sockets_clear/top_GPPP_gravity_0","왼쪽은 무중력에서 표면 좌표계 원점에 물체 −Z 방향으로 1 N을 가합니다. 오른쪽은 전체 장면에 중력을 켭니다. 양측 모두 횡력이 없습니다."],
      ["K07　상판 · 같은 후보 재선택","기준 하중으로 선택","sockets_reselect/K07_enriched","실물 중량으로 선택","sockets_reselect/K07_gravity_enriched","양쪽 모두 실물 중력에서 시험했습니다. 오른쪽은 후보를 추가하지 않고 실제 질량과 무게중심으로 순위만 다시 계산했습니다."],
      ["S2　경첩 상자 · 4그룹","K05　상자","s2/K05_GPPP","K07　상자","s2/K07_GPPP","CRISP 시연의 형상과 경첩을 MuJoCo로 옮겼습니다. 몸통과 뚜껑을 각 1 kg으로 두고 두 부품 중 큰 이동과 회전을 표시합니다."],
      ["K06　다리 · 자유낙하 대조","지지 없음","start/leg4_GPP_none","그리퍼 + 팁 2개",leg,"지지가 없는 쪽은 이동이 450 mm를 넘으면 계산을 중단합니다. 그래프는 실제 계산한 시간까지만 표시합니다."],
    ]
    return rows

def relative_pose(body):
    return np.column_stack([body.xmat.reshape(3,3),body.xpos])

def scene(path):
    r,m,d,ids,z=load(path)
    body=r["bodies"][0]
    main=shape(body)
    session=r["id"].split("_K")[0]
    ev=events(session)[r["id"].rsplit("_",1)[0]]
    objects=[shape(b) for b in r["bodies"]]
    ids_visual=[int(i) for i in np.flatnonzero((m.geom_group==2)&(m.geom_dataid>=0))]
    models=objects+["grip_"+m.mesh(m.geom_dataid[i]).name for i in ids_visual]
    sockets=[]
    if body=="top":
        W=ev["world_from_mesh"]
        rel=np.linalg.inv(np.array(W["top"]))
        for i in range(1,5):
            T=rel@W["sock"+str(i)]
            sockets.append(T[:3,:].round(7).ravel().tolist())
    names=(["G₁","G₂"] if r["gripper_part"] else [])+r["tips"]
    n=len(z["time"])
    sample=np.unique(np.r_[np.arange(0,n,round(.005/r["dt"])),n-1])
    human=[[r["bodies"].index(t["name"]),np.asarray(t["surface_mesh_m"]).reshape(-1,3).round(7).tolist()] for t in ev["targets"] if t["name"] in r["bodies"] and t["n"]]
    def quantize(v,s=1.e6):
        return np.rint(np.asarray(v)*s).astype(int).ravel().tolist()
    frames=[]
    for j in sample:
        d.qpos[:]=z["qpos"][j]
        d.qvel[:]=z["qvel"][j]
        d.ctrl[:]=z["ctrl"][j]
        mj.mj_forward(m,d)
        np.testing.assert_allclose(d.xipos[ids],z["com"][j],atol=1.e-8,rtol=0)
        pose=[relative_pose(d.body(i)) for i in ids]+[relative_pose(d.geom(i)) for i in ids_visual]
        tips=[relative_pose(d.body(name)) for name in r["tips"]]
        points=[]
        if r["gripper_part"]:
            g=grip_geometry(m,d)
            points=[x+.010*d.geom_xmat[ix[0]].reshape(3,3)[:,2] for x,ix in zip(g["points"],g["pad_geoms"])]
        points.extend(d.body(tip).xpos for tip in r["tips"])
        frames.append([round(1000*z["time"][j],3),round(float(z["mm"][j].max()),4),
            round(float(z["deg"][j].max()),4),round(float(z["push_n"][j]),4),
            z["force"][j].round(4).tolist(),quantize(pose+tips),quantize(points),quantize(z["com"][j,0])])
    n_g=2 if r["gripper_part"] else 0
    peak=r["peak_normal_force_n"]
    screen=max(peak[n_g:],default=0)<=10 and max(peak[:n_g],default=0)<=60 and sum(peak[:n_g])<=80
    return dict(id=r["id"],model=r["mode"],main=main,models=models,sockets=sockets,tipCount=len(r["tips"]),human=human,
        names=names,frames=frames,peak=peak,drive=r["command_push_n"],rot=r["max_deg"],dist=r["max_mm"],
        fraction=r["all_contacts_fraction"],end=r["last_all_contacts_fraction"],stop=r["stop"],limit=r["first_limit_s"],
        pose=r["pose_hold"],passed=r["pass_full"],screen=screen,clear=r["initial_penetration_mm"]<.01,
        unexpected=bool(r["unexpected"] or r["interference"]),stage=r["stage"],near=r["near"],
        trace=r["trace_sha256"],mass=r["mass_kg"],load=r["nominal_load"],rho=r["rho"],tipNorm=r.get("tip_norm_cap_n"))

def pack(compare=False):
    comparisons=pairs(compare)
    scenes={}
    shapes=set()
    for pair in comparisons:
        for source in [pair[2],pair[4]]:
            if source in scenes:continue
            cloud=scene(OUT/source)
            scenes[source]=cloud
            shapes.update(cloud["models"])
            if cloud["sockets"]:shapes.add("socket")
            print(source,len(cloud["frames"]),cloud["passed"],flush=True)
    geo={s:vertices(s) for s in sorted(shapes)}
    return dict(pairs=comparisons,scenes=scenes,geo=geo,compare=compare)

def render(compare=False):
    d=pack(compare)
    src=(OUT.parent/"condex" if compare else OUT)/"mujoco-viewer.html"
    data=base64.b64encode(gzip.compress(json.dumps(d,separators=(",",":"),allow_nan=False).encode(),6,mtime=0)).decode()
    code=subprocess.check_output(["node","-e",
        "process.stdout.write(require('esbuild').buildSync({entryPoints:['demo_transfer/mj_viewer.js'],bundle:true,minify:true,format:'iife',write:false,nodePaths:[process.env.NODE_PATH]}).outputFiles[0].text)"],
        cwd=ROOT,env={**os.environ,"NODE_PATH":str(NODE)}).decode()
    license="\n\n".join(html.escape(x.read_text()) for x in (NODE/"three/LICENSE",CT/".cache/robotiq_2f85/LICENSE"))
    code=code.replace("</script","<\\/script")
    text=(SOURCE/"mj_viewer.html").read_text().replace("@@DATA@@",data).replace("@@CODE@@",code).replace("@@CREDITS@@",license)
    if compare:
        text=text.replace("예측한 접촉점으로 버티는지 보기","ConDexScale 원본과 개선 파이프라인").replace("외력 시험　 /　 MUJOCO　 •　 1∶1","MUJOCO　 /　 261209 S1A2　 •　 1∶1")
    src.with_suffix(".tmp").write_text(text)
    src.with_suffix(".tmp").replace(src)
    save_json(src.parent/"viewer-sources.json",dict(sha256=digest(src),scenes={s:meta["trace"] for s,meta in d["scenes"].items()}))
    print(src,len(text),flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--compare",action="store_true")
    render(**vars(p.parse_args()))
