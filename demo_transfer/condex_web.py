"""Pair frozen predictions and MuJoCo observations in the common 3D viewer."""
import json
from .common import RUN,digest
BASE=RUN/"condex"

def verified(folder,file):
    path=folder/(file+".jsonl")
    if digest(path)!=json.loads((folder/(file+".json")).read_text())["sha256"]:
        raise ValueError("Invalid source " + str(path))
    with path.open() as f:yield from map(json.loads,f)

def dynamics(folder,sig):
    if not (folder/"summary.json").exists():return {}
    cfg=json.loads((folder/"summary.json").read_text())
    path=folder/"results.jsonl"
    if cfg["config"]["source_sha256"]!=sig or digest(path)!=cfg["sha256"]:
        raise ValueError("Simulation or source changed")
    with path.open() as fp:
        return {(r["id"],r["profile"],r["method"]):
            "시작 겹침" if not r["clean"] else "통과" if r["strict"] else
            "중력 구간 이탈" if not r["prepush"] else "자세 이탈" if not r["pose_hold"] else
            "접촉 조건 미달" if not r["contact_pass"] else "힘 상한 초과"
            for r in map(json.loads,fp)}

def pack_comparison(frames,compact):
    methods=set()
    available={}
    for stage in ("fixed","adaptive","clear"):
        folder=BASE/stage
        sources=[("verified","free","")]
        if stage!="clear":sources.append(("converted","gripper","g_"))
        for file in ("runtime","matched","near"):
            if (folder/file/"summary.json").exists():
                sources.append((file,file,file+"_"))
        for file,profile,prefix in sources:
            dyn=dynamics(folder/profile,digest(folder/(file+".jsonl")))
            for r in verified(folder,file):
                f=frames[r["id"]]
                k=str(len(r["profile"]))
                if f["active"]!=r["active_slots"]:raise ValueError("Wrong contact count")
                for method,result in r["results"].items():
                    if file=="runtime" and not method.endswith("_lp"):continue
                    if file=="matched" and method.endswith("_random"):continue
                    mode=prefix+method
                    methods.add(mode)
                    available.setdefault(mode,set()).add(stage)
                    dst=f["preds"].setdefault(mode,{}).setdefault(k,dict(status="supported",profile=r["profile"]))
                    if stage in dst:raise ValueError("Duplicate")
                    sel=result["selected"]
                    if sel is None:dst[stage]=None;continue
                    dst[stage]=dict(**compact(sel,f["T"]),rho=result["rho"],
                                     sim=dyn.get((r["id"],r["profile"],method)))
    targets=[f for f in frames.values() if f["preds"]]
    total=0
    for f in targets:
        del f["T"]
        if set(f["preds"])!=methods:raise ValueError("Missing models")
        if len({tuple(sorted(v.keys())) for v in f["preds"].values()})!=1:raise ValueError("Invalid profiles")
        for mode,profiles in f["preds"].items():
            for val in profiles.values():
                if not available[mode].issubset(val):raise ValueError("Missing stage")
        total+=len(f["preds"]["original"])
    print(len(targets),"matched objects",total,"conditions",sorted(methods))
    return targets

def template(source):
    source=source.replace("접촉점 예측 비교 · 개선 파이프라인","ConDexScale 원본과 개선 파이프라인 · 접촉점 비교").replace("시연과 예측 접촉점 비교","ConDexScale 원본과 개선 파이프라인").replace("CONTACT TRANSFER　 •　 MIDDLE","CONTACT TRANSFER　 •　 S1").replace('출력<select id="stage"','표면<select id="stage"')
    source=source.replace("실측값은 없습니다.","지지 실패는 — 로 표시합니다.")
    i=source.index("<p>우리 시연")
    j=source.index('<p id="origin">',i)
    return source[:i]+"""<p>ConDexScale의 batch 브랜치 570a909와 Dexonomy Shadow 체크포인트, 개선 파이프라인의 prn_stats 모델을 비교합니다. 두 모델 모두 이 시연으로 추가 학습하지 않았습니다. 손의 접촉을 입력받아 로봇 접촉을 제안합니다. S1에서 한 손이 잡은 동일 부품에 3개 또는 4개 그룹을 배정할 수 있는 399조건입니다. 같은 시연이 반복됩니다.</p>
<p>첫 예측은 그룹과 각 대표점의 가장 높은 확률을 순차적으로 선택합니다. 배정 고정은 원본의 그룹과 순서를 양쪽에 적용합니다. 빔 탐색에서는 양쪽에서 같은 수의 후보를 남깁니다. ρ 재선택은 4개 또는 8개 후보 중 정적 외력 여유가 가장 큰 위치를 고릅니다. 그리퍼 변환은 양쪽에서 팁 하나를 가장 가까운 충돌 필터 통과 그리퍼로 바꾼 별도 실험입니다. 원본에는 Robotiq 전용 출력이 없습니다.</p>
<p>각 방법의 후보 선별에서는 원본의 전체 빔 탐색과 개선 파이프라인의 128개 추가 샘플 및 평가기를 사용합니다. 공통 샘플링에서는 원본의 배정, 추출에 쓰는 난수 128세트, 개선 파이프라인 평가기를 두 모델에 똑같이 적용합니다. 평가기 1위와 상위 최대 8개 중 ρ가 가장 높은 결과를 구분했습니다.</p>
<p>10 mm 우선 선택에서는 8개 가운데 모든 팁이 각자 맡은 손 접촉에서 10 mm 이내이면서 1 N을 지지할 수 있는 조합 중 ρ가 가장 큰 것을 고릅니다. 해당 조합이 없으면 거리를 풀고, 지지 가능한 조합도 없으면 첫 후보를 표시합니다. 2개 우선 배정은 물리 검사 전부터 8자리 중 최대 2자리를 가까운 후보에 배정하는 방식입니다.</p>
<p>기본 표면은 같은 2,048점입니다. 팁 접근 검사는 물체의 충돌 형상과 반경 3 mm 팁 하나를 사용합니다. 초기 겹침과 접근 장애를 점검해 다리 271점과 상판 67점을 대체한 뒤 양쪽의 첫 예측과 후보를 다시 구했습니다. 이 조건은 라운드팁 전용입니다. 시연 주변 확대는 상판에서 512점을 현재 손 접촉과 그리퍼 후보 주변에 다시 배치합니다. 다리는 바뀌지 않습니다. 10 mm는 비교용 거리 기준입니다.</p>
<p>ρ는 물체 기준 −z 방향 1 N에서 8개 외력 방향을 검증한 정적 지표입니다. MuJoCo 표시는 261209 S1A2 기록이 있는 경우에만 나옵니다. 실물 질량과 중력 아래에서 5 N을 +X 방향으로 가하고 2초간 자세와 접촉 및 힘을 확인했습니다. 자세 한계는 10 mm, 10°입니다. 지지대와 로봇 팔은 생략하고 개별 부품을 자유 물체로 다뤘습니다. 주변 부품은 시각 참고용입니다.</p>
"""+source[j:]
