"""Reproject frozen end-to-end predictions for S1. No inference in the viewer."""

import argparse
import base64
import gzip
import html
import json
import os
import subprocess
import numpy as np
from .webdata import vertices, SOURCE, NODE
from .common import ROOT, RUN, SLOTS, digest, shape, save_json
from .scenes import cases, scene, key_name
from .seed_report import LABELS, variant, ARCH
from .condex_tables import read

BASE = RUN / "condex"


def pool(path, source):
    info = json.loads(path.with_suffix(".json").read_text())
    source[str(path.relative_to(ROOT))] = info["sha256"]
    result = {}
    for r in read(path, info):
        key = r["id"], r["profile"]
        if key in result:
            raise ValueError("Duplicate condition")
        result[key] = r
    if len(result) != 399:
        raise ValueError("Missing predictions")
    return result


def choose(beam, near):
    def rank(a):
        return (
            near and a["max_distance_mm"] <= 10.0 and a["rho"] is not None,
            -1 if a["rho"] is None else a["rho"],
        )

    return max(beam, key=rank)


def entry(c, pts, xyz, slots, budget):
    groups = []
    d = []
    for j, idx in enumerate(c["anchors"]):
        v = [slots[i] for i, g in enumerate(c["part"]) if g == j]
        if not v or any(t not in pts for t in v):
            raise ValueError("Wrong slot assignment")
        x = xyz[idx]
        dist = 1000.0 * min(np.linalg.norm(y - x, axis=1).min() for y in [pts[t] for t in v])
        d.append(dist)
        groups.append(dict(tool="P", regions=v, x=x.round(7).tolist(), distance=round(dist, 4)))
    if max(abs(max(d) - c["max_distance_mm"]), abs(np.mean(d) - c["distance_mm"])) > 0.002:
        raise ValueError("Inconsistent geometric frame")
    return dict(
        groups=groups,
        rho=c["rho"],
        mean=c["distance_mm"],
        max=c["max_distance_mm"],
        near=c["max_distance_mm"] <= 10.0,
        count=budget,
    )


def collect(seeds):
    sig = {}
    ref = pool(BASE / "fixed/verified.jsonl", sig)
    tables = {
        (m, s): pool(ARCH / ("fixed-" + variant(m, s) + ".jsonl"), sig)
        for m in LABELS
        for s in seeds
    }
    frames = []
    mesh = {k: vertices(k) for k in ("leg", "top", "socket", "stand", "base", "lid")}
    for e, name, targets in cases():
        key = key_name(e, name)
        if (key, "PPP") not in ref:
            continue
        if len(targets) != 1:
            raise ValueError("One object expected")
        t = targets[0]
        W = e["world_from_mesh"]
        T = np.linalg.inv(W[name])
        obs = scene(e, targets)
        H = T @ obs["pose"]
        xyz = obs["surf"]["xyz"] @ H[:3, :3].T + H[:3, 3]
        slots = [name + ":" + s for s in SLOTS]
        points = t["surface_mesh_m"]
        pts = [[slots[s], x] for s, x in zip(t["slot_ids"], points, strict=True)]
        regions = {r: np.array([v for a, v in pts if a == r]) for r, _ in pts}
        meshes = [
            [shape(k), (T @ w)[:3].round(7).ravel().tolist(), k == name, k]
            for k, w in W.items()
            if shape(k) in mesh
        ]
        dest = {}
        for profile in ("PPP", "PPPP"):
            idx = key, profile
            if idx not in ref:
                continue
            r = ref.pop(idx)
            if r["surface"] != obs["meta"]["surface"] or r["active_slots"] != len(regions):
                raise ValueError("Input changed")
            count = r["matched_beam"]
            for s in seeds:
                for method in ["original", *LABELS]:
                    if method == "original":
                        raw = r["results"]["original"]["checked"][0]
                        c = r["results"]["original_beam"]["checked"]
                    else:
                        a = tables[method, s].pop(idx)
                        raw = a["paths"]["greedy"][0]
                        c = a["paths"]["beam"]
                    if len(c) != count:
                        raise ValueError("Unmatched budget")
                    out = dest.setdefault(method, {}).setdefault(
                        str(len(profile)), dict(status="ok", profile=profile)
                    )
                    for rule, win in (
                        ("greedy", raw),
                        ("best", choose(c, False)),
                        ("near", choose(c, True)),
                    ):
                        label = rule + "_" + str(s)
                        out[label] = entry(
                            win, regions, xyz, slots, 1 if rule == "greedy" else count
                        )
                        if (
                            method == "original"
                            and rule == "best"
                            and win["rho"] != r["results"]["original_lp"]["rho"]
                        ):
                            raise ValueError("Original changed")
        frames.append(
            dict(
                id=key,
                session=e["session"],
                target=name,
                key=e["keyframe"],
                phase=e["phase"],
                active=len(regions),
                meshes=meshes,
                pts=pts,
                preds=dest,
            )
        )
    if ref or any(tables.values()) or sum(len(f["preds"]["original"]) for f in frames) != 399:
        raise ValueError("Missing scene")
    return (
        dict(geo=mesh, parts=[], poses={}, frames=frames, modes=[], compare=True, regional=seeds),
        sig,
    )


def template(page):
    a = page.index("<p>우리 시연")
    b = page.index('<p id="origin">', a)
    page = (
        page[:a]
        + """<p>배포 원본은 ConDexScale 570a909의 Dexonomy 가중치를 사용합니다. 비교한 세 파이프라인은 같은 체크포인트에서 출발해 HOT3D 혼합 학습 정답만 달리했습니다. 10 mm와 30 mm는 학습용 대표점을 찾을 때 각 손 접촉 부위에서 허용한 거리입니다. 예측 결과는 이 범위를 벗어날 수 있습니다.</p>
<p>손 시연 4개 세션의 399조건에서 대표점을 비교합니다. 같은 단계에서 좌우는 물리 검사 수가 같습니다. 첫 예측은 확률이 가장 높은 배정과 대표점을 차례대로 고릅니다. ρ 최대는 같은 수의 후보를 검사한 뒤 지지 가능한 조합 중 가장 강한 것을 고릅니다. 근접 우선은 모든 점이 시연에서 10 mm 이내이고 1 N을 지지하는 후보가 있다면 그중 가장 강한 것을 고릅니다.</p>
<p>상승과 하락은 현재 점 수와 시드의 모든 시연을 대상으로 지지 실패를 0으로 둔 평균 ρ를 비교합니다. 각 버튼은 해당 조건을 차례로 보여 줍니다. 근접 개선은 오른쪽만 손 근접과 지지를 모두 지킨 경우입니다. ρ는 물체 기준 −z 방향 1 N에서 독립적인 세 축 외력의 공통 여유로, 동적 성공 여부는 별도입니다.</p>
"""
        + page[b:]
    )
    page = (
        page.replace("접촉점 예측 비교 · 개선 파이프라인", "개선 파이프라인 · S1 접촉점 비교")
        .replace("시연과 예측 접촉점 비교", "손 시연과 접촉점 예측")
        .replace("•　 MIDDLE", "•　 S1")
    )
    page = page.replace(
        '<label>출력<select id="stage">',
        '<label>학습 시드<select id="seed"></select></label><label>선택 기준<select id="stage">',
    )
    page = page.replace('<span><i class="dot g"></i>G 그리퍼 양쪽 패드</span>', "").replace(
        '<label><input type="checkbox" id="robot" checked>그리퍼</label>',
        '<input type="checkbox" id="robot" hidden>',
    )
    page = page.replace(" G는 첫 패드만 측정합니다.", "").replace(
        "실측값은 없습니다.", "지지 실패는 — 로 표기합니다."
    )
    page = page.replace(
        '<div role="alert" id="issue">',
        """<div class="study"><span id="contrast" aria-live="polite"></span>
          <div class="tools"><button id="better"></button><button id="worse"></button><button id="closer"></button></div></div>
          <div role="alert" id="issue">""",
    ).replace(
        "</style>",
        """.study{display:flex;gap:8px;flex-wrap:wrap;align-items:center;justify-content:space-between;margin:0 0 12px}
.study #contrast{font-size:14px;font-weight:600;letter-spacing:-.3px}.study button{min-height:33px}
.study button:first-child{color:var(--teal)}.study button:nth-child(2){color:var(--ochre)}
@media(max-width:760px){.study .tools{display:flex;flex-wrap:wrap;gap:4px}.study button{font-size:12px;padding:5px 7px}.filters label{max-width:100%}}
</style>""",
    )
    return page


def bundle(d, page):
    encoded = base64.b64encode(
        gzip.compress(json.dumps(d, separators=(",", ":"), allow_nan=False).encode(), 6, mtime=0)
    ).decode()
    code = subprocess.check_output(
        [
            "node",
            "-e",
            "process.stdout.write(require('esbuild').buildSync({entryPoints:['demo_transfer/viewer.js'],bundle:true,minify:true,format:'iife',write:false,nodePaths:[process.env.NODE_PATH]}).outputFiles[0].text)",
        ],
        cwd=ROOT,
        env={**os.environ, "NODE_PATH": str(NODE)},
    ).decode()
    return (
        page.replace("@@CREDITS@@", html.escape((NODE / "three/LICENSE").read_text()))
        .replace("@@BLOB@@", encoded)
        .replace("@@JS@@", code.replace("</script", "<\\/script"))
    )


def build(seeds):
    d, src = collect(seeds)
    doc = bundle(d, template((SOURCE / "viewer.html").read_text()))
    p = BASE / "network-viewer.html"
    p.with_suffix(".tmp").write_text(doc)
    p.with_suffix(".tmp").replace(p)
    save_json(
        p.with_suffix(".json"),
        dict(sources=src, seeds=seeds, conditions=399, frames=len(d["frames"]), sha256=digest(p)),
    )
    print(p, len(d["frames"]), p.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, choices=[1, 2, 3], default=3)
    build([3, 17, 37][: p.parse_args().count])
