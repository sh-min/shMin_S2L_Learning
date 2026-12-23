"""Offline synchronized 3D comparison of matched pre/post S1 contact predictions."""

import argparse
import csv
import json
from math import dist

import numpy as np

from .common import DATA, RUN, SLOTS, digest, save_json, shape
from .condex_tables import read
from .region_web import bundle, template
from .webdata import SOURCE, vertices

BASE = RUN / "s1_finetune"
EVAL = BASE / "evaluation/s1_transfer"
SEEDS = (3, 17, 37)
MAP = {
    "before10": "one_region10",
    "before30": "one_region30",
    "after10": "rho10",
    "after30": "rho30",
    "local30": "local30",
}


def item(solution, regions, n, budget):
    value = solution["checked"][solution["index"]]
    assert len(solution["checked"]) == budget
    assert value["rho"] == solution["rho"] and (value["rho"] or 0) == max(
        c["rho"] or 0 for c in solution["checked"]
    )
    picked = solution["selected"]
    assert len(picked["groups"]) == n
    groups = []
    for g in picked["groups"]:
        if g["tool"] != "P":
            raise ValueError("Unexpected tool type")
        pt = g["mesh_xyz_m"]
        d = 1000 * min(dist(pt, x) for slot in g["regions"] for x in regions[slot])
        if abs(d - g["distance_mm"]) > 0.002:
            raise ValueError("Different coordinate frame")
        groups.append({"tool": "P", "regions": g["regions"], "x": pt, "distance": d})
    if sorted(slot for g in groups for slot in g["regions"]) != sorted(regions):
        raise ValueError("Incomplete hand partition")
    return {
        "groups": groups,
        "rho": value["rho"],
        "mean": picked["mean_mm"],
        "max": picked["max_mm"],
        "near": picked["max_mm"] <= 10.0,
        "count": budget,
    }


DIRECTIONS = ("px", "nx", "py", "ny", "pz", "nz")
CONTROLS = ("five", "balanced")


def force_data(folder, hashes):
    root = folder / "force"
    if not (root / "summary.json").is_file():
        return {}
    cfg = json.loads((root / "summary.json").read_text())
    path = root / "by-condition.csv"
    raw = json.loads((root / "trials.json").read_text())
    if (
        raw["settings"]["source"] != digest(folder / "clear.jsonl")
        or cfg["by_condition"] != digest(path)
        or cfg["raw"] != raw["sha256"]
        or cfg["raw"] != digest(root / "trials.jsonl")
    ):
        raise ValueError("Incorrect pairing of static and dynamic data")
    hashes[folder.name + "_forces"] = cfg["by_condition"]
    out = {}
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = (row["id"], row["profile"], row["model"], row["policy"])
            tests = [int(row[k]) for k in DIRECTIONS]
            if key in out or sum(tests) != int(row["success"]) or set(tests) - {0, 1}:
                raise ValueError("Wrong force data")
            out[key] = tests
    if len(out) != cfg["n"]:
        raise ValueError("Missing cases")
    return out


def collect(surfaces):
    session = "261209_S1A2"
    raw = json.loads((DATA / (session + ".json")).read_text())
    events = {e["id"] + "_" + t["name"]: (e, t) for e in raw["frames"] for t in e["targets"]}
    split = json.loads((BASE / "sessions.json").read_text())
    excluded = {tuple(r[:2]) for r in split["groups"]["held"]["duplicates"]}
    frames = {}
    hashes = {}
    dynamic = force_data(EVAL, hashes)
    mesh = {k: vertices(k) for k in ("leg", "top", "socket", "stand")}
    for s in surfaces:
        path = EVAL / (s + ".jsonl")
        cfg = json.loads(path.with_suffix(".json").read_text())
        hashes[s] = cfg["sha256"]
        used = set()
        for r in read(path, cfg):
            key = r["id"]
            p = r["profile"]
            if (key, p) in excluded:
                continue
            if (key, p) in used or r["session"] != session:
                raise ValueError("Unexpected trial")
            used.add((key, p))
            n = len(p)
            e, t = events[key]
            name = t["name"]
            if name != r["target"] or e["keyframe"] != r["k"]:
                raise ValueError("Event mismatch")
            pts = [
                [name + ":" + SLOTS[i], v]
                for i, v in zip(t["slot_ids"], t["surface_mesh_m"], strict=True)
            ]
            regions = {slot: [v for other, v in pts if other == slot] for slot, _ in pts}
            if key not in frames:
                T = np.linalg.inv(e["world_from_mesh"][name])
                meshes = [
                    [shape(k), (T @ mat)[:3].round(7).ravel().tolist(), k == name, k]
                    for k, mat in e["world_from_mesh"].items()
                    if shape(k) in mesh
                ]
                frames[key] = {
                    "id": key,
                    "session": session,
                    "target": name,
                    "key": e["keyframe"],
                    "phase": e["phase"],
                    "active": len(regions),
                    "meshes": meshes,
                    "pts": pts,
                    "preds": {},
                }
            for alias, method in MAP.items():
                choices = (
                    frames[key]["preds"]
                    .setdefault(alias, {})
                    .setdefault(str(n), {"status": "ok", "profile": p})
                )
                for seed in SEEDS:
                    model = method + ("" if alias.startswith("before") and seed == 3 else f"_s{seed}")
                    value = item(r["results"][model + "_lp"], regions, n, r["matched_beam"])
                    if s == "clear" and dynamic:
                        value["force"] = [dynamic[key, p, model, pol] for pol in CONTROLS]
                    choices[f"{s}_{seed}"] = value
        if len(used) != 106 or sum(p == "PPP" for _, p in used) != 54:
            raise ValueError("Wrong denominator")
    assert len(frames) == 54 and sum(len(f["preds"]["after10"]) for f in frames.values()) == 106
    return {
        "geo": mesh,
        "frames": list(frames.values()),
        "parts": [],
        "poses": {},
        "modes": [],
        "regional": SEEDS,
        "transfer": True,
        "dynamic": bool(dynamic),
        "compare": True,
        "surfaces": surfaces,
    }, hashes


def include_revised(data, hashes):
    """Extend existing views only when all old controls still match exactly."""
    folder = BASE / "evaluation/s1_revised"
    dynamic = force_data(folder, hashes)
    if not data.get("dynamic") or not dynamic:
        raise ValueError("Complete the paired force trials before displaying revised models")
    frames = {f["id"]: f for f in data["frames"]}
    additions = ["mined10", "mined30", "margin10", "margin30"]
    for s in data["surfaces"]:
        path = folder / (s + ".jsonl")
        cfg = json.loads(path.with_suffix(".json").read_text())
        hashes["revised_" + s] = cfg["sha256"]
        used = set()
        for r in read(path, cfg):
            key, p = r["id"], r["profile"]
            n = len(p)
            if key not in frames or str(n) not in frames[key]["preds"]["after10"]:
                continue
            if (key, p) in used or r["session"] != "261209_S1A2":
                raise ValueError("Unmatched held trial")
            used.add((key, p))
            f = frames[key]
            pts = f["pts"]
            regions = {slot: [v for other, v in pts if other == slot] for slot, _ in pts}
            for alias in ["before10", "before30", *additions]:
                choices = (
                    f["preds"].setdefault(alias, {}).setdefault(str(n), {"status": "ok", "profile": p})
                )
                for seed in SEEDS:
                    model = MAP.get(alias, alias) + (
                        "" if alias.startswith("before") and seed == 3 else f"_s{seed}"
                    )
                    value = item(r["results"][model + "_lp"], regions, n, r["matched_beam"])
                    if s == "clear":
                        value["force"] = [dynamic[key, p, model, pol] for pol in CONTROLS]
                    stage = f"{s}_{seed}"
                    if alias.startswith("before") and choices[stage] != value:
                        raise ValueError("Mismatched old controls")
                    choices[stage] = value
        if len(used) != 106:
            raise ValueError("Missing revised cases")
    data["revised"] = True


def design(revised=False):
    page = template((SOURCE / "viewer.html").read_text())
    i = page.index("<p>배포 원본")
    j = page.index('<p id="origin">', i)
    page = (
        page[:i]
        + """<p>학습은 11월 27일 S1A2·S1B2 두 편, 에포크 선택은 같은 날 S1C2 한 편에서 했습니다. 이 화면에서는 12월 9일 S1A2 한 편의 중복 제거 후 106조건만 보여 줍니다. 3점 54조건, 4점 52조건입니다.</p>
<p>왼쪽은 HOT3D 학습 직후, 오른쪽은 같은 모델에 자체 시연을 추가한 결과입니다. 10 mm와 30 mm는 HOT3D 정답 후보의 탐색 반경입니다. 거리 강조는 30 mm 모델에서 거리 계수를 2에서 12로 높였습니다. 양쪽 모두 같은 수의 후보 중 ρ가 가장 큰 조합을 표시합니다.</p>
<p>팁 접근 가능 표면에서는 가상 라운드팁으로 실제 부품 무게를 지탱하면서 여섯 방향으로 5 N씩 가한 MuJoCo 결과를 함께 표시합니다. 가압은 팁당 5 N 또는 중력에 맞춘 배분입니다. 2초 동안 최대 이동 10 mm와 회전 10° 이내, 0.3초 이후와 마지막 0.2초에 각각 동시 접촉률 80% 이상, 힘 상한 및 충돌 기준을 모두 만족해야 통과합니다. 로봇 팔의 관절은 포함하지 않았습니다.</p>
<p>버튼은 현재 표면과 시드, 점 수에서의 결과로 이동합니다. 근접 개선은 오른쪽에서만 모든 점이 10 mm 안에 있으면서 하중을 지지한 경우입니다. 예시 두 개는 30 mm, 4점, 기본 표면, 시드 3으로 전환합니다. 이전 위치는 담당 손 부위가 같은 점만 파란색 빈 원과 점선으로 표시합니다. 번호가 같아도 담당 손 부위는 바뀔 수 있습니다.</p>
"""
        + page[j:]
    )
    if revised:
        page = page.replace(
            '<p id="origin">',
            '<p>정답 추가는 기존 시연 학습 후보에 HOT3D 모델의 예측 조합을 더해 검산한 모델입니다. 거리 완화는 이 후보를 유지하고 거리 계수를 2에서 0.4로 내립니다. K04·K06의 상승·하락 버튼은 1차 학습, ‘K06 추가 학습’은 같은 다리에 대한 30 mm 거리 완화 모델의 6방향 결과로 이동합니다.</p><p id="origin">',
        )
    a = page.index('<div class="legend">')
    b = page.index('<div class="tools">', a)
    page = (
        page[:a]
        + """<div class="legend"><span><i class="dot h"></i>사람 접촉</span><span><i class="dot" style="background:#15517f"></i>학습 전</span><span><i class="dot" style="background:#007666"></i>학습 후</span><button id="gain">K04 상승 사례</button><button id="loss">K06 하락 사례</button><button id="force" hidden>6방향 외력 보기</button></div>
"""
        + page[b:]
    )
    if revised:
        page = page.replace(
            '<button id="force" hidden>',
            '<button id="updated" type="button">K06 추가 학습</button><button id="force" hidden>',
        )
    page = page.replace("개선 파이프라인 · S1 접촉점 비교", "자체 시연 파인튜닝 전후 비교").replace(
        "손 시연과 접촉점 예측", "파인튜닝 전후 비교"
    )
    page = page.replace("선택 기준<select", "물체 표면<select").replace(
        "비교<select", "초기 모델과 대표점<select"
    )
    page = page.replace(
        '<label><input type="checkbox" id="nearby">',
        '<label><input type="checkbox" id="movement" checked>이전 위치</label><label><input type="checkbox" id="nearby">',
    )
    page = page.replace(
        "축별 1 N을 기준으로 계산한 무차원 외력 여유입니다.",
        "−Z 방향 1 N에서 각 축에 더할 수 있는 외력의 공통 여유입니다.",
    )
    return page.replace(
        "</style>",
        """#a {--tip:#15517f} #b {--tip:#007666}
#a h2,#b h2 {color:var(--tip)}
.mj-results{border-top:1px solid var(--line);padding:10px 15px;background:#f7f9fa;font-size:13px}
.mj-axes{display:grid;grid-template-columns:8em repeat(6,minmax(0,1fr));align-items:center;gap:5px;margin:5px 0 2px}
.mj-axes b{font-weight:500}.mj-axes span{background:#e4f3ec;color:#005a49;text-align:center;border-radius:4px;padding:3px 0;white-space:nowrap}
.mj-axes .lost{background:#f9ebe4;color:#953517}
#updated{color:#006F60;border-color:#006F60;font-weight:600;min-height:30px} #force{font-weight:600;color:var(--tip);min-height:30px}
@media(max-width:1040px){.mj-axes{grid-template-columns:repeat(6,minmax(0,1fr));font-size:12px}.mj-axes b{grid-column:1/-1}.mj-results{padding:9px}}
@media(max-width:380px){.mj-axes{grid-template-columns:repeat(3,minmax(0,1fr))}}
.legend{flex-wrap:wrap} #gain,#loss{min-height:30px;font-weight:500}
@media(max-width:520px){.legend{gap:6px}.header{flex-wrap:wrap}.head h2{font-size:17px}.filters{gap:8px}.scene{height:277px}.study #contrast{line-height:1.7}}
</style>""",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revised", action="store_true")
    args = parser.parse_args()
    surfaces = ["fixed", "clear"]
    data, hashes = collect(surfaces)
    if args.revised:
        include_revised(data, hashes)
    dest = BASE / "s1-viewer.html"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(bundle(data, design(args.revised)))
    tmp.replace(dest)
    save_json(
        dest.with_suffix(".json"),
        {
            "seeds": SEEDS,
            "frames": len(data["frames"]),
            "conditions": 106,
            "revised": args.revised,
            "sha256": digest(dest),
            "sources": hashes,
        },
    )
    print(dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
