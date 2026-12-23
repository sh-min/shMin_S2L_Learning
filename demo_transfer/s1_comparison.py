"""Recreate the paired S1 figures with /usr/bin/python3 -m demo_transfer.s1_comparison."""

import csv
import json
import os
import tempfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import cairo

from contactnet import draw_pipeline as g
from contactnet.draw_training_map import (
    HGT,
    W,
    edge,
    gray,
    hline,
    ink,
    label,
    mid,
    pale,
    rule,
    teal,
    white,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/demo_middle"
BASE = RUN / "s1_finetune"
EVAL = BASE / "evaluation/s1_transfer"
ARCH = RUN / "condex/architecture"
SEEDS = (3, 17, 37)
MODELS = ("rho10", "rho30", "local30")
NAMES = ("10 mm", "30 mm", "30 mm · 거리 강조")
RED = "#A13D27"
dark = "#15517F"
light = "#ECF2F8"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def load(f):
    return json.loads(f.read_text())


def checked(path):
    info = load(path.with_suffix(".json"))
    if digest(path) != info["sha256"]:
        raise ValueError("Input mismatch " + str(path))
    with path.open() as fp:
        yield from map(json.loads, fp)


def names(model, seed):
    stem = "one_region" + model[-2:]
    return stem + ("" if seed == 3 else f"_s{seed}"), model + f"_s{seed}"


def read_validation():
    rows = {}
    for model in MODELS:
        for seed in SEEDS:
            old, new = names(model, seed)
            source = ARCH / ("fixed-" + old + ".jsonl")
            fh = BASE / new / "history.json"
            cfg = load(BASE / new / "complete.json")
            if cfg["protocol"]["weights"] != load(source.with_suffix(".json"))[
                "checkpoint_sha256"
            ] or cfg["history"] != digest(fh):
                raise ValueError("Model provenance mismatch")
            valid = [r for r in checked(source) if r["block"] == "261127_S1C2"]
            h = load(fh)
            best = max(h, key=lambda r: r["score"])
            assert len(h) == 6 and best["epoch"] == cfg["best_epoch"]
            for profile, n in [("PPP", 50), ("PPPP", 45)]:
                subset = [r for r in valid if r["profile"] == profile]
                assert len(subset) == n and all(r["budget"] == len(r["paths"]["beam"]) for r in subset)
                before = fmean(max((a["rho"] or 0.0) for a in r["paths"]["beam"]) for r in subset)
                after = best["validation"]["cells"]["fixed_" + profile]["rho"]
                rows[model, seed, profile] = before, after, cfg["best_epoch"]
    return rows


@lru_cache(None)
def paired(surface="fixed"):
    exclude = {tuple(q[:2]) for q in load(BASE / "sessions.json")["groups"]["held"]["duplicates"]}
    pairs = []
    for r in checked(EVAL / (surface + ".jsonl")):
        if (r["id"], r["profile"]) in exclude:
            continue
        if r["session"] != "261209_S1A2":
            raise ValueError("Unexpected session")
        for m in MODELS:
            for seed in SEEDS:
                rec = {
                    "condition": r["id"],
                    "profile": r["profile"],
                    "kind": r["kind"],
                    "model": m,
                    "seed": seed,
                    "budget": r["matched_beam"],
                }
                for key, name in zip(("before", "after"), names(m, seed), strict=True):
                    v = r["results"][name + "_lp"]
                    c = v["checked"][v["index"]]
                    assert len(v["checked"]) == r["matched_beam"] in (4, 8)
                    assert c["rho"] == v["rho"]
                    assert max(q["rho"] or 0.0 for q in v["checked"]) == (v["rho"] or 0.0)
                    assert abs(v["selected"]["max_mm"] - c["max_distance_mm"]) < 0.001
                    rec.update(
                        {
                            key + "_rho": v["rho"] or 0.0,
                            key + "_max_mm": c["max_distance_mm"],
                            key + "_near": int(c["max_distance_mm"] <= 10.0 and c["rho"] is not None),
                            key + "_support": int(c["rho"] is not None),
                            key + "_gravity": v["x1_rho"] or 0.0,
                        }
                    )
                pairs.append(rec)
    assert len(pairs) == 106 * 9 and len(
        {(q["condition"], q["profile"], q["seed"], q["model"]) for q in pairs}
    ) == len(pairs)
    return pairs


def means(model, subset="all", metric="rho", surface="fixed", seed=None):
    z = [
        r
        for r in paired(surface)
        if r["model"] == model
        and subset in ("all", r["kind"], r["profile"])
        and (seed is None or r["seed"] == seed)
    ]
    return tuple(fmean(r[key + "_" + metric] for r in z) for key in ("before", "after"))


def delta(v):
    return 100 * (v[1] / v[0] - 1)


def pct(v):
    return f"{v:+.1f}%".replace("-", "−")


def col(v):
    return teal if v > 0.000001 else RED if v < -0.000001 else gray


def title(n, title, note):
    g.box(0, 0, W, HGT, white)
    label(58, 39, "개선 파이프라인     /     자체 시연 S1     /     파인튜닝 전후", 20, teal, True)
    edge(W - 58, 39, n, 20, gray, True)
    label(56, 98, title, 42, ink, True, 1250)
    edge(W - 58, 101, note, 21, gray, False, 472)
    hline(148, tone=ink, lw=2.5)


def smallpair(x, y, pair, width, high=2.6):
    for i, (v, tone) in enumerate(zip(pair, (dark, teal))):
        yy = y + 32 * i
        if v > high:
            raise ValueError("Increase bar domain")
        g.box(x, yy - 8, width * v / high, 16, tone)
        label(x + width * v / high + 12, yy, f"{v:.3f}", 21, tone, True)


def mainpage():
    title(
        "01    /    기본 표면",
        "파인튜닝 후 손에 가까워졌지만 외력 여유 ρ는 줄었습니다",
        "학습 2편   ·   검증 1편   ·   평가 1편   ·   S2 제외",
    )
    label(58, 199, "평가    12월 9일 S1A2 한 편  ·  106조건", 27, ink, True)
    for x, t, c in [
        (1110, "파인튜닝 전  ·  HOT3D", dark),
        (1442, "파인튜닝 후  ·  HOT3D + 자체 시연", teal),
    ]:
        g.box(x, 191, 21, 15, c)
        label(x + 33, 198, t, 20, c, True, 302)
    g.box(58, 241, W - 116, 54, pale)
    label(76, 267, "초기 모델", 20, gray, True)
    label(325, 267, "평균 ρ     높을수록 좋음", 20, gray, True)
    for x, t in [(965, "ρ 변화"), (1276, "손까지 최대 거리  (mm)"), (1635, "10 mm 이내 지지율")]:
        mid(x, 267, t, 20, gray, True)
    for i, m in enumerate(MODELS):
        y = 330 + i * 108
        mid(193, y + 15, NAMES[i], 23, ink, True, 244)
        v = means(m)
        smallpair(325, y, v, 455)
        mid(965, y + 15, pct(delta(v)), 26, col(delta(v)), True)
        for x, met in [(1276, "max_mm"), (1635, "near")]:
            a, b = means(m, metric=met)
            fmt = (lambda u: f"{100 * u:.1f}%") if met == "near" else (lambda u: f"{u:.1f}")
            edge(x - 33, y + 15, fmt(a), 24, dark, True)
            mid(x, y + 15, "→", 22, gray)
            label(x + 33, y + 15, fmt(b), 24, teal, True)
        hline(y + 69)
    label(58, 665, "같은 평가 시연을 대표점 수로 나누면", 26, ink, True)
    label(1120, 665, "검증    11월 27일 S1C2 한 편", 26, ink, True)
    g.path([(1074, 644), (1074, 934)], rule, 1.6)
    for x, w in [(58, 970), (1120, 662)]:
        g.box(x, 707, w, 53, pale)
    for x, s in [
        (187, "초기 모델"),
        (464, "3점  ·  54조건"),
        (837, "4점  ·  52조건"),
        (1322, "3점·4점 평균  ·  95조건"),
        (1653, "ρ 변화"),
    ]:
        mid(x, 733, s, 20, gray, True)
    val = read_validation()
    for i, m in enumerate(MODELS):
        y = 797 + i * 59
        mid(187, y, NAMES[i], 21, ink, True, 244)
        for x, p in [(464, "PPP"), (837, "PPPP"), (1322, "val")]:
            if p == "val":
                a, b = tuple(fmean(q[j] for k, q in val.items() if k[0] == m) for j in (0, 1))
                mid(1653, y, pct(delta((a, b))), 22, col(b - a), True)
            else:
                a, b = means(m, p)
            edge(x - 28, y, f"{a:.3f}", 23, dark, True)
            mid(x, y, "→", 21, gray)
            label(x + 28, y, f"{b:.3f}", 23, teal, True)
    g.box(58, 966, W - 116, 138, pale)
    label(
        80,
        994,
        "11월 27일 S1A2·S1B2로 학습했습니다. 검증에서는 3점·4점에 같은 비중을 주고, 평가에서는 106조건을 같은 비중으로 집계했습니다.",
        21,
        ink,
        True,
        1679,
    )
    label(
        80,
        1035,
        "세 시드 평균입니다. 손까지 최대 거리는 조건별로 담당 손 부위에서 가장 먼 대표점까지의 거리를 구해 평균한 값입니다.",
        20,
        gray,
        False,
        1675,
    )
    label(
        80,
        1074,
        "정적 ρ는 물체의 −Z 방향 1 N에서 계산했습니다. 10 mm 이내 지지율은 모든 대표점이 10 mm 안에 있고 하중도 지지한 비율입니다.",
        20,
        gray,
        False,
        1675,
    )


def point_projection(x, y, human, groups, tone):
    # A projection of the observations, not a mesh cross section.
    z = [tuple(1000 * q for q in e["mesh_xyz_m"]) for e in groups]
    if any(abs(t[0]) > 20.1 or abs(t[1]) > 20.1 or not 0 <= t[2] <= 200 for t in human + z):
        raise ValueError("Point outside displayed bounds")
    scale = 3.05
    for j, left, right, axis in [(0, -20, 20, "X"), (2, 0, 200, "Z")]:
        ox = x + 104 if j == 0 else x + 209
        xmin = ox + scale * left
        xmax = ox + scale * right
        g.box(xmin, y - 61, xmax - xmin, 122, "#EFF4F7", rule, 1.3)
        g.path([(xmin, y), (xmax, y)], "#C5D1DA", 1.25, dashes=(4, 5))
        for t in [-20, 0, 20] if j == 0 else [0, 50, 100, 150, 200]:
            xx = ox + t * scale
            if left < t < right:
                g.path([(xx, y - 61), (xx, y + 61)], "#C5D1DA", 1.15)
            mid(xx, y + 82, str(t).replace("-", "−"), 16, gray)
        mid(
            (xmin + xmax) * 0.5,
            y - 88,
            "단면 방향   X–Y" if j == 0 else "길이 방향   Z–Y   ·   0~200 mm",
            17,
            gray,
            True,
        )
        for v in human:
            g.dot(ox + v[j] * scale, y - v[1] * scale, 5, None, "#A91B74", 2.25)
        for v in z:
            g.dot(ox + v[j] * scale, y - v[1] * scale, 8, tone, white, 2)
    for v in [20, 0, -20]:
        edge(x + 24, y - v * scale, str(v).replace("-", "−"), 16, gray)


def examples():
    title(
        "02    /    실제 예측점",
        "같은 다리에서 대표점 네 개가 어떻게 옮겨졌나",
        "12월 9일  ·  30 mm 모델  ·  시드 3  ·  기본 표면",
    )
    raw = load(ROOT / "processed/demo_middle/261209_S1A2.json")
    pred = {
        q["k"]: q
        for q in checked(EVAL / "fixed.jsonl")
        if q["target"] == "leg4" and q["profile"] == "PPPP"
    }
    for x, name, tone in [
        (66, "사람 손 접촉", "#A91B74"),
        (327, "파인튜닝 전", dark),
        (608, "파인튜닝 후", teal),
    ]:
        g.dot(x, 195, 7, None if x == 66 else tone, tone, 2)
        label(x + 23, 195, name, 21, tone, True)
    edge(
        W - 58,
        195,
        "왼쪽과 오른쪽은 같은 시점과 부품입니다. 두 투영의 세로축은 Y입니다.   단위 mm",
        19,
        gray,
        False,
        884,
    )
    g.path([(920, 288), (920, 551)], rule, 1.6)
    g.path([(920, 659), (920, 922)], rule, 1.6)
    for i, k in enumerate([6, 4]):
        y = 253 + i * 372
        a = next(e for e in raw["frames"] if e["keyframe"] == k)
        t = next(t for t in a["targets"] if t["name"] == "leg4")
        human = [tuple(1000 * q for q in v) for v in t["surface_mesh_m"]]
        g.box(58, y - 23, W - 116, 49, pale)
        label(
            79,
            y,
            "K06     ρ 하락" if k == 6 else "K04     ρ 상승",
            23,
            RED if k == 6 else teal,
            True,
        )
        left, right = (pred[k]["results"][m + "_lp"] for m in names("rho30", 3))
        span = [
            max(e["mesh_xyz_m"][1] for e in z["selected"]["groups"]) * 1000
            - min(e["mesh_xyz_m"][1] for e in z["selected"]["groups"]) * 1000
            for z in (left, right)
        ]
        edge(W - 78, y, f"대표점의 Y축 범위    {span[0]:.1f} → {span[1]:.1f} mm", 21, ink, True)
        for x, record, name, tone in [
            (58, left, "파인튜닝 전", dark),
            (948, right, "파인튜닝 후", teal),
        ]:
            label(x + 20, y + 71, name, 22, tone, True)
            label(x + 223, y + 71, f"ρ   {record['rho']:.3f}", 24, tone, True)
            edge(
                x + 812,
                y + 71,
                f"손까지 최대 거리    {record['selected']['max_mm']:.1f} mm",
                21,
                ink,
                True,
            )
            point_projection(x, y + 211, human, record["selected"]["groups"], tone)
    hline(973)
    label(
        58,
        1017,
        "K06에서는 파인튜닝 후 네 점 중 세 점이 X = 20 mm인 한 면에 모였습니다. K04에서는 양쪽으로 벌어진 네 점이 더 큰 ρ를 얻었습니다.",
        22,
        ink,
        True,
        1714,
    )
    label(
        58,
        1066,
        "한 시드에서 ρ가 크게 하락한 사례와 상승한 사례를 골랐습니다. 두 그림은 같은 접촉점의 투영으로, 겹친 점이 있습니다. 전체 평균은 1쪽에 있습니다.",
        20,
        gray,
        False,
        1710,
    )


def training_gap():
    """Compare the common S1 fit observations only. No validation or held inputs here."""
    with (BASE / "targets.jsonl").open() as f:
        head = json.loads(next(f))
        if head["sessions"] != ["261127_S1A2", "261127_S1B2"]:
            raise ValueError("Unexpected training split")
        source = {(r["id"], r["profile"]): r for r in map(json.loads, f) if r["surface"] == "fixed"}
    assert len(source) == 196
    table = []
    for model in MODELS[:2]:
        by = []
        for seed in SEEDS:
            path = ARCH / ("fixed-" + names(model, seed)[0] + ".jsonl")
            by.append(
                {(r["id"], r["profile"]): r for r in checked(path) if (r["id"], r["profile"]) in source}
            )
        assert all(x.keys() == by[0].keys() for x in by) and len(by[0]) == 194
        for key, r in by[0].items():
            candidates = [u for group in source[key]["candidates"] for u in group["tuples"]]
            best = max(u["rho"] or 0.0 for u in candidates)
            before = fmean(max(c["rho"] or 0.0 for c in z[key]["paths"]["beam"]) for z in by)
            table.append(
                {
                    "model": model,
                    "id": key[0],
                    "profile": key[1],
                    "kind": r["kind"],
                    "n_teacher": len(candidates),
                    "n_checked": r["budget"],
                    "best_teacher": best,
                    "before": before,
                    "difference": best - before,
                }
            )
    return table


@lru_cache(None)
def summary():
    file = EVAL / "paired.csv"
    meta = load(EVAL / "summary.json")
    if digest(file) != meta["files"]["paired.csv"]:
        raise ValueError("Score table changed")
    with file.open(encoding="utf-8-sig") as fp:
        return {
            (z["model"], z["surface"], z["rule"]): z
            for z in csv.DictReader(fp)
            if z["compare"] == "before" and z["profile"] == z["kind"] == "all"
        }


def paired_text(x, y, pair, fmt=".3f", size=22, sep=28):
    edge(x - sep, y, format(pair[0], fmt), size, dark, True)
    mid(x, y, "→", size - 2, gray)
    label(x + sep, y, format(pair[1], fmt), size, teal, True)


def surfacepage():
    title(
        "03    /    선택 방식",
        "첫 예측과 후보 선택 후의 ρ 모두 낮아졌습니다",
        "12월 9일  ·  동일한 106조건  ·  세 시드 평균",
    )
    label(58, 200, "평균 ρ     파인튜닝 전 → 후", 28, ink, True)
    edge(
        W - 58,
        200,
        "각 조건의 평균 ρ가 오른 횟수와 내린 횟수는 후보 선택 후를 기준으로 집계",
        20,
        gray,
    )
    g.box(58, 240, W - 116, 53, pale)
    xs = [167, 499, 855, 1215, 1575]
    for x, txt in zip(
        xs,
        [
            "초기 모델",
            "첫 예측",
            "4개 또는 8개 중 최대 ρ",
            "상승   /   동일   /   하락",
            "실제 중력으로 다시 계산",
        ],
    ):
        mid(x, 266, txt, 20, gray, True)
    for j, s in enumerate(["fixed", "clear"]):
        y0 = 329 + 297 * j
        label(72, y0, ("기본 표면", "팁 접근 가능 표면")[j], 23, ink, True)
        hline(y0 + 28)
        for i, m in enumerate(MODELS):
            y = y0 + 68 + 64 * i
            mid(xs[0], y, NAMES[i], 20, ink, True, 215)
            z = summary()[m, s, "best"]
            for pos, rule_name, metric in [
                (1, "greedy", "rho"),
                (2, "best", "rho"),
                (4, "best", "gravity_rho"),
            ]:
                r = summary()[m, s, rule_name]
                v = tuple(float(r[which + "_" + metric]) for which in ("before", "after"))
                if rule_name == "best":
                    ref = means(m, metric="rho" if metric == "rho" else "gravity", surface=s)
                    assert max(abs(a - b) for a, b in zip(v, ref)) < 1e-5
                paired_text(xs[pos], y, v)
            mid(xs[3], y, f"{z['up']}    /    {z['tie']}    /    {z['down']}", 22, ink, True)
            if i < 2:
                hline(y + 32, tone="#E2EBF0")
    hline(866)
    g.box(58, 909, W - 116, 195, pale)
    label(
        81,
        946,
        "팁이 닿을 수 있는 표면으로 바꿔도 두 모델에서 같은 경향이 나타났습니다.",
        24,
        ink,
        True,
    )
    label(
        81,
        994,
        "실제 중력으로 다시 계산할 때는 1 N 조건에서 고른 대표점을 고정하고, 부품 질량과 무게중심을 적용합니다.",
        21,
        ink,
    )
    label(
        81,
        1035,
        "지지 가능한 조건은 다리 42개입니다. 상판 64개는 모두 지지에 실패해 평균에 0으로 들어갑니다.",
        21,
        gray,
    )
    label(
        81,
        1073,
        "첫 예측은 손 그룹과 점을 차례로 한 개씩 고른 결과입니다. 후보 선택은 각 방법에 같은 개수의 물리 검사를 허용합니다.",
        20,
        gray,
    )


def learningpage():
    title(
        "04    /    학습 진단",
        "학습 손실은 줄었지만 검증 ρ는 초반에 가장 높았습니다",
        "검증 1편  ·  에포크별 평균 ρ  ·  시드 3개",
    )
    for i, m in enumerate(MODELS):
        x = 58 + 583 * i
        y = 250
        mid(x + 276, 204, NAMES[i], 25, ink, True)
        h = [load(BASE / names(m, k)[1] / "history.json") for k in SEEDS]

        def curve(k, history=h):
            return [fmean(e[k] for e in t) for t in zip(*history)]

        v = curve("score")
        loss = curve("loss")
        for number in [1.1, 1.2, 1.3, 1.4, 1.5]:
            yy = y + (1.55 - number) * 534
            g.path([(x + 57, yy), (x + 526, yy)], rule, 1.0)
            label(x, yy, f"{number:.1f}", 16, gray)
        pts = [(x + 78 + 83 * j, y + (1.55 - u) * 534) for j, u in enumerate(v)]
        g.path(pts, teal, 3.6)
        for j, (xx, yy) in enumerate(pts):
            g.dot(xx, yy, 6.3, teal, white, 1.2)
            mid(xx, yy - 23, f"{v[j]:.3f}", 17, ink, True)
            mid(xx, y + 269, str(j + 1), 17, gray)
        mid(x + 278, 569, f"훈련 손실    {loss[0]:.3f}  →  {loss[-1]:.3f}", 21, gray, True)
    hline(612)
    label(58, 665, "학습용 정답과 파인튜닝 전 모델의 ρ 비교", 27, ink, True)
    edge(W - 58, 665, "11월 27일 A·B 두 편  ·  학습 196조건 중 기존 예측과 겹치는 194조건", 20, gray)
    table = training_gap()
    xs = [178, 445, 770, 1138, 1515]
    g.box(58, 710, W - 116, 53, pale)
    for x, t in zip(
        xs,
        [
            "대표점 수",
            "조건 수",
            "학습 후보 중 최대 ρ",
            "기존 30 mm 모델 ρ",
            "학습 후보가 더 약한 조건",
        ],
    ):
        mid(x, 736, t, 20, gray, True)
    for j, profile in enumerate(("PPP", "PPPP", "all")):
        y = 803 + j * 59
        t = [q for q in table if q["model"] == "rho30" and profile in (q["profile"], "all")]
        vals = [
            "전체" if profile == "all" else f"{len(profile)}점",
            str(len(t)),
            f"{fmean(q['best_teacher'] for q in t):.3f}",
            f"{fmean(q['before'] for q in t):.3f}",
            str(sum(q["difference"] < -1e-6 for q in t)),
        ]
        for x, u in zip(xs, vals):
            mid(x, y, u, 22, ink, j == 2)
    g.box(58, 978, W - 116, 121, pale)
    label(
        80,
        1014,
        "4점에서는 학습용 후보를 전부 살펴도 87조건 중 53조건에서 파인튜닝 전 모델의 ρ보다 낮았습니다.",
        22,
        ink,
        True,
    )
    label(
        80,
        1062,
        "후보를 만드는 방식이 다르므로 학습 신호의 품질을 점검하는 비교입니다. 이 결과만으로 성능이 하락한 원인을 확정할 수 없습니다.",
        20,
        gray,
    )


@lru_cache(None)
def dynamic_table():
    folder = EVAL / "force"
    info = load(folder / "summary.json")
    for k, f in [
        ("raw", "trials.jsonl"),
        ("summary", "summary.csv"),
        ("by_condition", "by-condition.csv"),
    ]:
        if info[k] != digest(folder / f):
            raise ValueError("MuJoCo results changed")
    with (folder / "summary.csv").open(encoding="utf-8-sig") as f:
        return {
            (r["model"], r["policy"], r["kind"], r["profile"]): r
            for r in csv.DictReader(f)
            if r["scope"] == "unique" and r["seed"] in ("mean", "released")
        }


def force_rates(rows):
    out = []
    for r in rows:
        x, y = (
            sum(float(r[k]) for k in ("px", "nx", "py", "ny")),
            sum(float(r[k]) for k in ("pz", "nz")),
        )
        n = int(r["n"])
        assert abs(float(r["success"]) - (x + y)) < 1e-8 and n * 6 == int(r["trials"])
        out.append(
            (
                (x + y) / (6 * n),
                x / (4 * n),
                y / (2 * n),
                float(r["near_success"]) / (6 * n),
                float(r["all_six"]) / n,
            )
        )
    return list(zip(*out))


def forcepage():
    title(
        "05    /    MuJoCo",
        "실제 부품 무게에서 5 N을 가한 결과",
        "12월 9일  ·  팁 접근 가능 표면  ·  다리 42조건",
    )
    label(58, 195, "외력 시험 통과율    파인튜닝 전 → 후", 27, ink, True)
    edge(W - 58, 195, "세 시드의 평균   ·   각 축의 양방향을 독립적으로 시험", 20, gray)
    table = dynamic_table()
    g.box(58, 237, W - 116, 55, pale)
    xs = [170, 425, 728, 1028, 1326, 1621]
    for x, h in zip(
        xs,
        ["초기 모델", "6방향 전체", "수평 4방향", "수직 2방향", "근접 + 통과", "6방향 모두 통과"],
    ):
        mid(x, 264, h, 20, gray, True)
    for j, policy in enumerate(["five", "balanced"]):
        y0 = 331 + j * 271
        label(74, y0, "팁당 5 N 고정 가압" if not j else "중력에 맞춰 가압력 배분", 22, ink, True)
        hline(y0 + 25)
        for i, m in enumerate(MODELS):
            y = y0 + 63 + i * 58
            mid(xs[0], y, NAMES[i], 20, ink, True)
            rows = [table[key, policy, "leg", "all"] for key in ("one_region" + m[-2:], m)]
            values = force_rates(rows)
            for x, v in zip(xs[1:], values, strict=True):
                paired_text(x, y, v, ".1%", 20, 22)
            if i < 2:
                hline(y + 29, tone="#E2EBF0")
    hline(829)
    if not all(
        int(r["n"]) == 64 and float(r["success"]) == 0
        for k, r in table.items()
        if k[2:] == ("top", "all")
    ):
        raise ValueError("Recheck tabletop results")
    g.box(58, 863, W - 116, 231, pale)
    label(
        80,
        899,
        "다리는 시드당 42조건 × 6방향으로 252회 시험했습니다. 상판은 64조건 × 6방향으로 384회 시험해 모두 실패했습니다.",
        21,
        ink,
        True,
        1674,
    )
    label(
        80,
        947,
        "2초간 이동 10 mm·회전 10° 이내, 0.3초 이후와 마지막 0.2초 각각 동시 접촉률 80% 이상, 팁당 10 N 이하와 충돌 여부를 검사했습니다.",
        20,
        gray,
        False,
        1674,
    )
    label(
        80,
        988,
        "근접 + 통과는 시연과 최대 거리 10 mm 이내이면서 통과한 비율입니다. 맨 오른쪽 열은 여섯 방향 모두를 버틴 조건의 비율입니다.",
        20,
        gray,
        False,
        1674,
    )
    label(
        80,
        1033,
        "가상 팁으로 실제 무게중심에 외력을 가했습니다. 로봇 팔의 관절 및 역기구학은 이번 시험에서 다루지 않았습니다.",
        20,
        gray,
        False,
        1674,
    )


@lru_cache(None)
def transitions():
    """Pair each individual trial before taking rates, including ties and no-contact events."""
    table = dynamic_table()
    directory = EVAL / "force"
    data = {}
    with (directory / "by-condition.csv").open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            if row["unique"] != "True":
                continue
            key = row["id"], row["profile"], row["model"], row["policy"]
            if key in data:
                raise ValueError("Duplicate event")
            data[key] = row
    results = []
    for m in MODELS:
        for p in ("PPP", "PPPP"):
            for pol in ("five", "balanced"):
                for kind in ("leg", "top"):
                    subset = []
                    for z in paired("clear"):
                        if z["profile"] != p or z["model"] != m or z["kind"] != kind:
                            continue
                        source = names(m, z["seed"])
                        before, after = (data[z["condition"], p, k, pol] for k in source)
                        for axis in ("px", "nx", "py", "ny", "pz", "nz"):
                            a, b = int(before[axis]), int(after[axis])
                            subset.append(
                                {
                                    "condition": z["condition"],
                                    "profile": p,
                                    "kind": kind,
                                    "model": m,
                                    "seed": z["seed"],
                                    "policy": pol,
                                    "axis": axis,
                                    "before": a,
                                    "after": b,
                                    "change": b - a,
                                }
                            )
                    for model, key in [("one_region" + m[-2:], "before"), (m, "after")]:
                        ref = table[model, pol, kind, p]
                        if (
                            len(subset) != 3 * int(ref["trials"])
                            or abs(sum(z[key] for z in subset) - 3 * float(ref["success"])) > 1e-6
                        ):
                            raise ValueError("Inconsistent six-axis total")
                    results.extend(subset)
    if len(results) != 106 * 3 * len(MODELS) * 6 * 2:
        raise ValueError("Incomplete paired trials")
    return results


def changespage():
    title(
        "06    /    외력 시험의 변화",
        "4점에서 통과하던 시험이 더 많이 실패했습니다",
        "다리 42조건   ·   팁당 5 N   ·   외력 5 N",
    )
    data = [z for z in transitions() if z["kind"] == "leg" and z["policy"] == "five"]
    label(58, 195, "같은 장면과 시드, 같은 방향에서 전후 비교", 27, ink, True)
    edge(W - 58, 195, "한 행은 21조건 × 3시드 × 6방향으로 총 378회", 20, gray)
    xs = [196, 493, 774, 1022, 1272, 1573]
    g.box(58, 234, W - 116, 54, pale)
    for x, txt in zip(
        xs,
        [
            "초기 모델과 점 수",
            "둘 다 통과",
            "통과 → 실패",
            "실패 → 통과",
            "둘 다 실패",
            "통과율   전 → 후",
        ],
    ):
        mid(x, 261, txt, 20, gray, True)
    panels = []
    for j, (m, p) in enumerate((m, p) for m in MODELS[:2] for p in ("PPP", "PPPP")):
        subset = [r for r in data if r["model"] == m and r["profile"] == p]
        assert len(subset) == 378
        name = f"{m[-2:]} mm  ·  {len(p)}점"
        counts = [
            sum((r["before"], r["after"]) == pair for r in subset)
            for pair in [(1, 1), (1, 0), (0, 1), (0, 0)]
        ]
        assert sum(counts) == len(subset)
        y = 326 + j * 63
        mid(xs[0], y, name, 22, ink, True)
        for x, c, t in zip(xs[1:5], counts, [ink, RED, teal, ink]):
            mid(x, y, str(c), 24, t if c else gray, True)
        rates = [fmean(r[k] for r in subset) for k in ("before", "after")]
        paired_text(xs[-1], y, rates, ".1%", 22, 25)
        hline(y + 32)
        panels.append((name, subset))
    label(58, 602, "키프레임마다 통과 횟수가 얼마나 달라졌나", 26, ink, True)
    edge(W - 58, 602, "각 칸은 18회 중 학습 후 통과 횟수 − 학습 전 통과 횟수", 20, gray)
    ids = sorted({r["condition"] for r in data})
    assert len(ids) == 21
    step = 71
    base = 278
    for i, k in enumerate(ids):
        mid(base + (i + 0.5) * step, 664, k.split("_")[-2], 18, gray, True)
    for j, (name, subset) in enumerate(panels):
        y = 714 + j * 57
        mid(155, y, name, 20, ink, True)
        for i, k in enumerate(ids):
            records = [z for z in subset if z["condition"] == k]
            assert len(records) == 18
            c = sum(z["change"] for z in records)
            x = base + i * step
            fill = pale if not c else "#D8F3E9" if c > 0 else "#FDE9E0" if c > -5 else "#F8CBBA"
            g.box(x, y - 24, step - 4, 48, fill)
            mid(
                x + 0.5 * (step - 4),
                y,
                str(c) if not c else f"{c:+d}".replace("-", "−"),
                20,
                col(c),
                bool(c),
            )
    g.box(58, 957, W - 116, 139, pale)
    label(
        82,
        996,
        "30 mm에서 26회는 통과에서 실패로, 3회는 실패에서 통과로 바뀌었습니다. 새로 통과한 3회는 모두 K07의 3점 조건입니다.",
        22,
        ink,
        True,
        1674,
    )
    label(
        82,
        1050,
        "K04 영상은 시드 3의 +Y 방향 한 번입니다. K04의 4점 조건에서 다른 방향과 시드까지 합치면 30 mm 모델의 통과 횟수는 6회 줄었습니다.",
        20,
        gray,
        False,
        1674,
    )


def export(pages):
    with tempfile.TemporaryDirectory(dir=BASE) as temp:
        out = Path(temp)
        previous = g.OUT
        g.OUT = out
        try:
            pdf = cairo.PDFSurface(str(out / "s1-comparison.pdf"), W, HGT)
            pdf.set_metadata(cairo.PDF_METADATA_TITLE, "개선 파이프라인의 시연 파인튜닝 전후 비교")
            for name, fn in pages:
                g.c = cairo.Context(pdf)
                fn()
                pdf.show_page()
                g.export(name, W, HGT, fn, ("png",), scale=1.5)
            pdf.finish()
            with (out / "s1-fixed-pairs.csv").open("w", encoding="utf-8-sig", newline="") as fp:
                rec = paired()
                writer = csv.DictWriter(fp, fieldnames=list(rec[0]))
                writer.writeheader()
                writer.writerows(rec)
            with (out / "s1-teacher-gap.csv").open("w", encoding="utf-8-sig", newline="") as fp:
                gap = training_gap()
                writer = csv.DictWriter(fp, fieldnames=list(gap[0]))
                writer.writeheader()
                writer.writerows(gap)
            if (EVAL / "force/summary.json").exists():
                with (out / "s1-force-pairs.csv").open("w", encoding="utf-8-sig", newline="") as fp:
                    raw = transitions()
                    writer = csv.DictWriter(fp, fieldnames=list(raw[0]))
                    writer.writeheader()
                    writer.writerows(raw)
            for path in out.iterdir():
                os.replace(path, BASE / path.name)
        finally:
            g.OUT = previous


if __name__ == "__main__":
    export(
        [
            ("s1-comparison", mainpage),
            ("s1-points", examples),
            ("s1-selection", surfacepage),
            ("s1-training", learningpage),
            *(
                [("s1-force", forcepage), ("s1-changes", changespage)]
                if (EVAL / "force/summary.json").exists()
                else []
            ),
        ]
    )
