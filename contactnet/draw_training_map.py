"""Rebuild the current round-tip training diagram from recorded, frozen data.

Run at the project root with /usr/bin/python3 -m contactnet.draw_training_map.
No run in progress is read. Uses the three completed seed-3 models as examples.
"""

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import cairo
import numpy as np

from . import draw_pipeline as g
from .draw_contacts import View

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "runs/hot3d_study"
C = ROOT / "runs/demo_middle/condex"
W, HGT = 1840, 1150
ink, gray, teal, blue, amber = "#102E41", "#475F71", "#006E60", "#204DA8", "#A94412"
rule, pale, sea, sky = "#B7CED6", "#F1F5F7", "#E8F6F2", "#EDF3FE"
white = "#FFFFFF"
font = g.word


def read(path):
    with open(path) as f:
        return json.load(f)


def rows(path, header=False):
    with open(path) as f:
        if header:
            next(f)
        yield from map(json.loads, f)


def verify():
    pre = list(rows(H / "encoder/pretrain.jsonl"))
    mid = list(rows(H / "prn_stats/fit.jsonl"))
    assert len(pre) == 10 and len(mid) == 6
    assert min(pre, key=lambda r: r["metrics"]["val"]["loss"])["epoch"] == 9
    assert max(mid, key=lambda r: r["metrics"]["score"])["epoch"] == 6
    assert pre[0]["metrics"]["train"]["samples"] == 31508
    assert pre[0]["metrics"]["val"]["samples"] == 2720
    assert mid[0]["options"]["init"].endswith("encoder/pretrain.best.pt")
    assert mid[0]["options"]["labels"].endswith("/mined")
    assert mid[0]["metrics"]["train"]["samples"] == 4350
    for key, folder in [
        ("one_axis_metric", "single_mix"),
        ("one_region10", "region10"),
        ("one_region30", "region30"),
    ]:
        step = list(rows(H / key / "fit.jsonl"))
        opt = step[0]["options"]
        assert len(step) == 3 and step[0]["metrics"]["train"]["samples"] == 6375
        assert opt["init"].endswith("prn_stats/fit.best.pt") and opt["labels"].endswith(
            "/" + folder
        )
        assert opt["metric_targets"] and opt["round_axes"]
        assert opt["tuple_power"] == 8 and opt["tuple_penalty"] == 2 and opt["tuple_mix"] == 1
        assert opt["top"] == 2 and opt["beam"] == 4
        v = step[0]["metrics"]["val"]["decoded"]
        assert [v[k]["queries"] for k in ("PPP", "PPPP")] == [390, 366]
    counts = read(H / "single_mix/summary.json")["counts"]
    assert [counts["train_single_" + k] for k in ("PPP", "PPPP")] == [1226, 799]
    pairs = Counter(
        (r["meta"]["clip"].split("/")[0], r["profile"])
        for r in rows(H / "region10/train.jsonl", True)
    )
    assert [
        sum(n for (dev, _), n in pairs.items() if dev == d) for d in ("train_aria", "train_quest3")
    ] == [3770, 2605]
    tot = read(H / "region_search/summary.json")["totals"]
    assert [tot[k] for k in ("groups", "10_updated", "30_updated")] == [41238, 32176, 33644]
    task = read(H / "single_mix/summary.json")["config"]["task"]
    assert task["normal_cap_n"] == 10 and task["mu"] == 0.6 and task["w_ext"] == [0, 0, 0, 0, 0, -1]
    assert np.array_equal(task["ED"], np.vstack([np.zeros((3, 3)), np.eye(3)]))
    fixed = list(rows(C / "architecture/fixed-one_region10.jsonl"))
    assert Counter(a["profile"] for a in fixed) == {"PPP": 213, "PPPP": 186}
    assert {a["block"] for a in fixed} == {
        "261209_S1A2",
        "261127_S1A2",
        "261127_S1B2",
        "261127_S1C2",
    }
    cfg = read(ROOT / "processed/hot3d/config.json")
    assert [cfg[k] for k in ("points", "distance_mm", "max_dot", "min_vertices")] == [
        2048,
        5,
        -0.3,
        3,
    ]


def example():
    with np.load(g.OUT / "scene-338.npz") as f:
        sc = dict(f)
    meta = json.loads(str(sc["metadata"]))
    assert meta["clip"].endswith("002399.npz") and meta["frame"] == 75
    result = {}
    for a in rows(H / "one_region30_both/metrics.jsonl"):
        if all(a["meta"][k] == meta[k] for k in ("clip", "row", "object_uid", "frame", "surface")):
            out = a["out"]["base"]
            sel = out["selected"][out["best"]]
            assert abs(sel["rho"] - out["beam"]) < 1.0e-6
            assert len(sel["anchors"]) == len(a["profile"])
            result[len(a["profile"])] = sel
    assert set(result) == {3, 4}
    hand = View(sc, (0.3, 0.8, 1.0), 262, 157, True, 3)
    obj = View(sc, (-0.32, 0.6, 1.0), 207, 164, False, 3)
    return hand, obj, result


def label(x, y, s, size=22, tone=ink, bold=False, w=None):
    font(x, y, s, size, tone, 700 if bold else 400, "left", w)


def mid(x, y, s, size=22, tone=ink, bold=False, w=None):
    font(x, y, s, size, tone, 700 if bold else 400, "mid", w)


def edge(x, y, s, size=22, tone=ink, bold=False, w=None):
    font(x, y, s, size, tone, 700 if bold else 400, "end", w)


def hline(y, x=58, right=W - 58, tone=rule, lw=1.6):
    g.path([(x, y), (right, y)], tone, lw)


def glyph(func, x, y, scale=1):
    g.c.save()
    g.c.translate(x, y)
    g.c.scale(scale, scale)
    func(0, 0)
    g.c.restore()


def head(k, title, sub):
    g.box(0, 0, W, HGT, white)
    label(58, 37, "접촉점 예측    /    라운드팁 3점·4점", 20, teal, True)
    edge(W - 58, 37, f"{k:02d}   /   03", 19, gray, True)
    label(56, 93, title, 42, ink, True, 1340)
    edge(W - 58, 95, sub, 21, gray, False, 555)
    hline(143, tone=ink, lw=2.6)


def hero(hand, obj, result):
    head(
        1,
        "사람의 손 접촉에서 로봇의 대표 접촉점까지",
        "개선 파이프라인   ·   1~3단계 HOT3D   /   4단계 자체 시연",
    )
    for x, n, name, run, color, bg in [
        (58, "01", "한 손 사전학습", "10에포크", teal, sea),
        (658, "02", "양손 지도학습", "6에포크", blue, sky),
        (1258, "03", "HOT3D 파인튜닝", "3에포크", teal, sea),
    ]:
        g.box(x, 178, 524, 372, bg)
        g.box(x, 178, 524, 5, color)
        label(x + 22, 219, n, 23, color, True)
        label(x + 76, 217, name, 29, ink, True, 323)
        edge(x + 501, 219, run, 19, color, True)
    for x in (582, 1182):
        g.arrow([(x + 12, 353), (x + 61, 353)], ink, 3.4, head=12)
    for x, amount, small in [
        (58, "HOT3D   한 손 31,508건", "손 부위 하나를 가리고 접촉 패치를 복원"),
        (658, "HOT3D   양손 4,350조건", "2,175개 관측마다 3점과 4점을 모두 학습"),
        (1258, "HOT3D   혼합 6,375조건", "양손 4,350조건  +  한 손 2,025조건"),
    ]:
        label(x + 23, 276, amount, 25, ink, True, 485)
        label(x + 23, 316, small, 21, gray, False, 477)
    glyph(lambda x, y: g.cylinder(x, y, mask=True), 180, 405, 0.92)
    g.arrow([(264, 406), (345, 406)], teal, 2.5)
    glyph(lambda x, y: g.stack(x, y, teal), 432, 397, 0.90)
    glyph(lambda x, y: g.cylinder(x, y, both=True), 758, 404, 0.92)
    g.arrow([(839, 405), (908, 405)], blue, 2.5)
    glyph(g.grouping, 1011, 405, 0.92)
    for i, (txt, rad, color) in enumerate(
        [
            ("기존 파이프라인", "기존 정답 사용", gray),
            ("개선 파이프라인", "손에서 10 mm 이내 탐색", teal),
            ("개선 파이프라인", "손에서 30 mm 이내 탐색", amber),
        ]
    ):
        y = 361 + 44 * i
        g.dot(1293, y, 5.8, color)
        label(1313, y, txt, 20, color, True)
        edge(1756, y, rad, 20, ink, True)
    for x, note, color in [
        (58, "검증 손실이 가장 낮은 인코더를 전달", teal),
        (658, "손 부위 묶음과 대표점을 함께 학습", blue),
        (1258, "같은 모델에서 학습용 정답을 바꿔 비교", teal),
    ]:
        hline(480, x + 22, x + 501, "#BDD1D7", 1.2)
        label(x + 23, 513, note, 21, color, True, 480)

    label(58, 605, "학습한 모델의 예측 과정", 29, ink, True)
    edge(W - 58, 605, "HOT3D 검증 장면  ·  개선 파이프라인 (30 mm)  ·  시드 3", 20, gray)
    hline(637)
    xs = [192, 488, 764, 1058, 1342, 1646]
    y = 744
    hand.show(xs[0], y)
    glyph(g.network, xs[1], y, 1.12)
    glyph(g.grouping, xs[2] - 14, y, 1.05)
    glyph(lambda x, y: g.cylinder(x, y, stars=4), xs[3], y, 1.06)
    glyph(g.wrench, xs[4] - 9, y, 0.97)
    obj.show(xs[5], y, result[4])
    for a, b in [(329, 375), (596, 642), (884, 945), (1161, 1222), (1464, 1519)]:
        g.arrow([(a, y), (b, y)], teal, 2.9, head=11)
    for x, (title, d1, d2) in zip(
        xs,
        [
            ("양손 시연", "접촉 위치·물체 표면", "법선·하중 조건"),
            ("공통 인코더", "표면 패치 128개", "손 부위 12개"),
            ("PRN  그룹 선택", "최대 8개 분할 중", "상위 2개 선택"),
            ("CAN  대표점 예측", "분할마다 최대 4개", "접촉점 조합 생성"),
            ("물리 검사", "최대 8개 조합에서", "가장 큰 ρ 선택"),
            ("대표점 3개 또는 4개", "4점 예시", "ρ = {:.3f}".format(result[4]["rho"])),
        ],
    ):
        mid(x, 857, title, 23, ink, True, 270)
        mid(x, 898, d1, 20, gray)
        mid(x, 930, d2, 21, teal if x == xs[-1] else gray, x == xs[-1])
    g.box(58, 978, 1724, 127, pale)
    for x, tag, detail in [
        (82, "검증  ·  HOT3D 756조건", "3점과 4점의 평균 ρ로 가중치 선택"),
        (630, "4단계   자체 시연 S1 파인튜닝   →   3쪽", "demo_share_261127과 demo_share_261209"),
        (1260, "별도 실험  ·  ARCTIC", "관절 물체 전이와 Robotiq 그리퍼 학습"),
    ]:
        label(x, 1016, tag, 22, teal, True, 493)
        label(x, 1063, detail, 21, ink, False, 534)
    for x in [594, 1225]:
        g.path([(x, 1000), (x, 1082)], rule, 1.6)


def details(hand, obj, result):
    head(2, "어느 데이터를 쓰고, 무엇을 최적화하나", "개선 파이프라인의 학습 후보와 최종 선택 기준")
    label(58, 194, "데이터의 역할", 27, ink, True)
    label(955, 194, "학습용 접촉점 조합을 만드는 방법", 27, ink, True)
    g.path([(910, 182), (910, 839)], rule, 1.6)
    for k, (tag, v, d1, d2, tone) in enumerate(
        [
            (
                "한 손 사전학습",
                "HOT3D",
                "훈련 31,508건  ·  검증 2,720건",
                "가린 손 부위의 접촉을 잘 복원한 9번째 에포크 선택",
                teal,
            ),
            (
                "양손 지도학습",
                "HOT3D",
                "132개 시퀀스의 2,175개 관측  ×  3점·4점",
                "관측별 두 조건을 만들고 6번째 에포크 가중치를 전달",
                blue,
            ),
            (
                "혼합 파인튜닝",
                "HOT3D",
                "Aria 3,770조건  +  Quest 3 2,605조건",
                "3점 3,401조건  ·  4점 2,974조건  /  학습률 0.00003",
                teal,
            ),
            (
                "모델 선택",
                "HOT3D 검증",
                "3점 390조건  +  4점 366조건",
                "두 조건의 평균 ρ를 같은 비중으로 반영하고 실패는 0점",
                blue,
            ),
            (
                "시연 평가",
                "자체 데이터 S1",
                "4개 세션  ·  3점 213조건  +  4점 186조건",
                "시연 학습 전의 기준선  ·  외력 시험은 261209 S1A2에서 진행",
                gray,
            ),
        ]
    ):
        y = 233 + k * 124
        hline(y, 58, 867)
        label(59, y + 40, tag, 22, tone, True, 188)
        label(59, y + 81, v, 20, gray, False, 188)
        label(263, y + 40, d1, 22, ink, True, 598)
        label(263, y + 81, d2, 20, gray, False, 598)
    hline(853, 58, 867)
    hline(233, 955, W - 58)
    label(956, 274, "①   손과 물체가 닿은 영역 추정", 22, teal, True)
    label(
        990,
        316,
        "손 메시에서 물체 표면까지의 거리와 두 표면의 법선으로 접촉을 추정합니다.",
        20,
        gray,
        False,
        785,
    )
    label(
        990,
        352,
        "거리 5 mm 이하  ·  법선 내적 −0.3 이하  ·  해당 손의 정점 3개 이상",
        20,
        ink,
        False,
        782,
    )
    label(956, 409, "②   담당 손 부위와 가까운 후보로 학습 데이터 보강", 22, teal, True)
    label(
        990,
        450,
        "유효한 조합이 있는 그룹에서 점을 하나씩 바꿔 더 큰 ρ를 찾습니다.",
        20,
        gray,
        False,
        780,
    )
    for i, (name, txt, ratio, tone) in enumerate(
        [
            ("10 mm", "32,176 / 41,238개 그룹 보강", 32176 / 41238, teal),
            ("30 mm", "33,644 / 41,238개 그룹 보강", 33644 / 41238, amber),
        ]
    ):
        y = 499 + i * 48
        label(990, y, name, 21, tone, True)
        g.box(1103, y - 7, 281, 16, "#E6EEF0")
        g.box(1103, y - 7, 281 * ratio, 16, tone)
        edge(W - 59, y, txt, 20, ink, True, 374)
    label(
        990,
        596,
        "10 mm와 30 mm는 후보 탐색 반경입니다. 예측점은 이 범위를 벗어날 수 있습니다.",
        20,
        ink,
        False,
        792,
    )
    label(956, 655, "③   정적 평형이 가능한 여러 정답을 함께 학습", 22, teal, True)
    label(
        990,
        698,
        "ρ가 크고 담당 손 부위까지 거리가 짧은 조합에 더 높은 가중치를 줍니다.",
        20,
        gray,
        False,
        782,
    )
    label(990, 742, "조합 점수  =  8 log(1 + ρ)  −  2 d", 24, ink, True)
    label(990, 784, "d  =  (0.55 × 평균 거리 + 0.45 × 최대 거리) / 100 mm", 20, ink)
    label(
        990,
        825,
        "같은 그룹 분할 안에서 점수를 소프트맥스로 정규화해 조합별 가중치를 정합니다.",
        19,
        gray,
        False,
        783,
    )
    hline(853, 955, W - 58)
    g.box(58, 891, W - 116, 212, sea)
    glyph(g.wrench, 171, 987, 1.12)
    label(308, 935, "최종 선택 기준  ·  정적으로 버티는 추가 외력의 범위 ρ", 24, teal, True)
    label(
        308,
        984,
        "물체의 −Z 방향으로 1 N을 걸고, X·Y·Z 세 축의 힘을 각각 ±ρ N 범위에서 동시에 바꿉니다.",
        21,
        ink,
        False,
        1415,
    )
    label(
        308,
        1025,
        "여덟 꼭짓점 모두에서 힘과 모멘트가 평형을 이루는 최대 ρ를 구합니다. 마찰계수는 0.6, 팁당 법선력 한도는 10 N입니다.",
        21,
        ink,
        False,
        1437,
    )
    label(
        308,
        1067,
        "MuJoCo에서는 실제 부품 무게와 무게중심을 적용하고 여섯 방향에 각각 5 N을 가해 따로 평가합니다.",
        20,
        gray,
        False,
        1420,
    )


def s1_page(*_):
    s = C.parent / "s1_finetune"
    split = read(s / "sessions.json")
    targets = read(s / "targets.json")
    assert split["contact_overlap"] == 0
    assert [split["groups"][k]["distinct"] for k in ("train", "val", "held")] == [196, 95, 106]
    assert targets["replayed"] == sum(t["labels"] for t in targets["surfaces"].values()) == 22899
    assert targets["source"]["sessions"] == split["splits"]["train"]
    assert targets["source"]["radii_mm"] == [10, 30]
    head(3, "4단계   자체 조립 시연으로 파인튜닝", "같은 부품을 사용한 다른 날짜의 시연에서 평가")
    label(58, 190, "어떤 시연으로 가중치를 바꿀까", 28, ink, True)
    edge(W - 58, 190, "중복 제거 후  ·  한 조건은 키프레임, 부품, 대표점 수의 조합", 20, gray)
    for i, (k, name, session, part, note, color, bg) in enumerate(
        [
            (
                "train",
                "가중치 학습",
                "demo_share_261127",
                "S1A2  +  S1B2",
                "정답 조합을 만들고 모델 전체를 학습",
                teal,
                sea,
            ),
            (
                "val",
                "에포크 선택",
                "demo_share_261127",
                "S1C2",
                "6개 에포크 중 평균 ρ가 가장 큰 모델 선택",
                blue,
                sky,
            ),
            (
                "held",
                "학습 전후 비교",
                "demo_share_261209",
                "S1A2",
                "저장한 가중치로 같은 조건을 다시 예측",
                ink,
                pale,
            ),
        ]
    ):
        x = 58 + 600 * i
        a = split["groups"][k]
        g.box(x, 235, 524, 248, bg)
        g.box(x, 235, 524, 5, color)
        label(x + 22, 278, name, 25, color, True)
        edge(x + 501, 278, f"{a['distinct']}조건", 27, ink, True)
        label(x + 22, 330, session, 21, ink, True)
        edge(x + 501, 330, part, 21, ink, True)
        m = a["by_profile"]
        label(x + 22, 373, f"3점 {m['PPP']}조건     +     4점 {m['PPPP']}조건", 21, ink)
        hline(405, x + 22, x + 501)
        label(x + 22, 441, note, 21, color, True, 480)
        if i < 2:
            g.arrow([(x + 537, 358), (x + 585, 358)], ink, 3, head=11)
    label(58, 542, "학습에 들어가는 정보", 27, ink, True)
    label(951, 542, "학습에 쓰는 거리의 의미", 27, ink, True)
    hline(582, 58, 866)
    hline(582, 951)
    g.path([(907, 526), (907, 934)], rule, 1.6)
    for i, (title, txt) in enumerate(
        [
            ("초기값", "HOT3D의 10 mm 또는 30 mm 모델  ·  시드 3, 17, 37"),
            ("입력", "196조건 × 기본 표면과 팁 접근 가능 표면 = 392개 입력"),
            ("정답", "학습 세션에서만 22,899개 조합의 지지 여부와 ρ를 재검산"),
            ("목표", "ρ가 크고 담당 손 부위에 가까운 조합에 큰 가중치 부여"),
            ("검증", "두 표면과 3점·4점을 조합한 네 집단의 ρ를 같은 비중으로 평균"),
        ]
    ):
        y = 625 + 67 * i
        label(58, y, title, 22, teal, True)
        label(180, y, txt, 21, ink, False, 684)
    label(951, 623, "예시   담당 손 부위에서 18 mm 떨어진 후보점", 22, ink, True)
    for j, (radius, tone) in enumerate([(10, teal), (30, amber)]):
        y = 725 + j * 61
        label(951, y, f"{radius} mm", 21, tone, True)
        g.box(1082, y - 8, radius * 15, 16, tone)
        g.dot(1082, y, 6.7, ink, white, 1)
        g.dot(1352, y, 8.7, blue, white, 2)
        edge(W - 58, y, ("탐색 제외" if j == 0 else "탐색 포함"), 21, tone, True)
    g.path([(1352, 684), (1352, 810)], blue, 1.5, dashes=(4, 4))
    for x, txt in [(1082, "손 접촉"), (1232, "10"), (1352, "18"), (1532, "30 mm")]:
        mid(x, 678, txt, 18, blue if x == 1352 else gray, x == 1352)
    label(951, 851, "10·30 mm는 HOT3D 정답을 보강할 때 쓴 탐색 반경입니다.", 21, ink, True, 820)
    label(
        951,
        896,
        "자체 시연에서는 두 반경의 후보를 함께 쓰며 최종 예측 거리는 제한하지 않습니다.",
        20,
        gray,
        False,
        821,
    )
    g.box(58, 957, W - 116, 147, pale)
    label(81, 1001, "평가 범위", 22, teal, True)
    label(
        255,
        1001,
        "같은 조립 과제의 세션 간 전이를 평가합니다. 이전에 실험한 물체와 형상을 공유합니다.",
        22,
        ink,
        True,
        1480,
    )
    label(
        255,
        1056,
        "다리 42조건과 상판 64조건에서 정적 ρ를 계산합니다. MuJoCo에서는 실제 무게와 6방향 외력 5 N으로 검증합니다.",
        21,
        gray,
        False,
        1480,
    )


def main():
    verify()
    case = example()
    pages = (
        ("round-training", hero),
        ("round-training-data", details),
        ("round-training-s1", s1_page),
    )
    with tempfile.TemporaryDirectory(dir=g.OUT) as tmp:
        previous = g.OUT
        g.OUT = Path(tmp)
        try:
            doc = cairo.PDFSurface(str(g.OUT / "round-training.pdf"), W, HGT)
            doc.set_metadata(
                cairo.PDF_METADATA_TITLE, "개선 파이프라인의 학습 데이터와 접촉점 예측"
            )
            for name, func in pages:
                g.c = cairo.Context(doc)
                g.c.set_line_cap(cairo.LINE_CAP_ROUND)
                g.c.set_line_join(cairo.LINE_JOIN_ROUND)
                func(*case)
                doc.show_page()
                g.export(name, W, HGT, lambda func=func: func(*case), ("png", "svg"), scale=2)
            doc.finish()
            for out in g.OUT.iterdir():
                os.replace(out, previous / out.name)
        finally:
            g.OUT = previous
    print("verified seed 3, HOT3D validation clip 002399, frame 75, 4 points", case[2][4]["rho"])
    print(g.OUT / "round-training.pdf")


if __name__ == "__main__":
    main()
