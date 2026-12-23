"""Render the Korean scientific summary from the paired tables, without screenshots."""

import csv, json
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from .common import RUN

BASE = RUN / "condex"
INK = "#152d42"
NOTE = "#506778"
MUTED = "#738a98"
A = "#465db0"
B = "#007c6a"
LINE = "#d9e4eb"
PALE = "#eef4f7"
PAPER = "#ffffff"
NEG = "#9c3b20"
W, H = 1640, 1296


@lru_cache(None)
def font(n, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc",
        n,
        index=1,
    )


def txt(x, y, s, n=24, c=INK, b=False, anchor="lm"):
    dr.text((x, y), str(s), font=font(n, b), fill=c, anchor=anchor)


def line(x, y, u, v, c=LINE, w=2):
    dr.line((x, y, u, v), fill=c, width=w)


def box(x, y, u, v, c=PALE):
    dr.rectangle((x, y, u, v), fill=c)


def start(heading, sub, n):
    global pic, dr
    pic = Image.new("RGB", (W, H), PAPER)
    dr = ImageDraw.Draw(pic)
    txt(
        65,
        51,
        "접촉점 예측    /    CONTACT TRANSFER     •     "
        + {"04": "HOT3D", "05": "DEXONOMY", "10": "HOT3D  +  S1"}.get(n, "S1"),
        21,
        B,
        True,
    )
    txt(W - 65, 51, n.split()[0] + "   /   " + str(PAGES).zfill(2), 21, NOTE, True, "rm")
    txt(62, 114, heading, 47, INK, True)
    txt(66, 177, sub, 25, NOTE)
    line(65, 216, W - 65, 216, INK, 3)


def footer(s, note):
    line(65, 1168, W - 65, 1168)
    txt(66, 1207, s, 21, INK, True)
    txt(66, 1250, note, 20, NOTE)


def stat(data, m, kind="all", p="all", surface="fixed"):
    return next(
        r
        for r in data["summary"]
        if (r["surface"], r["method"], r["kind"], r["profile"]) == (surface, m, kind, p)
    )


def dyn(data, s="fixed", p="all", new="tro", sub="all", exp="free", kind="all"):
    return next(
        r
        for r in data["dynamics"]
        if (r["surface"], r["experiment"], r["new"], r["kind"], r["profile"], r["subset"])
        == (s, exp, new, kind, p, sub)
    )


def save(name):
    pic.save(BASE / (name + ".png"), optimize=True)
    return pic


def mainpage(data):
    start(
        "ConDexScale 원본과 개선 파이프라인의 첫 예측",
        "동일한 손 접촉과 CAD 표면에서 라운드팁 3개 또는 4개를 배정했습니다. 두 모델 모두 시연으로 추가 학습하지 않았습니다.",
        "01   /   02",
    )
    a, b = [stat(data, k) for k in ("original", "tro")]

    def row(y, label, xs, scale, show):
        txt(68, y, label, 25, INK, True)
        for x, v, col in zip([502, 1065], xs, [A, B]):
            end = x + round(267 * v / scale)
            box(x, y - 8, x + 267, y + 8, PALE)
            if v > 0:
                box(x, y - 8, max(x + 1, end), y + 8, col)
            txt(x + 491, y, show(v), 27, col, True, "rm")

    def heads(y, label, small):
        txt(65, y, label, 31, INK, True)
        txt(67, y + 43, small, 21, NOTE)
        txt(502, y + 43, "ConDexScale  원본", 23, A, True)
        txt(1065, y + 43, "개선 파이프라인", 23, B, True)
        line(65, y + 73, W - 65, y + 73)

    heads(260, "01   시연과의 거리 및 정적 하중 지지", "기본 표면  ·  399조건")
    for i, (key, label) in enumerate(
        [
            ("available", "기준 하중 1 N 지지"),
            ("near", "모든 대표점이 시연 10 mm 이내"),
            ("both", "하중과 거리 조건 모두 충족"),
        ]
    ):
        row(374 + i * 61, label, (a[key], b[key]), a["n"], lambda x: f"{x}   ({100*x/a['n']:.1f}%)")
    row(
        557,
        "최대 거리 중앙값   ↓",
        (a["median_max_mm"], b["median_max_mm"]),
        70,
        lambda x: f"{x:.2f} mm",
    )
    row(618, "평균 외력 여유 ρ   ↑", (a["avg_rho"], b["avg_rho"]), 1.2, lambda x: f"{x:.3f}")
    box(65, 662, W - 65, 728)
    txt(
        83,
        695,
        "상판 266조건과 다리 133조건을 합산했습니다. ρ는 하중 지지에 실패한 조건을 0으로 두고 평균했습니다.",
        22,
        NOTE,
    )
    heads(
        785,
        "02   MuJoCo에서 자세·접촉·힘 기준을 모두 통과한 횟수",
        "실물 중력과 +X 5 N  ·  108조건",
    )
    for i, (s, label, near) in enumerate(
        [
            ("fixed", "기본 표면", False),
            ("clear", "팁 접근 검사 후 재예측", False),
            ("clear", "접근 검사 후 통과 및 거리 10 mm 이내", True),
        ]
    ):
        g = dyn(data, s)
        pair = [g[("near_" if near else "") + k] for k in ("original", "current")]
        row(905 + i * 67, label, pair, 20, lambda x: f"{x} / {g['n']}   ({100*x/g['n']:.1f}%)")
    txt(
        68,
        1112,
        "두 번째 그래프의 눈금 범위는 0~20건입니다. 상판 66건에서는 두 모델 모두 실패했습니다. 통과 사례는 모두 다리입니다.",
        21,
        NOTE,
    )
    footer(
        "팁 접근 검사에서 다리 271점과 상판 67점을 교체한 뒤 통과 수가 비슷해졌습니다. 시연 근접성에서는 개선 파이프라인이 앞섰습니다.",
        "원본  batch 570a909  ·  개선 파이프라인  prn_stats  ·  4개 세션, 135개 시연 시점  ·  동일 시점의 부품과 그룹 수를 반복 평가한 기술통계입니다.",
    )
    return save("comparison")


def loads(data):
    start(
        "외력 방향과 라운드팁 수에 따른 지지 결과",
        "261209 S1A2의 다리 21개 시점에서 라운드팁 3개와 4개를 각각 시험했습니다. 각 방향은 같은 시작 자세에서 따로 가했습니다.",
        "07",
    )

    def cell(x, y, a, b, space=14):
        txt(x - space, y, a, 27, A, True, "rm")
        txt(x, y, "/", 22, MUTED, False, "mm")
        txt(x + space, y, b, 27, B, True)

    def key():
        txt(1050, 263, "ConDexScale 원본", 24, A, True)
        txt(1295, 263, "/", 23, MUTED)
        txt(1338, 263, "개선 파이프라인", 24, B, True)

    key()
    txt(65, 263, "01   방향별 통과 건수   ·   각 42조건", 30, INK, True)
    xs = [493, 650, 807, 964, 1121, 1278, 1480]
    box(65, 306, W - 65, 361)
    txt(86, 332, "표면", 21, NOTE, True)
    txt(340, 332, "외력", 21, NOTE, True, "mm")
    for x, s in zip(xs, ["+X", "−X", "+Y", "−Y", "+Z", "−Z", "6방향 모두"]):
        txt(x, 332, s, 22, NOTE, True, "mm")
    for j, s in enumerate(("fixed", "clear")):
        for i, amp in enumerate((1, 2, 5)):
            y = 399 + j * 201 + i * 63
            if i == 0:
                txt(85, y, "기본 표면" if s == "fixed" else "팁 접근 검사", 23, INK, True)
            txt(340, y, f"{amp} N", 23, INK, True, "mm")
            for x, d in zip(xs, ["px", "nx", "py", "ny", "pz", "nz", "all_six"]):
                g = next(
                    (
                        r
                        for r in data["directions"]
                        if r["surface"] == s
                        and r["force"] == amp
                        and r["direction"] == d
                        and r["profile"] == r["subset"] == "all"
                    ),
                    None,
                )
                if g:
                    cell(x, y, g["original"], g["current"])
                else:
                    raise ValueError("Unfinished sweep")
        if j == 0:
            line(65, 558, W - 65, 558)
    line(65, 762, W - 65, 762)
    txt(65, 813, "02   팁 개수별 통과 건수   ·   +X 5 N", 30, INK, True)
    box(65, 860, W - 65, 917)
    for x, s in zip(
        [86, 501, 878, 1315],
        ["구분", "다리  ·  21조건", "상판  ·  32~34조건", "시연 10 mm 이내이면서 통과"],
    ):
        txt(x, 888, s, 21, NOTE, True, "lm" if x == 86 else "mm")
    for j, (s, p) in enumerate(
        [("fixed", "PPP"), ("fixed", "PPPP"), ("clear", "PPP"), ("clear", "PPPP")]
    ):
        y = 947 + j * 57
        txt(
            86,
            y,
            ("기본 표면" if s == "fixed" else "팁 접근 검사") + f"   ·   팁 {len(p)}개",
            23,
            INK,
            True,
        )
        for x, k in [(501, "leg"), (878, "top"), (1315, "all")]:
            g = dyn(data, s, p, kind=k)
            pre = "near_" if k == "all" else ""
            cell(x, y, g[pre + "original"], g[pre + "current"])
    footer(
        "6방향 모두는 같은 예측이 여섯 번 모두 통과한 경우입니다. 방향별 통과 수를 합친 값과 구별합니다.",
        "자세 한계 10 mm 및 10°  ·  접촉력 0.1 N 초과  ·  각 팁 수직력 최대 10 N  ·  외력은 0.75~1.35초에 질량중심에 작용합니다.",
    )
    return save("directions")


def rows(path):
    with (BASE / path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def double(x, y, left, right, size=25):
    txt(x - 20, y, left, size, A, True, "rm")
    txt(x, y, "/", size - 3, MUTED, False, "mm")
    txt(x + 20, y, right, size, B, True)


def legend(y):
    txt(1063, y, "ConDexScale 원본", 24, A, True)
    txt(1300, y, "/", 23, NOTE)
    txt(1340, y, "개선 파이프라인", 24, B, True)


def panel(x, y, name, records):
    levels = [5, 10, 20, 50, 100, None]
    width = 722
    txt(x, y, name, 25, INK, True)
    bottom = y + 308
    Y = lambda r: bottom - 99 * r
    for v in range(3):
        line(x + 44, Y(v), x + width, Y(v), LINE if v else MUTED, 1 if v else 2)
        txt(x + 27, Y(v), v, 20, NOTE, False, "rm")
    for j, cut in enumerate(levels):
        item = next(v for v in records if v["limit_mm"] == cut)
        u = x + 98 + j * 113
        for val, center, c in [(item["original_rho"], u - 20, A), (item["current_rho"], u + 20, B)]:
            box(center - 15, Y(val), center + 15, bottom - 1, c)
            txt(center, Y(val) - 20, f"{val:.2f}", 16, c, True, "mm")
        txt(u, y + 334, "제한 없음" if cut is None else f"{cut}", 20, NOTE, False, "mm")
    txt(x + width / 2 + 17, y + 373, "대표점 최대 허용 거리 (mm)", 21, NOTE, False, "mm")


def policies(data):
    raw = json.loads((BASE / "distance-thresholds.json").read_text())
    choose = lambda k: [r for r in raw if r["selection"] == k and r["surface"] == "fixed"]
    start(
        "후보를 고르는 방식에 따른 차이",
        "기본 표면 위 399조건에서 정적 하중을 평가했습니다. MuJoCo는 같은 예측 중 실물 크기 장면이 있는 108조건을 사용했습니다.",
        "03",
    )
    txt(65, 262, "01   거리 제한 없이 선택한 조합", 31, INK, True)
    legend(262)
    box(65, 304, W - 65, 362)
    for x, title in zip(
        [84, 657, 1000, 1380], ["방법", "1 N 지지  /  399조건", "평균 ρ", "MuJoCo 통과  /  108조건"]
    ):
        txt(x, 332, title, 21, NOTE, True, "lm" if x < 100 else "mm")
    for j, (title, k, exp, m) in enumerate(
        [
            ("첫 예측 한 개", "greedy", "free", "tro"),
            ("같은 폭의 빔 탐색 후 ρ 선택", "beam", "free", "tro_lp"),
            ("각 방법의 후보 선별 후 ρ 선택", "runtime", "runtime", "tro_lp"),
        ]
    ):
        y = 404 + 66 * j
        v = next(z for z in choose(k) if z["limit_mm"] is None)
        d = dyn(data, exp=exp, new=m)
        txt(85, y, title, 24, INK, True)
        double(657, y, v["original_feasible"], v["current_feasible"])
        double(1000, y, f'{v["original_rho"]:.3f}', f'{v["current_rho"]:.3f}')
        double(1380, y, d["original"], d["current"])
    line(65, 582, W - 65, 582)
    txt(
        66,
        623,
        "마지막 두 행은 양쪽 모두 조건별 4개 또는 8개를 물리 검증합니다. 마지막 행에서 원본은 배포 코드의 전체 빔 탐색을 사용하고,",
        22,
        NOTE,
    )
    txt(
        66,
        662,
        "개선 파이프라인은 128개 추가 샘플과 학습 평가기로 후보를 고릅니다. 이 행에는 후보 생성과 선별 방식의 차이가 포함됩니다.",
        22,
        NOTE,
    )
    txt(65, 727, "02   거리 한계를 먼저 적용했을 때의 평균 ρ", 30, INK, True)
    panel(65, 771, "같은 폭의 빔 탐색", choose("beam"))
    panel(849, 771, "각 방법의 후보 선별", choose("runtime"))
    footer(
        "조건별 후보 중 거리 한계와 하중 지지를 만족하는 최대 ρ를 사용했습니다. 조건을 만족하는 후보가 없으면 0으로 계산합니다.",
        "MuJoCo는 실물 중력과 +X 5 N에서 판정한 값입니다. 물체 좌표계의 1 N 하중에 대한 정적 여유와 결과가 다를 수 있습니다.",
    )
    return save("selection")


def public():
    values = rows("hot3d_val/summary.csv")
    val = {(r["method"], r["object_id"], r["profile"]): r for r in values}

    def take(name, obj="all"):
        return val[name, str(obj), "all"]

    ref = take("original")
    objects = sorted({int(r["object_id"]) for r in values if r["object_id"] != "all"})
    assert (ref["n"], ref["clips"], ref["sequences"]) == ("321", "169", "32") and len(objects) == 6
    start(
        "HOT3D 한 손 접촉에서도 재현된 차이",
        "학습에서 분리한 2명과 6개 물체의 검증 자료입니다. 32개 시퀀스의 169클립에서 엄지가 닿은 한 시점씩 골랐습니다.",
        "04",
    )
    txt(65, 262, "01   라운드팁 3개 169건과 4개 152건을 합친 321조건", 30, INK, True)
    box(65, 302, W - 65, 363)
    xx = [733, 1000, 1244, 1456]
    for x, title in zip(
        [84, *xx], ["접촉점 선택 방법", "1 N 지지", "지지 및 10 mm 이내", "거리 중앙값", "평균 ρ"]
    ):
        txt(x, 331, title, 22, NOTE, True, "lm" if x < 100 else "mm")
    lines = [
        ("ConDexScale 원본   ·   첫 예측", "original"),
        ("개선 파이프라인   ·   첫 예측", "tro"),
        ("개선 파이프라인   ·   원본과 같은 접촉 그룹", "tro_net2"),
        ("개선 파이프라인   ·   같은 그룹, 이전 접촉 정보 제거", "tro_net2_nohistory"),
        ("ConDexScale 원본   ·   빔 탐색 후 ρ 선택", "original_lp"),
        ("개선 파이프라인   ·   빔 탐색 후 ρ 선택", "tro_lp"),
    ]
    for j, (label, method) in enumerate(lines):
        r = take(method)
        assert r["n"] == ref["n"]
        c = A if method.startswith("original") else B
        y = 397 + j * 53 + (12 if j >= 4 else 0)
        txt(86, y, label, 23, c, True)
        if j == 4:
            line(65, y - 33, W - 65, y - 33)
        for x, value in zip(
            xx,
            [
                r["feasible"],
                r["both"],
                f'{float(r["median_max_mm"]):.2f} mm',
                f'{float(r["avg_rho"]):.3f}',
            ],
        ):
            txt(x, y, value, 24, c, True, "mm")
    line(65, 714, W - 65, 714)
    txt(65, 759, "02   물체별 첫 예측", 30, INK, True)
    legend(759)
    box(65, 800, W - 65, 856)
    xs = [158, 337, 567, 922, 1328]
    for x, t in zip(xs, ["물체 ID", "조건 수", "1 N 지지", "지지 및 10 mm 이내", "평균 ρ"]):
        txt(x, 827, t, 21, NOTE, True, "mm")
    for j, oid in enumerate(objects):
        a, b = take("original", oid), take("tro", oid)
        assert int(a["both"]) < int(b["both"]) and float(a["avg_rho"]) > float(b["avg_rho"])
        y = 881 + 48 * j
        txt(xs[0], y, f"{oid:02d}", 23, INK, True, "mm")
        txt(xs[1], y, a["n"], 23, INK, True, "mm")
        for x, k in zip(xs[2:], ["feasible", "both", "avg_rho"]):
            fmt = lambda row: f"{float(row[k]):.3f}" if k == "avg_rho" else row[k]
            double(x, y, fmt(a), fmt(b), 23)
    footer(
        "첫 예측에서 6개 물체 모두 개선 파이프라인이 지지와 거리 조건을 함께 만족한 횟수가 많았습니다. 평균 ρ는 6개 모두 원본이 컸습니다.",
        "거리는 각 대표점에서 배정된 손 접촉까지의 최단 거리 중 최댓값입니다. 검증 자료는 최종 테스트와 분리했습니다.",
    )
    return save("hot3d")


def shadow():
    table = rows("dexonomy_val/summary.csv")
    keys = {(r["method"], r["source"], r["profile"]): r for r in table}
    assert keys["original", "all", "all"]["n"] == "925"
    start(
        "원본 학습 데이터의 검증 물체에서도 비교",
        "Dexonomy Shadow 검증 물체 506개에서 한 파지씩 뽑았습니다. 3점 506건, 4점 419건의 예측에 같은 1 N 하중을 가했습니다.",
        "05",
    )
    txt(65, 258, "01   원본 입력과 공통 입력   ·   925조건", 30, INK, True)
    box(65, 301, W - 65, 362)
    xx = [730, 995, 1242, 1456]
    for x, title in zip(
        [84, *xx], ["접촉점 선택 방법", "1 N 지지", "지지 및 10 mm 이내", "거리 중앙값", "평균 ρ"]
    ):
        txt(x, 331, title, 22, NOTE, True, "lm" if x < 100 else "mm")
    for j, (method, label) in enumerate(
        [
            ("original", "원본   ·   학습 시의 접촉 패치와 면적 입력"),
            ("original_links", "원본   ·   손 마디별 접촉점 입력"),
            ("tro", "개선 파이프라인   ·   손 마디별 접촉점 입력"),
            ("tro_net2", "개선 파이프라인   ·   원본의 접촉 그룹과 순서 사용"),
            ("original_lp", "원본   ·   빔 탐색 후 ρ 선택"),
            ("tro_lp", "개선 파이프라인   ·   빔 탐색 후 ρ 선택"),
        ]
    ):
        rec = keys[method, "all", "all"]
        c = A if method.startswith("original") else B
        y = 397 + 53 * j + (12 if j >= 4 else 0)
        txt(84, y, label, 23, c, True)
        if j == 4:
            line(65, y - 33, W - 65, y - 33)
        for x, v in zip(
            xx,
            [
                rec["feasible"],
                rec["both"],
                f'{float(rec["median_max_mm"]):.2f} mm',
                f'{float(rec["avg_rho"]):.3f}',
            ],
        ):
            txt(x, y, v, 24, c, True, "mm")
    line(65, 714, W - 65, 714)
    txt(65, 756, "02   첫 예측 ρ 차이의 일관성   ·   개선 파이프라인에서 원본을 뺀 값", 29, INK, True)
    deltas = rows("paired-deltas.csv")
    vals = [
        next(
            r
            for r in deltas
            if r["experiment"] == name
            and r["metric"] == "avg_rho"
            and r["old"] == "original"
            and r["new"] == "tro"
        )
        for name in ("fixed/verified", "hot3d_val", "dexonomy_val")
    ]
    left = 530
    right = 1435
    X = lambda z: right + z * (right - left) / 1.5
    for v in (-1.5, -1.0, -0.5, 0.0):
        x = X(v)
        line(x, 811, x, 1038, LINE if v else MUTED, 2)
        txt(x, 1062, f"{v:g}", 19, NOTE, False, "mm")
    for i, (name, src) in enumerate(zip(["시연 S1", "HOT3D", "Dexonomy"], vals)):
        y = 844 + i * 76
        lo, hi = [
            float(src[k])
            for k in (
                ["cluster_p025", "cluster_p975"]
                if i
                else ["leave_one_out_min", "leave_one_out_max"]
            )
        ]
        v = float(src["delta"])
        txt(85, y, name, 24, INK, True)
        txt(442, y, f"{v:+.3f}", 26, NEG, True, "rm")
        line(X(lo), y, X(hi), y, NEG, 5)
        for z in (lo, hi):
            line(X(z), y - 10, X(z), y + 10, NEG, 2)
        dr.ellipse((X(v) - 9, y - 9, X(v) + 9, y + 9), fill=NEG)
        box(X(lo) - 92, y - 17, X(lo) - 10, y + 17, PAPER)
        box(X(hi) + 10, y - 17, X(hi) + 92, y + 17, PAPER)
        txt(X(lo) - 16, y, f"{lo:.3f}", 20, NOTE, False, "rm")
        txt(X(hi) + 16, y, f"{hi:.3f}", 20, NOTE, False)
    txt(
        68,
        1119,
        "각 데이터 안에서만 비교했습니다. 세로 기준선 0은 동률을 뜻합니다. 세 자료 모두 첫 예측의 평균 ρ는 원본이 높습니다.",
        21,
        NOTE,
    )
    footer(
        "시연의 선은 네 세션을 하나씩 빼고 구한 차이의 범위입니다. 공개 자료의 선은 묶음별 복원추출 10,000회의 95% 구간입니다.",
        "HOT3D는 32개 시퀀스, Dexonomy는 506개 물체 단위로 묶었습니다. 학습 시드를 바꿨을 때의 변동은 포함하지 않습니다.",
    )
    return save("dexonomy")


def capacity():
    oracle = {r["surface"]: r for r in rows("gravity-oracle.csv") if r["profile"] == "all"}
    stat = {(r["surface"], r["profile"]): r for r in rows("gravity-support.csv")}
    bound = rows("gravity-bounds.csv")
    supported = {(s, p): int(r["witness"]) for (s, p), r in stat.items()}
    assert not any(int(r["unresolved"]) for r in stat.values())
    assert sum(int(r["combinations"]) for r in oracle.values()) == 13819
    assert all(
        r["supported_assignable"] == "0" and r["supported_any"] == "3" for r in oracle.values()
    )
    assert supported["adaptive", "all"] == 14 and supported["adaptive", "PPPP"] == 12
    start(
        "상판을 지지할 수 있는 접촉 조합이 있는가",
        "실물 상판 1.7855 kg에 중력만 가했습니다. 대표점은 배정받은 손 부위에서 10 mm 이내, 팁당 수직력은 최대 10 N입니다.",
        "06",
    )
    txt(65, 266, "01   표면점 분포별로 지지 가능한 조합이 존재한 조건 수", 29, INK, True)
    box(65, 311, W - 65, 369)
    xx = [557, 859, 1148, 1438]
    for x, v in zip(
        [85, *xx],
        ["표면  ·  각 2,048점", "근접한 점 수¹", "3점  /  34건", "4점  /  32건", "전체  /  66건"],
    ):
        txt(x, 339, v, 21, NOTE, True, "lm" if x < 100 else "mm")
    for i, (s, name) in enumerate(
        [("fixed", "기본 표면"), ("clear", "팁 접근 검사"), ("adaptive", "상판 손 주변 표본 확대")]
    ):
        y = 416 + i * 65
        c = B if i == 2 else INK
        txt(85, y, name, 24, c, True)
        r = next(
            q
            for q in bound
            if (q["surface"], q["kind"], q["profile"], q["limit_mm"]) == (s, "top", "all", "10")
        )
        txt(xx[0], y, f'{float(r["median_sites"]):g}', 25, c, True, "mm")
        for x, p in zip(xx[1:], ["PPP", "PPPP", "all"]):
            txt(x, y, supported[s, p], 27, c, True, "mm")
    line(65, 593, W - 65, 593)
    txt(
        70,
        631,
        "¹ 시연에 기록된 손 접촉 중 하나와 10 mm 이내인 표면점 개수의 중앙값입니다. 확대 조건에서는 상판의 512점을 재배치했습니다.",
        21,
        NOTE,
    )
    txt(
        70,
        677,
        "기본 표면 6,895조합과 접근 검사 표면 6,924조합을 모두 검사했습니다. 손 부위 대응을 풀면 각 표면에서 3건이 가능했습니다.",
        21,
        NOTE,
    )
    txt(65, 758, "02   상판 손 주변 표본 확대 후, 중력을 지지할 조합을 찾은 횟수", 29, INK, True)
    data = rows("adaptive/point-summary.csv")
    vals = [
        next(
            r
            for r in data
            if r["method"] == m and r["kind"] == "top" and r["session"] == r["profile"] == "all"
        )
        for m in ["original", "tro", "original_lp", "tro_lp"]
    ]
    assert all(v["x1_n"] == "66" and v["x1_possible"] == "0" for v in vals)
    legend(826)
    for j, label in enumerate(["첫 예측", "기준 하중 1 N에서 빔 탐색과 ρ 선택"]):
        y = 890 + 65 * j
        txt(85, y, label, 24, INK, True)
        double(1292, y, "0 / 66", "0 / 66", 26)
    box(65, 1009, W - 65, 1129)
    txt(
        85,
        1046,
        "손 주변의 점을 늘리면 정적 평형이 가능한 조건이 14건 생겼습니다. 현재 두 모델은 이 조합을 선택하지 못했습니다.",
        23,
        INK,
        True,
    )
    txt(
        85,
        1093,
        "14건 중 12건은 4점 조건입니다. 이 수치는 위치와 힘을 풀어 찾은 가능성의 상한이며 MuJoCo 통과 횟수와 구분합니다.",
        21,
        NOTE,
    )
    footer(
        "가능성 검사는 마찰계수 0.6, 마찰원뿔 안쪽의 8개 방향, 강체 평형, 서로 다른 손 부위와의 대응을 사용했습니다.",
        "로봇 팔의 도달 범위, 팁 사이의 충돌, 원본의 손가락 인접 규칙은 풀어 두었습니다. 상판을 조립 전 자유 물체로 가정했습니다.",
    )
    return save("tabletop")


def examples():
    start(
        "가까운 접촉점이 항상 자세를 유지할까",
        "261209 S1A2의 다리 3점 예측입니다. 같은 키프레임에서 두 모델을 같은 방향으로 보고, 중력과 +X 5 N을 적용했습니다.",
        "08",
    )
    cases = rows("fixed/free/trials.csv")
    txt(65, 256, "기본 표면   ·   첫 예측", 24, NOTE, True)
    txt(680, 256, "ConDexScale 원본", 27, A, True, "mm")
    txt(1290, 256, "개선 파이프라인", 27, B, True, "mm")
    for i, (key, tag, title) in enumerate(
        [("leg", "K06_leg4", "다리 4 정렬"), ("counterexample", "K27_leg2", "다리 2 들기")]
    ):
        y = 293 + 436 * i
        txt(65, y + 76, tag[:3], 45, INK, True)
        txt(65, y + 136, title, 26, INK, True)
        txt(65, y + 227, "자세·접촉·힘 기준", 22, NOTE)
        txt(65, y + 274, "개선 파이프라인만 통과" if not i else "원본만 통과", 27, [B, A][i], True)
        if not i:
            line(65, y + 413, W - 65, y + 413)
        for letter, method, x, c in [("a", "original", 397, A), ("b", "tro", 1007, B)]:
            with Image.open(BASE / f"panel-{key}-{letter}.png") as shot:
                panel = shot.convert("RGB")
                panel.thumbnail((566, 346), Image.Resampling.LANCZOS)
                pic.paste(panel, (x, y))
            rec = next(
                r
                for r in cases
                if r["id"] == "261209_S1A2_" + tag
                and r["profile"] == "PPP"
                and r["method"] == method
            )
            assert (rec["strict"] == "True") == ((not i) == (method == "tro"))
            txt(
                x + 283,
                y + 373,
                f'ρ  {float(rec["rho"]):.2f}      최대 거리  {float(rec["max_distance_mm"]):.1f} mm',
                24,
                c,
                True,
                "mm",
            )
    footer(
        "분홍 원은 손 접촉, 파란 점은 예측한 라운드팁 위치입니다. 같은 번호라도 접촉 그룹의 구성은 달라질 수 있습니다.",
        "두 경우의 유지·이탈 과정을 condex-comparison.mp4에서 볼 수 있습니다. 장면은 결과의 차이를 보여 주기 위해 골랐습니다.",
    )
    return save("examples")


def matched():
    start(
        "같은 조건에서 비교한 대표점 예측",
        "원본 Net1의 배정과 순서를 고정하고 두 모델에 같은 난수 128세트를 적용했습니다. 그중 같은 평가기로 8개씩 남겼습니다.",
        "02",
    )
    values = rows("fixed/matched-summary.csv")

    def val(method, p="all"):
        return next(
            r
            for r in values
            if r["method"] == method and r["session"] == r["kind"] == "all" and r["profile"] == p
        )

    txt(65, 263, "01   기본 표면 399조건에서의 평균 ρ", 30, INK, True)
    legend(263)
    box(65, 307, W - 65, 366)
    xs = [704, 1035, 1380]
    for x, s in zip(
        [85, *xs], ["접촉점 선택 기준", "3점   ·   213건", "4점   ·   186건", "전체   ·   399건"]
    ):
        txt(x, 335, s, 22, NOTE, True, "lm" if x < 100 else "mm")
    for i, (label, suffix) in enumerate(
        [
            ("처음 추출한 8개 중 최대 ρ", "_random"),
            ("공통 평가기가 고른 1위", ""),
            ("평가기 상위 8개 중 최대 ρ", "_lp"),
        ]
    ):
        y = 410 + 65 * i
        txt(85, y, label, 24, INK, True)
        for x, p in zip(xs, ["PPP", "PPPP", "all"]):
            a, b = [float(val(k + suffix, p)["avg_rho"]) for k in ("original", "tro")]
            double(x, y, f"{a:.3f}", f"{b:.3f}", 26)
    line(65, 586, W - 65, 586)
    txt(
        68,
        627,
        "마지막 행에서는 두 모델 모두 399건을 지지했습니다. 개선 파이프라인의 ρ가 더 큰 조건은 123건, 원본이 더 큰 조건은 276건입니다.",
        22,
        NOTE,
    )
    txt(
        68,
        675,
        "4점의 평균 차이 0.835가 3점의 차이 0.031보다 컸습니다. 두 모델의 학습 자료와 입력 특징은 서로 다릅니다.",
        22,
        NOTE,
    )
    txt(65, 759, "02   상위 8개에서 거리 한계를 먼저 적용한 결과", 30, INK, True)
    data = json.loads((BASE / "distance-thresholds.json").read_text())
    box(65, 806, W - 65, 861)
    for x, s in zip(
        [85, 755, 1304], ["모든 대표점의 허용 거리", "거리와 지지 동시 충족   /   399건", "평균 ρ"]
    ):
        txt(x, 832, s, 22, NOTE, True, "lm" if x < 100 else "mm")
    for j, cut in enumerate([10, 20, 50, None]):
        v = next(
            r
            for r in data
            if r["selection"] == "matched" and r["surface"] == "fixed" and r["limit_mm"] == cut
        )
        y = 898 + j * 65
        txt(86, y, "제한 없음" if cut is None else f"{cut} mm", 24, INK, True)
        double(755, y, v["original_feasible"], v["current_feasible"], 25)
        double(1304, y, f'{v["original_rho"]:.3f}', f'{v["current_rho"]:.3f}', 25)
    footer(
        "거리 제한 없이 ρ를 먼저 최대화하고 나서 10 mm 조건을 만족한 것은 원본 7건, 개선 파이프라인 35건입니다. 선택 순서가 영향을 줍니다.",
        "공통 평가기는 HOT3D에서 학습한 개선 파이프라인의 조합 평가기입니다. 거리 한계와 지지를 만족하는 후보가 없는 조건은 0으로 계산했습니다.",
    )
    return save("sampling")


def reserved(data):
    start(
        "손 접촉에 가까운 후보를 먼저 남기면",
        "각 모델이 낸 128개 조합에서 8개를 고릅니다. 그중 두 자리를 모든 대표점이 손 접촉에서 10 mm 이내인 조합에 우선 배정했습니다.",
        "09",
    )
    txt(65, 265, "01   1 N 지지와 거리 조건을 함께 만족하는 선택지", 30, INK, True)
    legend(265)
    xs = [647, 1020, 1392]
    box(65, 307, W - 65, 366)
    for x, s in zip(
        [85, *xs],
        ["기본 표면   ·   399건", "동시 충족 건수", "10 mm 이내 평균 ρ", "거리 제한 없는 평균 ρ"],
    ):
        txt(x, 335, s, 22, NOTE, True, "lm" if x < 100 else "mm")

    def pair(surface, reserve):
        records = rows(surface + "/near-summary.csv")
        return [
            next(
                z
                for z in records
                if z["kind"] == z["profile"] == "all"
                and z["method"] == m
                and z["reserve"] == reserve
            )
            for m in ("original", "tro")
        ]

    def full(m):
        allrows = rows("fixed/pool-curve.csv")
        vals = [
            next(
                z
                for z in allrows
                if z["profile"] == z["kind"] == "all"
                and z["order"] == "draw"
                and z["method"] == m
                and z["checks"] == "128"
                and z["limit_mm"] == t
            )
            for t in ("10", "")
        ]
        return dict(
            near_feasible=vals[0]["available"],
            avg_near_rho=vals[0]["avg_rho"],
            avg_rho=vals[1]["avg_rho"],
        )

    for j, (label, records) in enumerate(
        [
            ("평가기 상위 8개", pair("fixed", "0")),
            ("8개 중 2개 우선 배정", pair("fixed", "2")),
            ("8개 모두 우선 배정", pair("fixed", "8")),
            ("128개 전수 검사", list(map(full, ("original", "tro")))),
        ]
    ):
        y = 410 + 65 * j
        if j == 1:
            box(65, y - 30, W - 65, y + 30, "#e9f7f3")
        if j == 3:
            line(65, y - 34, W - 65, y - 34)
        txt(85, y, label, 24, INK, True)
        for x, key in zip(xs, ("near_feasible", "avg_near_rho", "avg_rho")):
            double(
                x,
                y,
                *[(v[key] if key == "near_feasible" else f"{float(v[key]):.4f}") for v in records],
                25,
            )
    txt(
        68,
        675,
        "두 평균은 서로 다른 조합을 고를 수 있습니다. 해당 조건에서 지지 가능한 후보가 없으면 0을 넣어 399건 전체에서 평균했습니다.",
        22,
        NOTE,
    )
    txt(65, 753, "02   같은 규칙을 적용한 MuJoCo 결과", 30, INK, True)
    box(65, 799, W - 65, 855)
    for x, s in zip(
        [85, 635, 1040, 1390],
        [
            "2초 동안 중력과 +X 5 N",
            "기본 통과   /   108건",
            "접근 검사 후 통과",
            "통과와 10 mm 동시 충족¹",
        ],
    ):
        txt(x, 827, s, 22, NOTE, True, "lm" if x < 100 else "mm")
    for j, (label, exp, m) in enumerate(
        [
            ("ρ만 최대화", "matched", "tro_lp"),
            ("8개 중 가까운 조합 우선", "near", "tro"),
            ("2개 배정 후 가까운 조합 우선", "near", "tro_lp"),
        ]
    ):
        y = 905 + j * 64
        txt(85, y, label, 24, INK, True)
        for x, s, pre in [(635, "fixed", ""), (1040, "clear", ""), (1390, "clear", "near_")]:
            rec = dyn(data, s=s, new=m, exp=exp)
            if rec["n"] != 108:
                raise ValueError("Unpaired simulation")
            double(x, y, rec[pre + "original"], rec[pre + "current"], 26)
    a, b = pair("clear", "2")
    txt(
        68,
        1110,
        f'접근 검사 표면에서 두 자리를 우선 배정했을 때 1 N 지지와 10 mm를 함께 만족한 건수는 원본 {a["near_feasible"]}건, 개선 파이프라인 {b["near_feasible"]}건입니다.',
        22,
        NOTE,
    )
    footer(
        "¹ 팁 접근 검사 표면 기준입니다. 가까운 지지 조합이 없으면 8개 안에서 거리 제한 없이 ρ가 가장 큰 조합을 시뮬레이션했습니다.",
        "후보 선별은 예측 점수와 거리만 사용했습니다. 전수 검사는 같은 후보 묶음의 상한을 보여 주는 사후 분석입니다.",
    )
    return save("reserve")


def architecture():
    start(
        "어떤 구조 변경이 ρ를 높였나",
        "개선 파이프라인의 네 모델은 같은 HOT3D 학습 자료와 손실 함수를 썼습니다. 물리 정보를 반영하는 위치를 하나씩 추가했습니다.",
        "10",
    )
    stats = rows("architecture/steps-summary.csv")
    changes = rows("architecture/steps-deltas.csv")
    names = ("focused", "closure", "ahead", "prn_stats")
    datasets = ("both", "hot3d_val", "fixed")

    def score(ds, name):
        return next(
            x
            for x in stats
            if x["dataset"] == ds
            and x["model"] == name
            and x["policy"] == "beam_best"
            and x["profile"] == x["kind"] == "all"
        )

    txt(65, 261, "01   최대 8개 후보 중 가장 큰 ρ의 평균", 30, INK, True)
    txt(W - 65, 261, "각 열에서 개선 파이프라인 최고값을 강조했습니다.", 21, NOTE, False, "rm")
    xs = [898, 1173, 1440]
    box(65, 303, W - 65, 362)
    for x, s in zip(
        [85, *xs],
        ["개선 파이프라인에서 누적한 변경", "HOT3D 양손 436건", "HOT3D 한 손 321건", "우리 시연 S1 399건"],
    ):
        txt(x, 331, s, 22, NOTE, True, "lm" if x < 100 else "mm")
    for j, (name, label) in enumerate(
        zip(
            names,
            (
                "기본 구조",
                "마지막 점의 힘 분배 정보 추가",
                "아직 고르지 않은 점의 영향도 추정",
                "그룹 선택에도 힘 분배 정보 추가",
            ),
        )
    ):
        y = 402 + 65 * j
        txt(85, y, name, 24, NOTE, True)
        txt(258, y, label, 24, INK, True)
        for x, d in zip(xs, datasets):
            v = float(score(d, name)["avg_rho"])
            high = v == max(float(score(d, k)["avg_rho"]) for k in names)
            if high:
                box(x - 95, y - 25, x + 95, y + 25, "#def3eb")
            txt(x, y, f"{v:.3f}", 28, B if high else INK, high, "mm")
    line(65, 638, W - 65, 638)
    txt(85, 679, "참고     ConDexScale 원본   ·   학습 자료가 다름", 24, A, True)
    txt(xs[0], 679, "적용 범위 밖", 21, NOTE, False, "mm")
    for x, d in zip(xs[1:], datasets[1:]):
        txt(x, 679, f'{float(score(d,"original")["avg_rho"]):.3f}', 27, A, True, "mm")
    txt(65, 780, "02   기본 구조에서 최종 구조로 바꾼 효과", 30, INK, True)
    for j, (d, name) in enumerate(zip(datasets, ("HOT3D 양손", "HOT3D 한 손", "우리 시연 S1"))):
        rec = next(
            z
            for z in changes
            if z["experiment"] == d
            and z["policy"] == "beam_best"
            and z["old"] == "focused"
            and z["new"] == "prn_stats"
            and z["metric"] == "avg_rho"
        )
        x = 75 + j * 508
        txt(x, 847, name, 23, NOTE, True)
        txt(x, 902, f'+{float(rec["delta"]):.3f}', 40, B, True)
        txt(
            x + 170,
            904,
            f'평균 {100*float(rec["delta"])/float(rec["original"]):+.1f}%',
            25,
            INK,
            True,
        )
        txt(
            x,
            959,
            f'상승 {rec["higher"]}건   ·   하락 {rec["lower"]}건   ·   동률 {rec["tied"]}건',
            21,
            INK,
        )
        desc = (
            ("세션 하나 제외", "leave_one_out_min", "leave_one_out_max")
            if d == "fixed"
            else ("95% 구간", "cluster_p025", "cluster_p975")
        )
        txt(
            x,
            1004,
            f"{desc[0]}   +{float(rec[desc[1]]):.3f} ~ +{float(rec[desc[2]]):.3f}",
            21,
            NOTE,
        )
    box(65, 1053, W - 65, 1133)
    txt(
        85,
        1092,
        "대표점 예측에 물리 정보를 넣은 뒤 세 자료에서 모두 ρ가 올랐습니다. 그룹 선택에 추가했을 때는 양손에서만 평균이 올랐습니다.",
        22,
        INK,
        True,
    )
    footer(
        "모두 빔 폭 4와 최대 두 배정을 사용했습니다. 후보별 LP 점수를 비교했고 추가 샘플링과 학습한 조합 평가기는 쓰지 않았습니다.",
        "HOT3D 구간은 촬영 시퀀스를 1만 번 복원추출한 결과입니다. S1은 네 세션 중 하나씩 제외했습니다. 한 학습 시드에서 비교했습니다.",
    )
    return save("architecture-steps")


def main():
    global PAGES
    data = json.loads((BASE / "tables.json").read_text())
    PAGES = 10
    pages = [
        mainpage(data),
        matched(),
        policies(data),
        public(),
        shadow(),
        capacity(),
        loads(data),
        examples(),
        reserved(data),
        architecture(),
    ]
    pages[0].save(
        BASE / "comparison.pdf",
        "PDF",
        resolution=150,
        quality=96,
        save_all=True,
        append_images=pages[1:],
        title="ConDexScale 원본과 개선 파이프라인",
    )
    print("pages", len(pages), BASE / "comparison.pdf")


if __name__ == "__main__":
    main()
