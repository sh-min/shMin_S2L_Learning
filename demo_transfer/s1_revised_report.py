"""Generate reproducible Korean figures for the S1 proposal experiment.
/usr/bin/python3 -m demo_transfer.s1_revised_report
"""

import argparse

import cairo

from contactnet import draw_pipeline as g

from .s1_assessment import AXES, BASE, METHODS, RADII, build, require

INK = "#132F48"
BLUE = "#175685"
MUTED = "#456278"
GREEN = "#006F60"
ORANGE = "#AD460F"
RED = "#9F3C25"
LIGHT = "#F0F5F8"
MINT = "#E5F4EF"
LINE = "#CFDEE5"
WHITE = "#FFFFFF"
W, H = 1920, 1180
NAMES = {
    "before": "파인튜닝 전",
    "rho": "1차 학습",
    "mined": "후보 추가",
    "margin": "후보 추가 + 거리 완화",
    "half": "두 모델 절반씩",
}
COLORS = {"before": BLUE, "rho": "#785982", "mined": "#348995", "margin": GREEN, "half": "#835329"}


def text(x, y, s, size=26, color=INK, bold=False, align="left", w=None):
    g.word(x, y, str(s), size, color, 700 if bold else 400, align, w)


def pct(v):
    return f"{100 * v:.1f}%"


def num(v):
    return f"{v:.3f}"


def header(page, label, title, description, count=7):
    g.box(0, 0, W, H, WHITE)
    g.box(0, 0, W, 12, INK)
    text(77, 65, "개선 파이프라인     /     자체 시연 S1     /     " + label, 24, GREEN, True)
    text(W - 77, 65, f"{page:02d}    /    {count:02d}", 23, MUTED, True, "end")
    text(76, 145, title, 50, INK, True, w=W - 145)
    text(77, 216, description, 27, MUTED, w=W - 155)
    g.path([(77, 260), (W - 77, 260)], INK, 2.4)


def foot(line, extra):
    g.path([(77, 1043), (W - 77, 1043)], LINE, 1.6)
    text(77, 1085, line, 23, MUTED, w=W - 155)
    text(77, 1134, extra, 23, MUTED, w=W - 155)


def table(x, top, widths, cols, rows, em=(), height=67, band=61, fs=27, header_size=23):
    width = sum(widths)
    g.box(x, top, width, band, INK)
    for i, row in enumerate([cols, *rows]):
        if i == 0:
            yy = top + band / 2
        else:
            y = top + band + (i - 1) * height
            yy = y + height / 2
            g.box(x, y, width, height, MINT if i - 1 in em else (WHITE if i % 2 else LIGHT))
            g.path([(x, y + height), (x + width, y + height)], LINE, 1.1)
        l = x
        for j, (w, z) in enumerate(zip(widths, row, strict=True)):
            if isinstance(z, tuple):
                v, tone = z
            else:
                v, tone = z, WHITE if not i else GREEN if i - 1 in em else INK
            text(
                l + 18 if j == 0 else l + w / 2,
                yy,
                v,
                fs if i else header_size,
                tone,
                i == 0 or j == 0 or i - 1 in em,
                "left" if j == 0 else "mid",
                w - 28,
            )
            l += w
    return top + band + len(rows) * height


def metric(d, r, m, rule="best", kind="all", pr="all", s="fixed"):
    return d["static"][r, m, s, rule, kind, pr]


def overview(d):
    teach = d["teachers"]
    header(
        1,
        "정적 평가",
        "학습 후보를 늘리자 외력 여유가 커지고 시연 위치에서 멀어졌다",
        "11월 27일 A·B에서 학습하고 C의 검증 ρ로 모델을 골랐다. 12월 9일 A는 같은 가구를 조립한 다른 날짜의 시연 1편이다.",
    )
    for ix, r in enumerate(RADII):
        x = 77 + ix * 903
        v = d["validation"][str(r)]
        text(x, 319, f"HOT3D {r} mm 모델에서 시작", 31, BLUE, True)
        before = metric(d, r, "before")
        seq = []
        for m in METHODS:
            h = metric(d, r, m)
            short = {
                "before": "파인튜닝 전",
                "rho": "1차 학습",
                "mined": "후보 추가",
                "margin": "추가 + 완화",
            }[m]
            seq.append(
                [
                    short,
                    num(v["means"][m]["score"]),
                    num(h["rho"]),
                    f"{h['max_mm']:.1f}",
                    pct(h["near"]),
                ]
            )
        table(
            x,
            370,
            [205, 145, 143, 180, 187],
            ["학습 설정", "검증 ρ", "평가 ρ", "거리 (mm)", "10 mm 내 지지"],
            seq,
            [3],
            height=77,
            fs=27,
        )
        h = metric(d, r, "margin")
        delta = h["rho"] / before["rho"] - 1
        text(x, 795, f"평가 ρ   +{pct(delta)}", 34, GREEN, True)
        text(
            x + 859,
            795,
            f"평균 거리   +{h['max_mm'] - before['max_mm']:.1f} mm",
            29,
            ORANGE,
            True,
            "end",
        )
        text(
            x,
            858,
            f"학습 전보다 ρ 상승  {h['up']}조건     하락  {h['down']}조건     동일  {h['tie']}조건",
            25,
            MUTED,
        )
    g.box(77, 910, 1766, 92, LIGHT)
    text(
        101,
        956,
        f"1차 학습 후보 {teach['base']:,}개에 {teach['total'] - teach['base']:,}개를 더했다. ‘추가 + 완화’는 같은 {teach['total']:,}개를 쓰고 거리 계수를 2에서 0.4로 낮췄다.",
        27,
        INK,
        True,
        w=1710,
    )
    foot(
        "평가 ρ는 기본 표면 106조건에서 최대 8개 후보의 최댓값을 시드 3·17·37에 걸쳐 평균했다. 고정 하중은 −Z 방향 1 N이고 지지 실패는 0이다.",
        "거리에는 각 팁에서 담당 손 접점까지의 최단 거리 중 가장 큰 값을 썼다. 10 mm 내 지지는 모든 팁이 10 mm 안에 있고 하중도 지지한 비율이다.",
    )


def gain(d):
    header(
        2,
        "네트워크 출력과 물리 검증",
        "네트워크가 한 번에 고른 조합에서도 ρ가 올랐다",
        "같은 입력에서 네트워크의 단일 예측과 후보 탐색 결과를 분리했다. 정적 ρ가 높을수록 함께 견딜 수 있는 세 축의 추가 힘이 크다.",
    )
    for j, r in enumerate(RADII):
        x = 77 + 903 * j
        text(x, 319, f"{r} mm 모델   ·   106조건 평균 ρ", 31, INK, True)
        for i, (rule, cap) in enumerate(
            [("greedy", "단일 예측"), ("first", "빔 1순위"), ("best", "최대 ρ")]
        ):
            y = 408 + i * 101
            text(x, y, cap, 26, INK, True)
            for k, m in enumerate(["before", "margin"]):
                v = metric(d, r, m, rule)["rho"]
                w = v * 142
                t = y - 18 + k * 37
                g.box(x + 182, t - 12, w, 24, COLORS[m])
                text(x + 195 + w, t, num(v), 24, COLORS[m], True)
        for i, m in enumerate(["before", "margin"]):
            g.box(x + 182 + 246 * i, 679, 18, 18, COLORS[m])
            text(x + 213 + 246 * i, 688, NAMES[m], 22, COLORS[m], True)
    rows = []
    for p in ["PPP", "PPPP"]:
        for kind in ["top", "leg"]:
            vals = []
            for r in RADII:
                a, b = (metric(d, r, m, "best", kind, p) for m in ["before", "margin"])
                vals.extend(
                    [f"{num(a['rho'])}  →  {num(b['rho'])}", f"{a['max_mm']:.1f}  →  {b['max_mm']:.1f}"]
                )
            rows.append([("상판" if kind == "top" else "다리") + f"   {len(p)}점", a["n"], *vals])
    table(
        77,
        741,
        [215, 110, 362, 354, 361, 364],
        [
            "부품과 점 수",
            "조건",
            "10 mm 모델  ·  ρ",
            "10 mm 모델  ·  거리 (mm)",
            "30 mm 모델  ·  ρ",
            "30 mm 모델  ·  거리 (mm)",
        ],
        rows,
        height=53,
        band=58,
        fs=24,
        header_size=22,
    )
    foot(
        "단일 예측은 순서대로 한 조합을 고른 결과다. 빔 1순위는 네트워크 확률이 가장 높은 조합, 최대 ρ는 같은 4개 또는 8개 조합을 물리 검증한 결과다.",
        "모델 선택에 쓰지 않은 12월 9일 자료로 비교했다. 1차 성적을 보고 후보 추가를 설계했으므로 이 비교에서 새 물체나 새 작업의 성능을 추정할 수 없다.",
    )


def budget(d):
    header(
        3,
        "접촉 거리 분석",
        "시연 가까이에 지지 가능한 후보가 얼마나 남았나?",
        "거리 기준을 만족하는 후보만 먼저 골라 ρ를 비교했다. 해당 후보가 없을 때 제한을 푸는 경우와 0점으로 처리하는 경우를 나눴다.",
    )
    text(77, 319, "30 mm 모델   ·   기본 표면   ·   10 mm 이내에서 하중 지지", 30, INK, True)
    rows = []
    for m in ["before", "rho", "mined", "margin", "half"]:
        q = next(
            z
            for z in d["distances"]
            if (z["method"], z["max_distance_mm"], z["radius"], z["surface"]) == (m, 10, 30, "fixed")
        )
        rows.append(
            [
                NAMES[m],
                str(q["network_passes"]) + "회",
                f"{q['eligible']} / {q['denominator']}",
                pct(q["fraction"]),
                num(q["rho_unconstrained"]),
                num(q["rho_allow_fallback"]),
                num(q["rho_zero_if_missing"]),
            ]
        )
    table(
        77,
        370,
        [344, 158, 193, 191, 282, 307, 291],
        [
            "후보를 낸 모델",
            "추론 횟수",
            "후보 확보",
            "확보율",
            "거리 제한 없는 ρ",
            "없으면 제한을 푼 ρ",
            "없으면 0점인 ρ",
        ],
        rows,
        [3],
        height=67,
        band=65,
        fs=27,
    )
    text(77, 835, "같은 물리 검사 횟수로 두 모델의 후보를 함께 평가한 탐색적 분석", 31, BLUE, True)
    text(
        77,
        903,
        "1차 모델과 후보 추가·거리 완화 모델에서 확률순으로 2개씩 또는 4개씩 가져왔다. 물리 검사는 그대로지만 네트워크는 두 번 쓴다.",
        26,
        INK,
        w=1761,
    )
    text(
        77,
        965,
        "저장된 후보를 사용한 후속 분석이다. 6쪽에서 시연 근처의 조합을 우선한 뒤 실제 부품 무게를 적용한 MuJoCo 시험 결과를 비교한다.",
        26,
        INK,
        w=1761,
    )
    foot(
        "분모는 같은 106조건을 세 시드로 반복한 318건이다. 확보율은 모든 팁이 시연 10 mm 안에 있으면서 1 N을 지지할 후보가 하나라도 있는 비율이다.",
        "30 mm는 HOT3D 학습 후보를 찾은 반경이다. 이 표에서 10 mm는 이미 예측한 조합에 별도로 적용한 거리 기준이다.",
    )


def dynamic(d, r, m, part="leg", policy="five", pr="all"):
    return d["dynamic"][r, m, part, pr, policy]


def sim(d):
    header(
        4,
        "MuJoCo 외력 시험",
        "실제 부품 무게에서 여섯 방향으로 5 N씩 밀어 본 결과",
        "팁이 접근할 수 있는 표면에서 ρ가 최대인 조합을 썼다. 각 방향에서 물체 자세를 초기화하고 힘을 가하는 2초 시험을 따로 실행했다.",
    )
    seq = []
    for r, m in [(r, m) for r in RADII for m in METHODS]:
        f, b = (dynamic(d, r, m, policy=pol) for pol in ["five", "balanced"])
        t = dynamic(d, r, m, "top")
        seq.append(
            [
                f"{r} mm    {NAMES[m]}",
                f"{f['passed']} / {f['trials']}",
                pct(f["rate"]),
                pct(f["full_rate"]),
                pct(f["near_rate"]),
                pct(b["rate"]),
                pct(t["rate"]),
            ]
        )
    table(
        77,
        314,
        [399, 210, 206, 227, 280, 232, 212],
        [
            "다리 시험 설정",
            "통과 횟수",
            "통과율",
            "6방향 모두",
            "10 mm 내 접점 + 통과",
            "중력 배분 시",
            "상판 통과율",
        ],
        seq,
        [3, 7],
        height=62,
        fs=25,
        band=64,
        header_size=22,
    )
    text(
        77,
        927,
        "다리 42조건 × 3개 시드 × 6방향 = 756회     /     상판 64조건 × 3개 시드 × 6방향 = 1,152회",
        29,
        INK,
        True,
    )
    text(
        77,
        985,
        "기본은 팁당 가압 5 N이다. ‘중력 배분 시’는 중력에 맞춰 접촉력을 조정한 다리 시험이다. 상판은 별도로 표시했다.",
        25,
        MUTED,
    )
    foot(
        "이동 10 mm·회전 10° 이내, 0.3초 이후와 마지막 0.2초 각각 동시 접촉률 80% 이상, 팁당 10 N 이하와 충돌 여부를 검사했다. 팔의 도달성은 제외했다.",
        "‘6방향 모두’는 여섯 방향 전부를 통과한 비율이다. ‘10 mm 내 접점 + 통과’는 접점이 시연에서 10 mm 이내이면서 외력 시험까지 통과한 비율이다.",
    )


def axes(d):
    header(
        5,
        "MuJoCo 방향별 비교",
        "다리의 어느 방향에서 결과가 달라졌나?",
        "다리만 비교했다. 같은 키프레임과 부품, 팁 수, 시드에서 파인튜닝 전과 후보 추가·거리 완화 모델의 통과 여부를 짝지었다.",
    )
    for i, r in enumerate(RADII):
        x = 77 + 903 * i
        text(x, 321, f"{r} mm 모델   ·   각 방향 126회", 31, INK, True)
        a = dynamic(d, r, "before")
        b = dynamic(d, r, "margin")
        require(a["seed_cases"] == 126 == b["seed_cases"], "Wrong counts")
        for j, (ax, label) in enumerate(zip(AXES, ["+X", "−X", "+Y", "−Y", "+Z", "−Z"], strict=True)):
            y = 408 + j * 77
            text(x, y, label, 28, INK, True)
            for k, (v, col) in enumerate([(a, BLUE), (b, GREEN)]):
                t = y - 13 + k * 26
                g.box(x + 88, t - 9, 498, 18, LIGHT)
                g.box(x + 88, t - 9, 498 * v[ax] / 126, 18, col)
            text(x + 765, y, f"{a[ax]}  →  {b[ax]}", 26, INK, True, "end")
            diff = b[ax] - a[ax]
            text(
                x + 850,
                y,
                f"{diff:+d}" if diff else "0",
                24,
                GREEN if diff > 0 else RED if diff < 0 else MUTED,
                True,
                "end",
            )
        g.box(x, 856, 858, 122, LIGHT)
        text(
            x + 21,
            892,
            f"통과율   {pct(a['rate'])}   →   {pct(b['rate'])}      ({100 * (b['rate'] - a['rate']):+.1f}%p)",
            28,
            INK,
            True,
        )
        text(
            x + 21,
            944,
            f"실패에서 통과로   {b['gained']}회         통과에서 실패로   {b['lost']}회",
            25,
            MUTED,
        )
    foot(
        "파란색은 학습 전, 녹색은 추가 학습 후다. 각 방향은 다리 42조건에 시드 3·17·37을 적용했다. 같은 시연을 여러 번 시험한 결과다.",
        "영상은 기존에 고른 +Y 방향 K06 4점, K07 3점, K04 4점을 그대로 재현한다. 각 장면에서 팁당 5 N으로 누르고 최대 5 N의 외력을 가했다.",
    )


def constrained_summary(d):
    from .s1_assessment import ROOTS, check, digest, loadcsv, read, verify_path
    from .s1_near_force import METHODS2, OUT, PROTOCOL, TRIALS

    report = read(OUT / "summary.json")
    verify_path(OUT / "trials.json", report["trials"])
    trials = read(OUT / "trials.json")
    verify_path(PROTOCOL, trials["protocol"])
    verify_path(TRIALS, trials["sha256"])
    verify_path(OUT / "observations.csv", report["detail"])
    require(
        report["references"] == [digest(f / "force/summary.json") for f in ROOTS], "Trials have changed"
    )
    cc = {
        (z["radius"], z["method"]): z
        for z in d["distances"]
        if z["surface"] == "clear" and z["max_distance_mm"] == 10
    }
    by = {}
    for row in loadcsv(OUT / "summary.csv", report["summary"]):
        r, m, k, p, pol = int(row["radius"]), row["method"], row["kind"], row["profile"], row["policy"]
        part = r, m, k, p, pol
        require(part not in by, "Repeated group")
        if k == p == "all":
            check(float(row["rho"]), cc[r, m]["rho_allow_fallback"])
            check(float(row["near"]), cc[r, m]["fraction"])
        if m in METHODS:
            h = metric(d, r, m, "near", k, p, "clear")
            check(float(row["rho"]), h["rho"])
            check(float(row["near"]), h["near"])
            check(float(row["max_mm"]), h["max_mm"])
        by[part] = row
    require(len(by) == len(METHODS2) * 2 * 3 * 3 * 2, "Incomplete local replay")
    return by


def constrained(d):
    results = constrained_summary(d)
    header(
        6,
        "근접 후보 우선 선택   ·   탐색적 분석",
        "시연에서 10 mm 이내인 후보를 먼저 고르면 어떻게 달라지나?",
        "다리 42조건에서 팁당 가압 5 N을 사용했다. 시연 근처에서 1 N 하중을 지지하는 조합이 있을 때는 그 안에서 ρ가 가장 큰 조합을 썼다.",
    )
    for j, r in enumerate(RADII):
        x = 77 + 903 * j
        text(x, 318, f"{r} mm 모델  ·  접근 가능 표면", 31, INK, True)
        a = []
        for m in ["before", "rho", "mined", "margin", "half"]:
            v = results[r, m, "leg", "all", "five"]
            legend = {
                "before": "학습 전",
                "rho": "1차 학습",
                "mined": "후보 추가",
                "margin": "추가 + 완화",
                "half": "절반씩",
            }[m]
            a.append(
                [
                    legend,
                    num(float(v["rho"])),
                    pct(float(v["near"])),
                    pct(float(v["pass_rate"])),
                    pct(float(v["near_rate"])),
                ]
            )
        table(
            x,
            378,
            [212, 112, 168, 165, 204],
            ["모델", "정적 ρ", "근접 지지", "외력 통과", "두 기준 충족"],
            a,
            [3],
            height=68,
            band=61,
            fs=25,
            header_size=22,
        )
    text(77, 849, "두 기준을 함께 충족하려면", 31, BLUE, True)
    text(
        77,
        912,
        "배정된 모든 팁이 시연 10 mm 이내에 있고, 해당 외력 방향에서 자세 유지와 접촉 및 힘 조건을 모두 통과해야 한다.",
        26,
        INK,
        w=1761,
    )
    text(
        77,
        974,
        "‘절반씩’은 1차 모델과 추가·완화 모델의 후보 수를 같게 배정한 경우다. 두 모델이 낸 예측 중 같은 접촉 조합은 같은 시험을 재사용했다.",
        25,
        INK,
        w=1761,
    )
    foot(
        "근접 후보가 없는 경우 전체 후보에서 최대 ρ를 선택했다. 근접 지지는 126건, 외력 통과와 두 기준 충족은 756회의 방향별 시험을 기준으로 계산했다.",
        "12월 9일 결과를 본 뒤 정한 방법이다. 다른 시연에서의 검증이 필요하다. 상판 및 중력 배분 결과도 evaluation/s1_near/summary.csv에 기록했다.",
    )


def highlights(d):
    # Four comparable operating points, reported in the same order as the plan.
    g.box(0, 0, W, H, WHITE)
    g.box(0, 0, W, 11, INK)
    text(
        77, 63, "개선 파이프라인     /     12월 9일 S1A2     /     라운드팁 3개와 4개", 24, GREEN, True
    )
    text(1840, 63, "HOT3D 30 mm 초기 모델     ·     시드 3·17·37", 23, MUTED, True, "end")
    text(77, 140, "후보를 늘린 뒤 다리가 수평 외력을 더 잘 견뎠다", 51, INK, True)
    text(
        77,
        214,
        "같은 네트워크에 학습용 접점 조합 26,090개를 더했다. 시연 위치까지의 거리 계수는 마지막 실험에서만 2에서 0.4로 낮췄다.",
        27,
        MUTED,
        w=1760,
    )
    g.path([(77, 258), (1843, 258)], INK, 2)

    def records(m):
        v = metric(d, 30, m)
        sim = dynamic(d, 30, m)
        horiz = sum(sim[k] for k in AXES[:4])
        return v["rho"], horiz / (4 * sim["seed_cases"]), sim["rate"], v["near"]

    values = {m: records(m) for m in METHODS}
    for j, (title, note, scale) in enumerate(
        [
            ("평균 외력 여유 ρ", "전체 106조건  ·  기본 표면  ·  기준 하중 1 N", 4.0),
            ("수평 4방향 통과율", "다리 42조건  ·  ±X, ±Y  ·  총 504회", 1.0),
            ("6방향 통과율", "다리 42조건  ·  ±X, ±Y, ±Z  ·  총 756회", 1.0),
            ("시연 10 mm 이내 지지율", "전체 106조건  ·  1 N 지지 및 모든 팁이 10 mm 이내", 1.0),
        ]
    ):
        x = 77 + 903 * (j % 2)
        y = 319 + 365 * (j // 2)
        text(x, y, title, 32, INK, True)
        text(x, y + 48, note, 23, MUTED, w=856)
        for i, m in enumerate(METHODS):
            yy = y + 108 + 53 * i
            v = values[m][j]
            tone = ORANGE if j == 3 and i >= 2 else COLORS[m]
            text(x, yy, ["파인튜닝 전", "1차 학습", "후보 추가", "추가 + 완화"][i], 24, INK, True)
            g.box(x + 180, yy - 13, 518, 26, LIGHT)
            g.box(x + 180, yy - 13, 518 * v / scale, 26, tone)
            text(x + 820, yy, num(v) if not j else pct(v), 27, tone, True, "end")
    g.path([(960, 300), (960, 977)], LINE, 1.8)
    g.path([(77, 625), (1843, 625)], LINE, 1.8)
    a, b = metric(d, 30, "before"), metric(d, 30, "margin")
    f = dynamic(d, 30, "margin", "top")
    g.box(77, 1008, 1766, 78, LIGHT)
    text(
        102,
        1047,
        f"조건별 최대 거리의 평균은 {a['max_mm']:.1f} mm에서 {b['max_mm']:.1f} mm로 늘었다. 상판은 6방향 시험 {f['trials']:,}회 중 {f['passed']}회 통과했다.",
        27,
        INK,
        True,
        w=1710,
    )
    text(
        77,
        1131,
        "MuJoCo는 접근 가능한 표면과 실제 무게를 썼다. 팁마다 5 N으로 누른 뒤 질량중심에 최대 5 N을 가했다. 같은 물체를 다룬 한 시연의 결과다.",
        23,
        MUTED,
        w=1760,
    )


def draw_highlights(d):
    img = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    g.c = cairo.Context(img)
    highlights(d)
    img.write_to_png(str(BASE / "s1-revised-highlights.png"))
    img.finish()
    out = cairo.PDFSurface(str(BASE / "s1-revised-highlights.pdf"), W * 0.5, H * 0.5)
    g.c = cairo.Context(out)
    g.c.scale(0.5, 0.5)
    highlights(d)
    g.c.show_page()
    out.finish()


def gravity_page(d):
    stats = {q["kind"]: q for q in d["gravity"] if q["method"] == "margin30" and q["policy"] == "five"}
    t, b = stats["top"], stats["leg"]
    require(t["early"] == t["n"] and t["last"] < 0.1 and b["held"] == b["n"], "Updated gravity result")
    header(
        7,
        "상판 실패 원인 점검",
        "상판은 외력을 가하기 전에 자세 기준을 벗어났다",
        "30 mm 후보 추가·거리 완화 모델에서 팁당 5 N으로 누른 경우다. 외력이 시작되는 0.75초까지 같은 시험의 여섯 방향을 한 번으로 셌다.",
    )
    rows = []
    for k in ["leg", "top"]:
        q = stats[k]
        rows.append(
            [
                "다리" if k == "leg" else "상판",
                f"{q['mass_kg']:.3f} kg",
                f"{q['weight_n']:.2f} N",
                q["n"],
                f"{q['gravity_lp']} / {q['n']}",
                f"{q['held']} / {q['n']}",
            ]
        )
    table(
        77,
        313,
        [213, 239, 260, 244, 395, 415],
        ["부품", "질량", "무게", "조건 × 시드", "실제 무게에서 정적 지지", "외력 직전까지 자세 유지"],
        rows,
        [0],
        height=78,
        band=68,
        fs=29,
    )
    text(77, 603, "상판이 처음으로 이동 10 mm 또는 회전 10°를 넘은 시각", 31, INK, True)

    def project(s):
        return 127 + s * 2040

    g.box(project(0.75), 712, project(0.83) - project(0.75), 41, "#FCECE7")
    g.path([(project(0), 740), (project(0.83), 740)], INK, 3)
    for i in range(9):
        xx = project(i / 10)
        g.path([(xx, 740), (xx, 756)], INK, 2)
        text(xx, 793, f"{i / 10:.1f}초", 23, MUTED, False, "mid")
    g.box(project(t["first"]), 710, project(t["last"]) - project(t["first"]), 32, ORANGE)
    g.path([(project(0.75), 675), (project(0.75), 758)], RED, 3)
    text(project(0.75), 652, "외력 시작   0.75초", 25, RED, True, "mid")
    text(
        project(t["first"]),
        674,
        f"상판 192건    {t['first'] * 1000:.1f} ~ {t['last'] * 1000:.1f} ms",
        27,
        ORANGE,
        True,
    )
    g.box(77, 864, 1765, 124, LIGHT)
    text(
        104,
        901,
        "학습 시 기준 하중은 1 N이다. 같은 접점을 실제 무게로 다시 계산하면 상판 192건 중 3건만 정적 지지가 가능했다.",
        27,
        INK,
        True,
        w=1708,
    )
    text(
        104,
        951,
        "실제 조립에 쓸 접점을 고르려면 부품 무게와 질량중심을 반영하고, 힘을 올리는 동안에도 물체를 지지하는지 확인해야 한다.",
        24,
        MUTED,
        w=1708,
    )
    foot(
        "정적 지지는 평형을 만족하는 힘이 있는지 계산한다. MuJoCo의 자세 유지에는 초기 접촉과 가압 중 움직임까지 포함된다.",
        "모든 방향의 가압 전 기록이 같은지 확인했다. 이 결과는 사용 중인 가상 팁, 힘 상한과 제어 방식에 한정되며 원인을 물체 무게 하나로 단정할 수 없다.",
    )


def report(static_preview=False):
    data = build(not static_preview, export=True)
    if not static_preview:
        draw_highlights(data)
    out = BASE if not static_preview else BASE.parent / ".network-tmp"
    out.mkdir(parents=True, exist_ok=True)
    pdf = cairo.PDFSurface(str(out / "s1-revised.pdf"), W * 0.5, H * 0.5)
    pdf.set_metadata(cairo.PDF_METADATA_TITLE, "개선 파이프라인  /  S1 파인튜닝 후보 추가 실험")
    pages = [
        ("s1-revised", "정적 비교", overview),
        ("s1-revised-network", "네트워크 출력", gain),
        ("s1-revised-locality", "접점과의 거리", budget),
    ]
    if not static_preview:
        pages += [
            ("s1-revised-force", "외력 시험", sim),
            ("s1-revised-axes", "방향별 결과", axes),
            ("s1-revised-near-force", "근접 후보 외력 시험", constrained),
            ("s1-revised-gravity", "외력 전 자세 유지", gravity_page),
        ]
    for i, (fname, cap, func) in enumerate(pages, 1):
        img = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        g.c = cairo.Context(img)
        func(data)
        img.write_to_png(str(out / (fname + ".png")))
        img.finish()
        g.c = cairo.Context(pdf)
        g.c.scale(0.5, 0.5)
        func(data)
        pdf.add_outline(cairo.PDF_OUTLINE_ROOT, cap, "page=" + str(i), cairo.PDFOutlineFlags(0))
        g.c.show_page()
    pdf.finish()
    print(out / "s1-revised.pdf", len(pages))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--static-preview", action="store_true")
    report(cli.parse_args().static_preview)
