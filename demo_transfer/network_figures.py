"""Paired decoder, proximity and physical-test results from audited CSV files."""

import argparse
from statistics import fmean
from math import isclose
from . import night_figures as n
from . import condex_figures as g
from .common import digest, save_json
from .night_figures import (
    BASE,
    C,
    A,
    B,
    INK,
    PALE,
    PAPER,
    LINE,
    MUTED,
    NOTE,
    NEG,
    TINT,
    W,
    txt,
    box,
    line,
    footer,
    heading,
    row,
    head,
    page,
    data,
    select,
    stat,
    fmt,
    bar,
    save,
)

SAMPLE = "sampling/refined"
REF = "refined/results"
NEAR = "distance/refined"
LOCAL = "sampling/local"
SEEDS = (3, 17, 37)
METHODS = ["frozen_original", "original_refined", "ahead_refined", "axis_refined"]
LABELS = ["배포 원본", "원본 재학습", "힘 분배", "힘 분배 + 회전축"]
COLOR = [A, n.GRAY, n.WARM, B]


def f(r, key="rho"):
    return float(r[key])


def score(r, key="rho"):
    return f"{f(r,key):.3f}"


def trial_pairs(ds):
    outputs = []
    for folder in ["frozen"] + [f"seed{s}_refined" for s in SEEDS]:
        path = C / "sampling/runs" / folder / (ds + "-trials.csv")
        info = data(path.parent / (ds + "-audit.json"))
        source = data(path)
        if info["outcomes"] != digest(path):
            raise ValueError("Unverified outcomes")
        model = "original" if folder == "frozen" else "axis"
        d = {}
        for v in source:
            if v["policy"] != "ranked" or v["model"] != model:
                continue
            key = v["id"], v["profile"]
            if int(v["budget"]) != 8 or key in d:
                raise ValueError("Unmatched budget")
            d[key] = f(v)
        outputs.append(d)
    if not all(set(v) == set(outputs[0]) for v in outputs):
        raise ValueError("Mismatched sample")
    return [(k, outputs[0][k], fmean(v[k] for v in outputs[1:])) for k in sorted(outputs[0])]


def scatter(x, ds, title):
    pts = trial_pairs(ds)
    d = select(
        C / SAMPLE / "deltas.csv",
        dataset=ds,
        policy="ranked",
        metric="rho",
        baseline="frozen_original",
        candidate="axis_refined",
    )
    a, b = f(d, "baseline_value"), f(d, "value")
    if (
        int(d["n"]) != len(pts)
        or not isclose(a, fmean(q[1] for q in pts))
        or not isclose(b, fmean(q[2] for q in pts))
        or int(d["higher"]) != sum(v > u + 1e-8 for _, u, v in pts)
    ):
        raise ValueError("Unpaired points")
    txt(x, 273, title, 31, INK, True)
    txt(x + 691, 273, str(len(pts)) + "조건", 24, NOTE, False, "rm")
    txt(x, 336, f"{a:.3f}   →   {b:.3f}", 40, B, True)
    txt(x + 691, 336, f"{100*(b/a-1):+.1f}%", 40, B, True, "rm")
    cap = 12 if ds == "fixed" else 10
    left = x + 80
    bottom = 911
    scale = 486 / cap
    tx = lambda z: round(left + z * scale)
    ty = lambda z: round(bottom - z * scale)
    txt(left - 15, 390, "개선 파이프라인 ρ", 20, INK, True)
    for k in range(0, cap + 1, 2):
        line(tx(k), ty(0), tx(k), ty(cap), LINE, 1)
        line(tx(0), ty(k), tx(cap), ty(k), LINE, 1)
        txt(tx(k), bottom + 27, str(k), 19, NOTE, False, "mm")
        txt(left - 18, ty(k), str(k), 19, NOTE, False, "rm")
    line(tx(0), ty(0), tx(cap), ty(cap), MUTED, 2)
    line(tx(0), ty(0), tx(cap), ty(0), INK, 2)
    line(tx(0), ty(0), tx(0), ty(cap), INK, 2)
    txt(tx(cap), bottom + 61, "ConDexScale 원본 ρ", 21, INK, True, "rm")
    txt(left + 16, ty(cap) + 31, "새 모델 우세", 21, B, True)
    txt(tx(cap) - 13, bottom - 24, "원본 우세", 21, NEG, True, "rm")
    for (_, p), u, v in sorted(pts, key=lambda r: r[2] < r[1]):
        if not 0 <= min(u, v) <= max(u, v) <= cap:
            raise ValueError("Outside axes")
        col = B if v > u + 1e-8 else NEG if u > v + 1e-8 else NOTE
        x1, y1 = tx(u), ty(v)
        bounds = (x1 - 4, y1 - 4, x1 + 4, y1 + 4)
        if p == "PPP":
            g.dr.ellipse(bounds, fill=col)
        else:
            g.dr.rectangle(bounds, outline=col, width=2)
    txt(x, 1026, f"개선  {d['higher']}     동일  {d['tied']}     하락  {d['lower']}", 24, INK, True)
    if ds == "fixed":
        info = f"세션 하나씩 제외한 차이   +{f(d,'leave_one_out_min'):.3f} ~ +{f(d,'leave_one_out_max'):.3f}"
    else:
        info = f"32개 시퀀스 재표집 95% 구간   +{f(d,'seq025'):.3f} ~ +{f(d,'seq975'):.3f}"
    txt(x, 1071, info, 22, NOTE)
    txt(x, 1116, "세 시드에서 모두 개선된 조건     " + d["higher_each_seed"] + "건", 22, B, True)


def summary():
    page(
        1,
        "CONDEXSCALE   /   고정 그룹   •   128개 생성, 8개 검사",
        "같은 조건에서 정적 외력 여유가 얼마나 커졌나",
        "원본 Net1의 그룹과 허용 영역을 고정하고 같은 평가기로 8개 조합을 검사했습니다. 점 하나는 같은 부품과 접촉 수의 비교입니다.",
    )
    scatter(78, "val", "HOT3D 한 손 검증")
    scatter(868, "fixed", "우리 시연 S1")
    line(818, 257, 818, 1138, LINE, 2)
    footer(
        "● 3점     □ 4점     /     개선 파이프라인은 정답 위치를 최적화한 회전축 모델의 시드 3개 평균입니다. 대각선 위가 개선된 조건입니다.",
        "명목 하중 1 N, 마찰계수 0.6, 팁별 한도 10 N입니다. S1에서 새 모델이 지지와 시연 10 mm를 함께 만족한 경우는 평균 2건입니다.",
    )
    return save("network-paired")


def mechanism():
    page(
        2,
        "DECODER   /   지도 신호와 네트워크 구조",
        "정답을 바꾼 효과와 네트워크를 바꾼 효과",
        "재학습한 세 구조에는 같은 정답, 시드 3개, 24에포크를 적용했습니다. 한 손 검증에서 빔 4개의 평균 ρ로 체크포인트를 선택했습니다.",
    )
    heading(268, "같은 빔 폭 4에서 얻은 평균 ρ", "왼쪽은 기존 정답, 오른쪽은 위치를 최적화한 정답")
    xs = [86, 576, 840, 1100, 1435]
    head(338, xs, ["구조", "HOT3D 기존", "HOT3D 최적화", "S1 기존", "S1 최적화"])
    for i, m in enumerate(("original", "ahead", "axis")):
        vals = []
        for ds in ["val", "fixed"]:
            for name in [m, m + "_refined"]:
                vals.append(score(stat(ds, name, REF)))
        row(411 + i * 62, xs, [LABELS[i + 1], *vals], COLOR[i + 1], 28, True)
    line(65, 584, W - 65, 584)
    heading(
        639,
        "회전축 정보를 추가했을 때의 변화",
        "HOT3D 한 손 321조건   /   같은 정답을 쓴 힘 분배 모델 대비",
    )
    xs = [86, 745, 1030, 1385]
    head(707, xs, ["학습 정답과 선택 방법", "평균 변화", "개선 조건 수", "95% 구간"])
    for i, (label, folder, prior, tag, mode) in enumerate(
        [
            ("기존 정답  ·  빔 4", "mechanics", "ahead", "axis", "beam"),
            ("최적화 정답  ·  빔 4", REF, "ahead_refined", "axis_refined", "beam"),
            ("최적화 정답  ·  128개 중 8개", SAMPLE, "ahead_refined", "axis_refined", "ranked"),
        ]
    ):
        d = select(
            C / folder / "deltas.csv",
            dataset="val",
            policy=mode,
            baseline=prior,
            candidate=tag,
            metric="rho",
        )
        v, a, b = [f(d, k) for k in ("delta", "seq025", "seq975")]
        row(
            778 + i * 65,
            xs,
            [label, f"{v:+.3f}", d["higher"], f"{a:+.3f}  ~  {b:+.3f}"],
            B if a > 0 else INK,
            25,
            a > 0,
        )
    t = data(C / "refined/targets.json")["stats"][0]
    box(65, 976, W - 65, 1128, TINT)
    txt(
        92,
        1024,
        f"훈련 정답의 조건별 최고 ρ 평균    {t['best_before']:.3f}   →   {t['best_after']:.3f}      /      {t['n']:,}건 중 {t['improved']:,}건 개선",
        28,
        B,
        True,
    )
    txt(
        92,
        1080,
        "빔 4에서 정답 최적화 효과는 컸고, 최적화 이후 회전축을 추가한 효과의 구간에는 0이 포함됐습니다.",
        25,
        INK,
    )
    footer(
        "정답 최적화는 훈련용 조합을 한 점씩 바꿔 가며 ρ가 높아지는 위치를 찾았습니다. 훈련에 사용한 정답 개수는 10,708개로 같습니다.",
        "95% 구간은 검증 시퀀스를 복원 추출한 결과입니다. 검증으로 학습 시점을 선택했으므로 독립 테스트에서의 재현 여부는 열려 있습니다.",
    )
    return save("network-ablation")


def transfer():
    page(
        3,
        "CANDIDATE SELECTION   /   시연과의 거리",
        "가까운 점을 먼저 고르면 어떤 변화가 생기나",
        "S1에서 제안 128개 중 8개를 검사했습니다. 시연의 손 부위와 접촉점 사이 거리가 모두 10 mm 이내이고 1 N을 지지하면 근접 성공입니다.",
    )
    heading(264, "우리 시연 399조건", "기본 표면에서 10 mm 이내 배정이 가능한 조건은 최대 210건")
    xs = [85, 604, 906, 1160, 1455]
    head(331, xs, ["선택 규칙", "디코더", "평균 ρ", "근접 성공", "거리 반영 ρ"])
    for j, (caption, policy, plain) in enumerate(
        [
            ("ρ 최대", "ranked", True),
            ("근접 2개 우선", "reserve", True),
            ("절반 근접 추출 · 4개 우선", "reserve", False),
        ]
    ):
        for i, m in enumerate(("frozen_original", "axis")):
            lab = m + ("_plain" if plain else "")
            r = stat("fixed", lab, LOCAL, policy)
            y = 399 + 146 * j + i * 59
            if j == 2 and i == 1:
                box(65, y - 27, W - 65, y + 27, TINT)
            row(
                y,
                xs,
                [
                    caption if i == 0 else "",
                    ("배포 원본", "개선 파이프라인")[i],
                    score(r),
                    fmt(r["near"]),
                    score(r, "joint_rho"),
                ],
                (A, B)[i],
                25,
                True,
            )
        line(65, 501 + 146 * j, W - 65, 501 + 146 * j)
    heading(847, "같은 절반 근접 추출 규칙을 HOT3D 한 손 검증에 적용", "321조건")
    for i, m in enumerate(("frozen_original", "axis")):
        r = stat("val", m, LOCAL, "reserve")
        y = 910 + i * 66
        txt(89, y, ("배포 원본", "개선 파이프라인")[i], 25, (A, B)[i], True)
        bar(287, y, 704, f(r), 3.5, (A, B)[i], score(r))
        txt(1170, y, f"근접 성공   {fmt(r['near'])} / 321", 25, (A, B)[i], True)
    box(65, 1041, W - 65, 1134, TINT)
    txt(
        88,
        1088,
        "근접 후보가 없으면 남은 후보에서 ρ를 최대화합니다. 거리 반영 ρ는 근접 실패 시 0을 넣고 전체 조건으로 나눕니다.",
        23,
        INK,
        True,
    )
    footer(
        "절반 근접 추출은 64개를 자유롭게 뽑고 64개는 시연 10 mm 안에서 뽑습니다. 배정 자체가 불가능하면 128개 모두 자유롭게 뽑습니다.",
        "개선 파이프라인은 최적화 정답으로 학습한 회전축 모델입니다. 10 mm 기준은 손 시연을 얼마나 따르는지 살펴보기 위한 지표입니다.",
    )
    return save("network-proximity")


def whole():
    page(
        4,
        "FULL NETWORK   /   학습한 그룹 배정과 접촉점",
        "그룹을 직접 고르면 우리 시연과 HOT3D의 순위가 달라집니다",
        "이 실험은 개선 파이프라인이 접촉 그룹도 예측합니다. 1~3쪽의 원본 Net1 고정 조건과 구별합니다. 각 모델은 장면별로 같은 수의 후보를 검사했습니다.",
    )
    heading(275, "그룹 배정 최대 2개, 배정마다 빔 폭 4", "혼합 학습은 시드 3 한 개로 비교")
    path = BASE / "architecture/axes-summary.csv"
    labels = [
        "ConDexScale 원본",
        "기존 양손 모델",
        "혼합 학습",
        "혼합 + 회전축",
        "혼합 + 회전축 + 거리 손실",
    ]
    methods = ["original", "prn_stats", "one_rho", "one_axis", "one_axis_metric"]
    colors = [A, NOTE, NOTE, B, B]
    xs = [84, 650, 896, 1108, 1280, 1465]
    head(342, xs, ["모델", "HOT3D 양손 ρ", "한 손 ρ", "S1 ρ", "S1 지지", "지지와 10 mm"])
    for j, (name, key) in enumerate(zip(labels, methods)):
        vals = []
        for ds in ("both", "hot3d_val", "fixed"):
            if ds == "both" and key == "original":
                vals.append("—")
                continue
            r = select(path, dataset=ds, policy="beam_best", model=key, kind="all", profile="all")
            vals.append(score(r, "avg_rho"))
        row(
            414 + 63 * j,
            xs,
            [name, *vals, r["feasible"], r["near_feasible"]],
            colors[j],
            25,
            key in ("original", "one_axis_metric", "one_axis"),
        )
    line(65, 722, W - 65, 722)
    heading(
        778,
        "S1에서 첫 예측 하나만 물리적으로 검사한 경우",
        "접촉 그룹과 대표점 모두 가장 높은 확률 순으로 선택",
    )
    for i, j in enumerate([0, 2, 3, 4]):
        y = 848 + i * 71
        r = select(
            path, dataset="fixed", model=methods[j], policy="greedy", kind="all", profile="all"
        )
        txt(85, y, labels[j], 25, colors[j], True)
        bar(570, y, 560, f(r, "avg_rho"), 1.8, colors[j], score(r, "avg_rho"))
        txt(1320, y, "지지  " + r["feasible"] + " / 399", 24, INK, True)
    footer(
        "HOT3D 검증은 양손 436조건, 한 손 321조건입니다. 배포 원본은 한 손에서만 비교했습니다. ρ는 지지 실패를 0으로 둔 평균입니다.",
        "혼합 학습은 두 손 유형의 관측을 함께 썼습니다. 마지막 실험은 거리의 단위를 실제 길이로 바꾸고 그룹별 학습 가중치도 변경했습니다.",
    )
    return save("network-end-to-end")


def dynamics():
    page(
        5,
        "MUJOCO    /    261209_S1A2    •    실물 크기",
        "정적 점수와 물체를 놓치지 않는 능력은 얼마나 일치하나",
        "손 시연에서 21개 다리 장면을 골라 3점과 4점을 배정했습니다. 총 42조건에 매번 초기 자세부터 여섯 방향으로 5 N을 가했습니다.",
    )
    heading(
        266,
        "접촉 그룹을 직접 정한 전체 네트워크",
        "4쪽의 방법   /   팁당 초기 2 N에서 5 N으로 증가",
    )
    xs = [89, 591, 713, 834, 955, 1076, 1197, 1331, 1492]
    head(338, xs, ["모델", "+X", "−X", "+Y", "−Y", "+Z", "−Z", "총 통과", "근접 통과"])
    for j, (m, label, run) in enumerate(
        [
            ("original", "ConDexScale 원본", "free"),
            ("one_rho", "혼합 학습", "adapted"),
            ("one_axis", "혼합 + 회전축", "axes"),
            ("one_axis_metric", "혼합 + 회전축 + 거리 손실", "axes"),
        ]
    ):
        r = n.force_row(m, setup="full", folder="full_axes", run=run)
        row(
            403 + j * 57,
            xs,
            [
                label,
                *[
                    fmt(r[k])
                    for k in ("px", "nx", "py", "ny", "pz", "nz", "success", "near_success")
                ],
            ],
            A if j == 0 else B if j == 3 else INK,
            24,
            j in (0, 3),
        )
    heading(673, "원본 Net1으로 그룹을 고정한 실험", "빔 4개 검사   /   학습 구조는 시드 3개 평균")
    xs = [85, 670, 950, 1225, 1450]
    head(743, xs, ["디코더", "통과 / 252", "근접 통과", "6방향 모두 / 42", "균형 제어 통과"])
    for j, (m, label, folder, setup, run) in enumerate(
        [
            ("original", "배포 원본", "directions", "fixed_group_deployed", "paired_frozen"),
            ("ahead", "힘 분배", "directions24", "fixed_group_trained", "mean"),
            ("axis", "힘 분배 + 회전축", "directions_mechanics", "fixed_group_trained", "mean"),
            (
                "axis",
                "힘 분배 + 회전축 · 정답 최적화",
                "directions_refined",
                "fixed_group_trained",
                "mean",
            ),
        ]
    ):
        a, b = [
            n.force_row(m, p=pol, setup=setup, folder=folder, run=run)
            for pol in ("five", "balanced")
        ]
        row(
            812 + j * 59,
            xs,
            [
                label,
                fmt(a["success"]),
                fmt(a["near_success"]),
                fmt(a["all_six"]),
                fmt(b["success"]),
            ],
            [A, n.WARM, B, INK][j],
            24,
            True,
        )
    box(65, 1046, W - 65, 1130, PALE)
    txt(
        85,
        1087,
        "상판 66조건에서는 이 방법들 모두 통과한 경우가 없었습니다. 다리의 방향별 결과는 force-viewer.html에서 재생할 수 있습니다.",
        23,
        INK,
        True,
    )
    footer(
        "통과하려면 이동 10 mm, 회전 10°, 팁별 수직력 10 N 한계를 지키고 모든 팁이 동시에 접촉한 시간 비율이 80% 이상이어야 합니다.",
        "근접 통과는 시연과의 거리도 10 mm 이내입니다. 균형 제어는 밀 방향을 모르고 중력에 맞춰 초기 힘을 정합니다. 실제 로봇 팔은 포함하지 않습니다.",
    )
    return save("network-push")


def matched_push():
    page(
        6,
        "MUJOCO    /    정적 지지와 동적 유지",
        "평형을 잡을 수 있어도 밀었을 때 놓칠 수 있습니다",
        "21개 다리 장면의 3점·4점 조합을 여섯 방향으로 시험했습니다. 접촉 위치를 고른 뒤 각 방향에 필요한 정적 평형도 따로 계산했습니다.",
    )
    heading(
        266,
        "빔 4개로 비교한 최적화 정답 학습 결과",
        "정적 가능과 동적 통과는 각각 252회 기준   /   시드 3개 평균",
    )
    xs = [86, 592, 808, 1018, 1230, 1445]
    head(338, xs, ["디코더", "정적 가능", "동적 통과", "정적만 가능", "힘 초과 실패", "자세 실패"])
    src = BASE / "preload" / "audit_refined" / "summary.csv"
    for j, (m, run) in enumerate(
        [("original", "paired_frozen"), ("original", "mean"), ("ahead", "mean"), ("axis", "mean")]
    ):
        r = select(src, run=run, method=m, policy="five", kind="leg", profile="all")
        row(
            405 + j * 58,
            xs,
            [
                LABELS[j],
                *[fmt(r[k]) for k in ("static_support", "strict", "static_only", "cap", "pose")],
            ],
            COLOR[j],
            25,
            True,
        )
    heading(
        669,
        "후보 128개 중 8개를 검사한 경우",
        "64개씩 자유·근접 추출   /   근접 우선은 8개 중 최대 4개를 근접 후보에 할당",
    )
    xs = [86, 580, 813, 1042, 1260, 1450]
    head(
        741,
        xs,
        [
            "디코더와 선택 방식",
            "정적 가능",
            "동적 통과",
            "근접 통과",
            "균형 제어 통과",
            "6방향 모두",
        ],
    )
    rows = []
    for j, (m, run, lab) in enumerate(
        [
            ("original_ranked", "local_frozen", "배포 원본 · ρ 최대"),
            ("axis_ranked", "mean", "회전축 모델 · ρ 최대"),
            ("original_reserve", "local_frozen", "배포 원본 · 근접 우선"),
            ("axis_reserve", "mean", "회전축 모델 · 근접 우선"),
        ]
    ):
        setup = "local_deployed" if run == "local_frozen" else "local_trained"
        a, b = [
            n.force_row(m, p=p, setup=setup, folder="local_axes", run=run)
            for p in ("five", "balanced")
        ]
        r = select(
            BASE / "preload" / "audit_local" / "summary.csv",
            run=run,
            method=m,
            policy="five",
            kind="leg",
            profile="all",
        )
        if not isclose(f(a, "success"), f(r, "strict")) or not isclose(
            f(a, "near_success"), f(r, "near_strict")
        ):
            raise ValueError("Mismatched physics counts")
        row(
            806 + j * 58,
            xs,
            [
                lab,
                *map(
                    fmt,
                    (
                        r["static_support"],
                        a["success"],
                        a["near_success"],
                        b["success"],
                        a["all_six"],
                    ),
                ),
            ],
            [A, B][j % 2],
            24,
            True,
        )
        rows.append(a)
    box(65, 1044, W - 65, 1138, TINT)
    txt(
        85,
        1091,
        "근접 우선에서 5 N을 버티고 손 시연과의 거리도 지킨 횟수는 배포 원본 "
        + fmt(rows[2]["near_success"])
        + "회, 회전축 모델 "
        + fmt(rows[3]["near_success"])
        + "회입니다.",
        24,
        INK,
        True,
    )
    footer(
        "정적 가능은 중력만 있을 때와 각 방향으로 5 N을 더했을 때 모두 평형을 이루는 경우입니다. 제어기는 밀 방향을 미리 받지 않습니다.",
        "힘 초과와 자세 실패는 초기 배치·밀기 전·간섭 검사를 통과한 뒤 순서대로 분류했습니다. 6방향 모두는 팁당 5 N에서 42조건 기준입니다.",
    )
    return save("network-held")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", action="store_true")
    opt = parser.parse_args()
    makers = [summary, mechanism, transfer, whole] + (
        [] if opt.static else [dynamics, matched_push]
    )
    n.PAGES = len(makers)
    pages = [make() for make in makers]
    path = BASE / ("network-static.pdf" if opt.static else "network-comparison.pdf")
    pages[0].save(
        path,
        "PDF",
        resolution=150,
        quality=96,
        save_all=True,
        append_images=pages[1:],
        title="개선 파이프라인 접촉점 예측 비교",
    )
    save_json(
        path.with_suffix(".json"), dict(sources=n.SOURCES, sha256=digest(path), pages=len(pages))
    )
    print(path, len(pages))


if __name__ == "__main__":
    main()
