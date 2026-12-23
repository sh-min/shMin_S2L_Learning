"""Korean study notes drawn from audited experiment tables."""

import csv, json
from functools import lru_cache
from . import condex_figures as g
from .common import ROOT, digest, save_json
from .condex_figures import (
    W,
    H,
    BASE,
    INK,
    A,
    B,
    LINE,
    NOTE,
    MUTED,
    PALE,
    PAPER,
    NEG,
    txt,
    box,
    line,
    footer,
    save,
)

C = ROOT / "runs/hot3d_study/conditional"
R = ROOT / "runs/robotiq_study/comparisons"
SOURCES = {}
PAGES = 5
GRAY = "#657987"
WARM = "#99551F"
TINT = "#e2f4ef"


@lru_cache(None)
def data(path):
    SOURCES[str(path.relative_to(ROOT))] = digest(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def select(path, **attrs):
    matches = [r for r in data(path) if all(r[k] == v for k, v in attrs.items())]
    if len(matches) != 1:
        raise ValueError((path, attrs, len(matches)))
    return matches[0]


def page(n, tag, h, s):
    g.PAGES = PAGES
    g.start(h, s, f"{n:02d}")
    box(56, 22, 1300, 74, PAPER)
    txt(65, 51, "접촉점 예측    /    " + tag, 21, B, True)


def heading(y, title, note=""):
    txt(65, y, title, 30, INK, True)
    if note:
        txt(W - 65, y, note, 21, NOTE, False, "rm")


def row(y, xs, names, col=INK, size=25, bold=False):
    for i, (x, z) in enumerate(zip(xs, names, strict=True)):
        txt(x, y, z, size, col, bold, "lm" if i == 0 else "mm")


def head(y, xs, names):
    box(65, y - 28, W - 65, y + 28, PALE)
    row(y, xs, names, NOTE, 21, True)


def bar(x, y, w, v, high, col, lab):
    assert 0 <= v <= high
    box(x, y - 9, x + w, y + 9, PALE)
    if v:
        box(x, y - 9, x + round(v * w / high), y + 9, col)
    txt(x + w + 114, y, lab, 25, col, True, "rm")


def fmt(value):
    u = float(value)
    return str(int(u)) if u.is_integer() else f"{u:.1f}"


def stat(ds, m, folder="longer", mode="beam", profile="all"):
    return select(
        C / folder / "summary.csv",
        dataset=ds,
        policy=mode,
        method=m,
        profile=profile,
        kind="all",
        run="frozen" if m.startswith("frozen_") else "mean",
    )


def network():
    page(
        1,
        "NETWORK    •    HOT3D   +   S1",
        "같은 그룹에서 고르면 새 구조의 외력 여유가 더 큽니다",
        "원본 Net1이 정한 그룹과 표면 마스크를 고정했습니다. 3개 시드별로 24에포크까지 학습하고 HOT3D 검증 ρ로 시점을 골랐습니다.",
    )
    heading(
        267,
        "대표 접촉점 예측망별 평균 ρ",
        "라운드팁 3개 또는 4개    /    네 후보 중 최대 ρ    /    지지 실패는 0",
    )
    txt(68, 339, "대표점 선택 방식", 22, NOTE, True)
    for x, s in [(470, "HOT3D 한 손 검증   ·   321조건"), (1055, "우리 시연 S1   ·   399조건")]:
        txt(x, 339, s, 23, INK, True)
    line(65, 376, W - 65, 376)
    for j, (m, s, c) in enumerate(
        [
            ("original", "ConDexScale 재학습", A),
            ("focused", "기존 파이프라인", GRAY),
            ("ahead", "개선 파이프라인", B),
            ("frozen_original", "참고    원본 배포 가중치", WARM),
        ]
    ):
        y = 421 + 80 * j
        if j == 3:
            line(65, y - 39, W - 65, y - 39)
        txt(68, y, s, 25, c, True)
        for x, ds in [(470, "val"), (1055, "fixed")]:
            v = float(stat(ds, m)["rho"])
            bar(x, y, 366, v, 2.7, c, f"{v:.3f}")
    a = select(
        C / "longer/deltas.csv",
        dataset="val",
        policy="beam",
        candidate="ahead",
        baseline="original",
        metric="rho",
    )
    b = select(
        C / "longer/deltas.csv",
        dataset="fixed",
        policy="beam",
        candidate="ahead",
        baseline="original",
        metric="rho",
    )
    box(65, 719, W - 65, 855, TINT)
    txt(
        86,
        759,
        f"HOT3D   +{float(a['delta']):.3f}     /     32개 시퀀스를 재추출한 95% 구간    +{float(a['seq025']):.3f}  ~  +{float(a['seq975']):.3f}",
        25,
        B,
        True,
    )
    txt(
        86,
        814,
        f"S1   {b['higher']} / {b['n']}조건에서 세 시드 평균이 재학습 원본보다 높았고, {b['higher_each_seed']}조건에서 세 시드가 모두 앞섰습니다.",
        24,
        INK,
        True,
    )
    heading(
        919,
        "시연 S1에서의 지지와 거리",
        "각 대표점에서 담당하는 시연 접촉 영역까지의 최소 거리를 사용",
    )
    xs = [85, 670, 995, 1390]
    head(985, xs, ["재학습한 모델", "1 N 지지", "지지 및 모두 10 mm 이내", "첫 예측의 평균 ρ"])
    for i, (m, label, c) in enumerate(
        [("original", "ConDexScale", A), ("ahead", "개선 파이프라인", B)]
    ):
        u = stat("fixed", m)
        row(
            1050 + i * 65,
            xs,
            [
                label,
                fmt(u["feasible"]),
                fmt(u["near"]),
                f"{float(stat('fixed',m,mode='greedy')['rho']):.3f}",
            ],
            c,
            25,
            True,
        )
    footer(
        "새 구조는 마지막 점을 고를 때 힘 분배를 근사합니다. 앞 단계에서는 나머지 점을 시연에 가까운 표면점으로 채워 역학 특징을 얻습니다.",
        "고정한 한 그룹 배정에서의 비교입니다. HOT3D 검증은 학습 시점 선택에 사용했습니다. S1은 네 세션의 반복 관측이며 학습에 사용하지 않았습니다.",
    )
    return save("network-result")


def distance():
    page(
        2,
        "POINT SELECTION    •    S1",
        "후보 두 자리를 시연 근처에 배정한 효과",
        "기존 빔과 10 mm 안에서만 찾는 빔을 각각 계산합니다. 근접 후보를 최대 두 개 먼저 넣고 남는 자리는 기존 빔으로 채웁니다.",
    )
    heading(
        267,
        "시연 S1    /    후보 검증은 조건당 4회",
        "그룹 배정 하나로 고정    •    우리 시연은 평가에만 사용",
    )
    txt(69, 333, "모델과 선택 기준", 22, NOTE, True)
    txt(505, 333, "10 mm 이내에서 하중 지지   /   399", 22, NOTE, True)
    txt(1100, 333, "전체 평균 ρ", 22, NOTE, True)
    line(65, 370, W - 65, 370)
    items = [
        ("frozen_original", "raw", "배포 원본   ·   기본 선택", A),
        ("frozen_original", "near", "배포 원본   ·   근접 우선", A),
        ("ahead", "raw", "새 구조   ·   기본 선택", B),
        ("ahead", "guard", "새 구조   ·   ρ 80% 유지 조건", B),
        ("ahead", "near", "새 구조   ·   근접 우선", B),
    ]
    for j, (m, p, title, c) in enumerate(items):
        y = 416 + j * 76
        if j == 2:
            line(65, y - 38, W - 65, y - 38)
        txt(67, y, title, 25, c, True)
        u = stat("fixed", m, "distance", p)
        bar(505, y, 360, float(u["near"]), 399, c, fmt(u["near"]))
        bar(1100, y, 340, float(u["rho"]), 2, c, f"{float(u['rho']):.3f}")
    box(65, 774, W - 65, 877, TINT)
    txt(
        87,
        808,
        "같은 표면점과 그룹 배정에서 서로 다른 점을 모두 10 mm 이내에 둘 수 있는 조건은 210 / 399건입니다.",
        24,
        INK,
        True,
    )
    txt(
        87,
        851,
        "다리 133 / 133건, 상판 77 / 266건입니다. 위치만 검사한 값이라 실제로 하중을 지지할 수 있는 수는 더 작을 수 있습니다.",
        21,
        NOTE,
    )
    heading(
        935,
        "HOT3D 한 손 검증에서도 같은 규칙을 적용했습니다.",
        "321조건    /    두 구조 모두 HOT3D로 재학습",
    )
    xs = [85, 664, 1012, 1372]
    head(990, xs, ["근접 우선", "1 N 지지", "지지 및 모두 10 mm 이내", "평균 ρ"])
    for i, (m, label, c) in enumerate(
        [("original", "ConDexScale 재학습", A), ("ahead", "개선 파이프라인", B)]
    ):
        u = stat("val", m, "distance", "near")
        row(
            1055 + i * 60,
            xs,
            [label, fmt(u["feasible"]), fmt(u["near"]), f"{float(u['rho']):.3f}"],
            c,
            25,
            True,
        )
    footer(
        "근접 우선은 지지가 가능한 근접 후보 중 ρ가 가장 큰 점 조합을 고릅니다. 없으면 네 후보 전체에서 고릅니다.",
        "80%는 새로 구성한 네 후보의 최대 ρ를 기준으로 합니다. 물리 계산 횟수는 같고 근접 후보를 생성하는 네트워크 연산이 추가됩니다.",
    )
    return save("distance-result")


def force_row(
    model, p="five", setup="fixed_group_trained", folder="directions24", run="mean", kind="leg"
):
    return select(
        BASE / "preload" / folder / "axes.csv",
        model=model,
        policy=p,
        kind=kind,
        profile="all",
        run=run,
        setup=setup,
    )


def force():
    page(
        3,
        "MUJOCO    •    261209 S1A2",
        "다리에서 여섯 방향으로 5 N씩 밀어 봤습니다",
        "키프레임 21개에 팁 3개와 4개를 각각 배정했습니다. 같은 점에서 매번 처음부터 다시 시작해 한 번에 한 방향으로 힘을 가했습니다.",
    )
    heading(
        267,
        "42조건 × 6방향    /    통과 횟수",
        "고정 그룹    •    빔 네 후보 중 정적 ρ 최대    •    재학습 모델은 세 시드 평균",
    )
    xs = [85, 516, 790, 1080, 1398]
    head(
        343,
        xs,
        [
            "대표점 예측망",
            "팁당 2 N",
            "팁당 5 N",
            "5 N 통과 및 10 mm 이내",
            "5 N에서 6방향 모두 / 42",
        ],
    )
    labels = [
        ("original", "ConDexScale 재학습", A),
        ("focused", "기존 파이프라인", GRAY),
        ("ahead", "개선 파이프라인", B),
        ("original", "참고    원본 배포 가중치", WARM),
    ]
    for i, (model, label, c) in enumerate(labels):
        cfg = (
            {}
            if i != 3
            else dict(setup="fixed_group_deployed", folder="directions", run="paired_frozen")
        )
        before = force_row(model, "base", **cfg)
        after = force_row(model, "five", **cfg)
        if float(force_row(model, "five", kind="top", **cfg)["success"]):
            raise ValueError("Tabletop outcome changed")
        row(
            412 + i * 65,
            xs,
            [
                label,
                *map(
                    fmt,
                    [before["success"], after["success"], after["near_success"], after["all_six"]],
                ),
            ],
            c,
            24,
            True,
        )
    line(65, 654, W - 65, 654)
    heading(
        703,
        "어느 방향에서 버티나",
        "누르는 힘을 팁당 5 N까지 올린 뒤 외력을 가함    /    방향마다 42조건",
    )
    for j, (m, s, c) in enumerate(labels[:3:2]):
        x = 80 + 310 * j
        box(x, 756, x + 18, 774, c)
        txt(x + 31, 765, s, 21, c, True)
    for j, ax in enumerate(["px", "nx", "py", "ny", "pz", "nz"]):
        x = 182 + j * 252
        for i, (m, _, c) in enumerate(labels[:3:2]):
            value = float(force_row(m)[ax])
            col = x - 44 + i * 88
            h = round(value * 166 / 42)
            if value:
                box(col - 26, 1030 - h, col + 26, 1030, c)
            txt(col, 1000 - h, fmt(value), 21, c, True, "mm")
        txt(x, 1073, ["+X", "−X", "+Y", "−Y", "+Z", "−Z"][j], 24, INK, True, "mm")
    line(65, 1030, W - 65, 1030, NOTE)
    txt(
        66,
        1133,
        "상판 66조건 × 6방향은 전부 실패했습니다. 상판 약 1.79 kg, 다리 약 0.083 kg으로 실제 크기의 질량을 적용했습니다.",
        23,
        NEG,
        True,
    )
    footer(
        "누르는 힘과 외력은 별도입니다. 0.15초 동안 팁당 2 N에서 5 N으로 올리고 0.75~1.35초 사이 질량중심에 5 N을 가했습니다.",
        "가상 팁과 자유 강체의 2초 시험입니다. 이동 10 mm, 회전 10°, 동시 접촉 유지율 80%, 팁당 수직력 최고치 10 N과 충돌 조건을 모두 검사했습니다.",
    )
    return save("force-result")


def full():
    page(
        4,
        "GROUP + CONTACT PREDICTION    •    HOT3D   +   S1",
        "그룹 배정까지 각 모델에 맡긴 결과",
        "각 네트워크가 최대 두 배정을 선택합니다. 배정당 후보 네 개를 검사한 뒤 ρ가 가장 큰 조합을 사용했습니다.",
    )
    heading(
        265,
        "한 손 자료를 추가한 뒤의 변화",
        "사전학습 개선 파이프라인에 HOT3D 한 손 및 양손 자료로 3에포크 추가 학습",
    )
    xs = [85, 610, 856, 1110, 1410]
    head(334, xs, ["모델", "HOT3D 한 손 ρ", "HOT3D 양손 ρ", "시연 S1 ρ", "S1 지지 및 10 mm / 399"])
    methods = [
        ("original", "ConDexScale 원본 원본", A),
        ("prn_stats", "기존 파이프라인", GRAY),
        ("one_hand", "개선 파이프라인 · 한 손", B),
        ("one_rho", "개선 파이프라인 · ρ 강조", B),
    ]
    for i, (m, label, c) in enumerate(methods):

        def get(ds):
            return select(
                BASE / "architecture/adapted-summary.csv",
                dataset=ds,
                policy="beam_best",
                model=m,
                kind="all",
                profile="all",
            )

        def fmt_rho(ds):
            return f"{float(get(ds)['avg_rho']):.3f}"

        row(
            405 + i * 71,
            xs,
            [
                label,
                fmt_rho("hot3d_val"),
                fmt_rho("both") if i else "—",
                fmt_rho("fixed"),
                get("fixed")["near_feasible"],
            ],
            c,
            24,
            True,
        )
    box(65, 668, W - 65, 762, TINT)
    txt(
        86,
        699,
        "ρ 강조 학습으로 시연 S1의 ρ가 1.165에서 1.710으로 올랐습니다. 같은 선택 기준에서 근접 지지는 124건에서 89건으로 줄었습니다.",
        22,
        INK,
        True,
    )
    txt(
        86,
        739,
        "HOT3D 한 손 검증은 배포 원본의 ρ가 더 높습니다. 배포 원본과 호환되는 양손 비교 수치는 없습니다.",
        21,
        NOTE,
    )
    heading(
        825,
        "MuJoCo 다리 시험의 여섯 방향 합계",
        "팁당 5 N    •    42조건 × 6방향    •    각 모델이 고른 그룹 및 접촉점",
    )
    xs = [85, 649, 957, 1375]
    head(886, xs, ["모델", "통과 / 252", "통과 및 시연 10 mm 이내", "6방향 모두 통과 / 42"])
    for i, (m, label, c) in enumerate(methods):
        f = force_row(m, setup="full", folder="directions", run="free" if i < 2 else "adapted")
        row(945 + 56 * i, xs, [label, f["success"], f["near_success"], f["all_six"]], c, 24, True)
    footer(
        "같은 예측이 여섯 방향을 모두 버티는 경우는 드뭅니다. 추가 학습은 한 시드에서 비교했습니다.",
        "정적 기준은 물체 좌표 −z 방향 1 N입니다. 동적 시험은 시연 자세와 실물 크기의 중력을 적용해 결과가 달라질 수 있습니다.",
    )
    return save("transfer-result")


def robotiq():
    page(
        5,
        "ROBOTIQ 2F-85    •    HOT3D   +   ARCTIC",
        "그리퍼 축의 회전 정보를 주면 어떤 차이가 날까",
        "한 대의 그리퍼와 라운드팁 2개 또는 3개를 함께 사용했습니다. 두 패드를 잇는 축에 대한 모멘트 특징이 있는 모델과 없는 모델을 비교했습니다.",
    )
    for j, (key, title, sub) in enumerate(
        [
            ("full", "기본 후보에서 고른 평균 ρ", "네트워크가 제안한 최대 8개 조합 검증"),
            (
                "step",
                "후보를 추가 탐색한 뒤의 평균 ρ",
                "두 모델에 같은 평가망과 주변 후보 탐색을 적용한 뒤 최대 8개 검증",
            ),
        ]
    ):
        y = 267 + 408 * j
        heading(y, title, sub)
        xs = [85, 533, 804, 1040, 1365]
        head(
            y + 70,
            xs,
            [
                "검증 데이터 및 힘 예산",
                "축 정보 없음",
                "축 정보 사용",
                "ρ 차이",
                "시퀀스 재추출 95% 구간",
            ],
        )
        for i, (ds, f) in enumerate([("hot3d", 80), ("arctic", 80), ("hot3d", 10), ("arctic", 10)]):
            o = data(R / f"{ds}_axis_{key}_{f}.json")["results"]["all"]["metrics"]["beam"]
            a, b = o["ci95"]
            c = B if a > 0 else NEG if b < 0 else NOTE
            row(
                y + 135 + i * 60,
                xs,
                [
                    f"{ds.upper()}     ·     {f} N",
                    f"{o['before']:.3f}",
                    f"{o['after']:.3f}",
                    f"{o['delta']:+.3f}",
                    f"{a:+.3f}   ~   {b:+.3f}",
                ],
                c,
                24,
                a > 0 or b < 0,
            )
    box(65, 1064, W - 65, 1140, TINT)
    txt(
        86,
        1102,
        "80 N의 기본 후보에서 두 데이터셋 모두 개선됐습니다. 10 N 비교에서는 네 구간 모두 0을 포함했습니다.",
        24,
        B,
        True,
    )
    footer(
        "80 N과 10 N은 두 패드 합계의 시뮬레이션 한도입니다. 패드별 상한은 각각 60 N과 5 N이며 라운드팁은 각 10 N입니다.",
        "HOT3D 436조건, ARCTIC 580조건입니다. ARCTIC 검증은 s05 한 사람입니다. 한 시드에서 계산한 정적 ρ이며 실제 장비 검증은 별도로 필요합니다.",
    )
    return save("robotiq-result")


def main():
    pages = [network(), distance(), force(), full(), robotiq()]
    assert len(pages) == PAGES
    path = BASE / "night-results.pdf"
    pages[0].save(
        path,
        "PDF",
        resolution=150,
        quality=96,
        save_all=True,
        append_images=pages[1:],
        title="개선 파이프라인 접촉 예측과 외력 시험",
    )
    save_json(
        path.with_suffix(".json"), dict(sources=SOURCES, sha256=digest(path), pages=len(pages))
    )
    print(len(pages), path)


if __name__ == "__main__":
    main()
