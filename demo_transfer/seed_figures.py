"""Print the end-to-end network results directly from the paired multi-seed audit."""

import argparse
from pathlib import Path
import numpy as np
from . import night_figures as f
from . import condex_figures as d
from .common import digest, save_json
from .night_figures import (
    INK,
    B,
    A,
    NOTE,
    LINE,
    GRAY,
    WARM,
    TINT,
    NEG,
    PALE,
    PAPER,
    W,
    txt,
    row,
    head,
    box,
    line,
    heading,
    fmt,
    select,
    data,
    page,
    footer,
)

KEYS = ["original", "one_axis_metric", "one_region10", "one_region30"]
NAMES = ["ConDexScale 원본", "기존 파이프라인", "개선 파이프라인 (10 mm)", "개선 파이프라인 (30 mm)"]
COLORS = [A, GRAY, B, WARM]
DS = ["both", "hot3d_val", "fixed"]
COHORT = ["HOT3D 양손", "HOT3D 한 손", "우리 시연 S1"]
COUNTS = [436, 321, 399]


def put(name):
    d.pic.save(folder / (name + ".png"), optimize=True)
    return d.pic


def stat(ds, m, policy="best", profile="all", seed=None):
    if ds == "both" and not m:
        return None
    return select(
        folder / ("mujoco-summary.csv" if ds in ("leg", "top") else "static-summary.csv"),
        dataset=ds,
        model=KEYS[m],
        policy=policy,
        profile=profile,
        seed=("released" if not m else str(seed or "mean")),
    )


def change(ds, m, base=1, policy="best", metric="rho"):
    return select(
        folder / "static-deltas.csv",
        dataset=ds,
        model=KEYS[m],
        base=KEYS[base],
        metric=metric,
        policy=policy,
        profile="all",
    )


def val(r, k="rho"):
    return float(r[k])


def rho(r):
    return f"{val(r):.3f}" if r else "—"


def pp(r):
    return fmt(round(float(r), 4))


def heading_bar(x, y, rowid, dataset, field):
    r = stat(dataset, rowid)
    txt(x, y, ("원본", "기존", "10 mm", "30 mm")[rowid], 22, COLORS[rowid], True)
    if not r:
        txt(x + 125, y, "평가 대상에서 제외", 20, NOTE)
        return
    t = val(r, field)
    if not 0 <= t <= 4:
        raise ValueError("Scale exceeded")
    box(x + 100, y - 11, x + 352, y + 11, PALE)
    box(x + 100, y - 11, x + 100 + round(252 * t / 4), y + 11, COLORS[rowid])
    txt(x + 454, y, f"{t:.3f}", 25, COLORS[rowid], True, "rm")


def main_page():
    page(
        1,
        "FULL NETWORK    /    지도학습 정답 비교",
        "같은 네트워크에서 접촉점 정답을 개선한 효과",
        "손 접촉의 그룹 배정과 대표점 예측을 모두 학습했습니다. 10 mm와 30 mm는 각 손 접촉 부위에서 학습용 대표점을 찾는 반경입니다.",
    )
    heading(267, "같은 후보 수에서 얻은 평균 ρ", "지지 실패는 0으로 포함   /   " + stamp)
    for j, (ds, title, count) in enumerate(zip(DS, COHORT, COUNTS)):
        x = 66 + j * 518
        txt(x, 352, title, 29, INK, True)
        txt(x + 456, 352, f"{count}조건", 21, NOTE, False, "rm")
        for i in range(4):
            heading_bar(x, 423 + i * 62, i, ds, "rho")
        if j < 2:
            line(x + 482, 330, x + 482, 645)
    heading(
        706,
        "시연과의 거리까지 함께 보면",
        "아래 수치는 ρ만 최대화한 결과   /   지지와 10 mm 이내를 모두 충족한 횟수",
    )
    xs = [84, 511, 754, 992, 1244, 1460]
    head(776, xs, ["모델", "양손 / 436", "한 손 / 321", "S1 / 399", "한 손 지지", "S1 지지"])
    for i in range(4):
        r = [stat(v, i) for v in DS]
        row(
            841 + i * 61,
            xs,
            [
                NAMES[i],
                *[pp(q["near"]) if q else "—" for q in r],
                *[pp(q["feasible"]) for q in r[1:]],
            ],
            COLORS[i],
            24,
            True,
        )
    c = change("hot3d_val", 2, 0)
    box(65, 1067, W - 65, 1140, TINT)
    txt(
        84,
        1103,
        f"HOT3D 한 손에서 10 mm 모델과 배포 원본의 평균 ρ 차이는 {val(c,'delta'):+.3f}입니다. 321조건 중 {c['higher']}건에서 높고 {c['lower']}건에서 낮습니다.",
        24,
        INK,
        True,
    )
    footer(
        "각 모델에서 그룹 배정을 최대 2개, 그룹별 빔 폭을 4로 두고 같은 입력끼리 검사 수를 맞췄습니다. 원본은 한 손만 평가했습니다.",
        "HOT3D 검증으로 가중치를 선택했으며 S1으로 학습하지 않았습니다. S1은 4개 세션에서 뽑은 조건이며 독립 시연 399개를 뜻하지 않습니다.",
    )
    return put("full-overview")


def near_page():
    page(
        2,
        "TRADE-OFF    /    시연과의 거리",
        "가까운 후보를 먼저 고르면 무엇이 바뀌나",
        "이미 생성한 같은 후보 중 모든 점이 각 손 접촉 그룹에서 10 mm 이내이고 1 N을 지지하는 조합이 있으면 그중 ρ가 가장 큰 것을 고릅니다.",
    )
    xs = [84, 524, 740, 955, 1170, 1434]
    for block, (ds, cap, n) in enumerate(zip(DS, COHORT, COUNTS)):
        y = 265 + block * 301
        heading(y, cap + "   /   " + str(n) + "조건", "근접 후보가 없으면 기존 선택을 유지")
        head(
            y + 57,
            xs,
            [
                "모델",
                "기존 ρ",
                "근접 우선 ρ",
                "기존 근접",
                "우선 후 근접",
                "근접 실패를 0으로 둔 ρ",
            ],
        )
        for i in range(4):
            if ds == "both" and not i:
                continue
            r = stat(ds, i)
            q = stat(ds, i, "near")
            row(
                y + 116 + (i - (1 if not block else 0)) * 47,
                xs,
                [
                    NAMES[i],
                    rho(r),
                    rho(q),
                    pp(r["near"]),
                    pp(q["near"]),
                    f"{val(q,'joint_rho'):.3f}",
                ],
                COLORS[i],
                24,
                i != 1,
            )
    footer(
        "근접 횟수는 지지와 근접을 모두 만족한 수입니다. 마지막 열은 근접 우선 선택에서 두 조건을 함께 지키지 못하면 0을 넣어 전체 평균을 냈습니다.",
        "추가 물리 검사는 없습니다. 훈련 정답을 탐색한 반경은 예측을 제한하지 않습니다. 10 mm 또는 30 mm 모델도 반경 바깥을 선택할 수 있습니다.",
    )
    return put("full-proximity")


def profile_page():
    page(
        3,
        "CONTROL    /    후보 검사 수와 대표점 개수",
        "첫 예측과 여러 후보를 검사한 결과를 분리했습니다",
        "한 손과 S1의 첫 예측은 가장 높은 확률만 따라가며 한 조합을 만듭니다. 양손의 첫 후보는 빔 탐색에서 가장 높은 순위를 받은 조합입니다.",
    )
    heading(266, "하나만 물리적으로 검사할 때", "평균 ρ   /   1회 검사")
    xs = [84, 494, 735, 964, 1221, 1455]
    head(331, xs, ["모델", "양손 빔 1위", "한 손 첫 예측", "S1 첫 예측", "한 손 지지", "S1 지지"])
    for i in range(4):
        r = [stat(ds, i, "first" if j == 0 else "greedy") for j, ds in enumerate(DS)]
        row(
            391 + i * 57,
            xs,
            [NAMES[i], *map(rho, r), pp(r[1]["feasible"]), pp(r[2]["feasible"])],
            COLORS[i],
            24,
            True,
        )
    heading(669, "대표점이 3개일 때와 4개일 때", "그룹 최대 2개 × 빔 폭 4   /   ρ 최대화")
    xs = [84, 492, 677, 863, 1050, 1270, 1455]
    head(738, xs, ["모델", "양손 3점", "양손 4점", "한 손 3점", "한 손 4점", "S1 3점", "S1 4점"])
    for i in range(4):
        row(
            805 + i * 58,
            xs,
            [NAMES[i], *[rho(stat(ds, i, "best", p)) for ds in DS for p in ("PPP", "PPPP")]],
            COLORS[i],
            24,
            True,
        )
    s = [stat(ds, 2, "best", p)["n"] for ds in DS for p in ("PPP", "PPPP")]
    box(65, 1044, W - 65, 1132, PALE)
    txt(
        85,
        1088,
        "3점과 4점 조건 수   /   양손 "
        + s[0]
        + " · "
        + s[1]
        + "      한 손 "
        + s[2]
        + " · "
        + s[3]
        + "      S1 "
        + s[4]
        + " · "
        + s[5],
        24,
        INK,
        True,
    )
    footer(
        "입력은 손 시연의 접촉 분포와 물체 표면입니다. 예측한 각 그룹에서 대표점 하나를 골라 라운드팁을 배정합니다.",
        "마찰계수 0.6, 접촉점마다 수직력 상한 10 N, 기준 하중 1 N을 사용했습니다. 정적 ρ는 세 방향 외력의 독립적인 변화에 대한 공통 여유입니다.",
    )
    return put("full-profiles")


def force_page():
    page(
        4,
        "MUJOCO    /    다리 21장면    •    3점과 4점",
        "여섯 방향으로 5 N을 가해 물체가 버티는지 확인했습니다",
        "각 모델이 예측한 접촉점에서 매번 같은 초기 상태로 시작합니다. 부품의 무게와 무게중심을 적용하고 +X, −X, +Y, −Y, +Z, −Z를 따로 시험합니다.",
    )
    heading(266, "팁당 5 N으로 누를 때", "42조건 × 6방향   /   실물 크기 가상 팁")
    xs = [85, 453, 580, 707, 834, 961, 1088, 1270, 1474]
    head(333, xs, ["모델", "+X", "−X", "+Y", "−Y", "+Z", "−Z", "통과 / 252", "근접 통과"])
    for i in range(4):
        r = stat("leg", i, "five")
        row(
            405 + i * 59,
            xs,
            [
                NAMES[i],
                *[
                    pp(r[k])
                    for k in ("px", "nx", "py", "ny", "pz", "nz", "success", "near_success")
                ],
            ],
            COLORS[i],
            24,
            True,
        )
    heading(
        688,
        "중력에 맞춰 힘을 분배할 때",
        "밀 방향을 알려주지 않고 초기 힘을 계산한 뒤 같은 방향들로 시험",
    )
    xs = [85, 497, 753, 977, 1203, 1450]
    head(751, xs, ["모델", "통과 / 252", "근접 통과", "3점 / 126", "4점 / 126", "6방향 모두 / 42"])
    for i in range(4):
        r = stat("leg", i, "balanced")
        row(
            813 + i * 57,
            xs,
            [
                NAMES[i],
                pp(r["success"]),
                pp(r["near_success"]),
                *[pp(stat("leg", i, "balanced", p)["success"]) for p in ("PPP", "PPPP")],
                pp(r["all_six"]),
            ],
            COLORS[i],
            24,
            True,
        )
    highest = max(val(stat("top", i, k), "success") for k in ("five", "balanced") for i in range(4))
    box(65, 1047, W - 65, 1134, TINT)
    txt(
        85,
        1090,
        "상판 66조건은 별도 평가입니다. 두 제어 방식과 네 모델 중 가장 높은 통과 수는 396회 중 "
        + pp(highest)
        + "회입니다.",
        24,
        INK,
        True,
    )
    footer(
        "2초 동안 변위 10 mm, 회전 10°, 팁별 수직력 10 N 한계와 동시 접촉 80%를 검사합니다. 근접 통과는 손 시연과의 최대 거리도 10 mm 이내입니다.",
        "261209_S1A2 한 세션에서 접근 가능한 표면을 다시 뽑았습니다. 시연 399조건의 정적 평가와 구분합니다. 로봇 팔의 역기구학은 포함하지 않았습니다.",
    )
    return put("full-force")


def evidence_page():
    page(
        5,
        "PAIRED ANALYSIS    /    결과가 얼마나 일관적인가",
        "시드와 검증 시퀀스가 달라지면 어떤 차이가 생기나",
        "같은 초기 체크포인트에서 학습 순서와 난수 시드를 바꿨습니다. 각 모델마다 혼합 검증 점수가 가장 높은 에포크를 골랐습니다.",
    )
    heading(
        266,
        "혼합 검증 점수와 전체 네트워크의 최종 선택",
        "혼합 검증은 3점과 4점 각각의 평균 ρ에 같은 가중치",
    )
    xs = [86, 420, 594, 844, 1054, 1286, 1484]
    head(328, xs, ["모델", "시드", "선택 에포크", "혼합 검증", "양손", "한 손", "S1"])
    for j, seed in enumerate(seeds):
        for i in range(1, 4):
            y = 383 + ((i - 1) * 3 + j) * 40
            if len(seeds) < 3:
                y = 390 + ((i - 1) * len(seeds) + j) * (59 if len(seeds) == 2 else 108)
            r = select(folder / "training.csv", model=KEYS[i], seed=str(seed))
            row(
                y,
                xs,
                [
                    NAMES[i],
                    str(seed),
                    r["epoch"],
                    f"{val(r,'score'):.3f}",
                    *[rho(stat(ds, i, seed=seed)) for ds in DS],
                ],
                COLORS[i],
                22,
                True,
            )
    heading(
        786, "기존 파이프라인 대비 평균 ρ의 차이", "HOT3D 검증 시퀀스를 10,000번 복원 추출한 95% 구간"
    )
    xs = [84, 488, 802, 1116, 1430]
    head(850, xs, ["데이터", "10 mm 차이", "10 mm 구간", "30 mm 차이", "30 mm 구간"])
    for j, ds in enumerate(DS):
        values = []
        for i in (2, 3):
            c = change(ds, i)
            lo, hi = ("omit_min", "omit_max") if ds == "fixed" else ("low", "high")
            values.extend([f"{val(c,'delta'):+.3f}", f"[{val(c,lo):+.3f}, {val(c,hi):+.3f}]"])
        row(912 + j * 61, xs, [COHORT[j] + (" *" if ds == "fixed" else ""), *values], INK, 24, True)
    footer(
        "* S1은 네 세션을 하나씩 제외한 차이의 범위입니다. HOT3D는 시드별 예측을 입력별로 평균한 뒤 양손 26개, 한 손 32개 시퀀스로 묶었습니다.",
        "시드를 독립 관측으로 늘려 세지 않았습니다. 검증 자료를 가중치 선택에도 사용했습니다. 최종 시험 세트에 대한 결과는 포함하지 않습니다.",
    )
    return put("full-seeds")


def render(count, static):
    global folder, stamp, seeds
    folder = d.BASE / "architecture" / ("seeds" + str(count) + ("_static" if static else ""))
    cfg = data(folder / "manifest.json")
    seeds = cfg["seeds"]
    if len(seeds) != count or not 1 <= count <= 3:
        raise ValueError("Unexpected seed count")
    for p, sig in cfg["outputs"].items():
        if digest(folder / p) != sig:
            raise ValueError("Changed output")
    stamp = "시드 " + ", ".join(map(str, seeds)) + (" 평균" if count > 1 else " 단일 결과")
    makers = [main_page, near_page, profile_page, force_page, evidence_page]
    if static:
        makers.remove(force_page)
    f.PAGES = len(makers)
    pages = []
    for fn in makers:
        page_image = fn()
        if static and fn == evidence_page:
            box(1450, 20, W - 40, 75, PAPER)
            txt(W - 65, 51, "04   /   04", 21, NOTE, True, "rm")
            page_image.save(folder / "full-seeds.png", optimize=True)
        pages.append(page_image)
    out = folder / "full-network.pdf"
    pages[0].save(
        out,
        "PDF",
        save_all=True,
        append_images=pages[1:],
        resolution=150,
        quality=96,
        title="개선 파이프라인 전체 네트워크 결과",
    )
    save_json(
        out.with_suffix(".json"), dict(sources=f.SOURCES, sha256=digest(out), pages=len(pages))
    )
    print(out, len(pages), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--static", action="store_true")
    a = p.parse_args()
    render(a.count, a.static)
