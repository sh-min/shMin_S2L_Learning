"""Write a concise Markdown summary next to the recorded comparison assets."""

from .s1_assessment import BASE, METHODS, RADII, build, read
from .s1_revised_report import NAMES, constrained_summary, dynamic, metric, pct


def write_result():
    d = build()
    combo = constrained_summary(d)
    simul = read(BASE / "evaluation/s1_near/summary.json")
    notes = [
        "# 자체 시연 S1의 접점 후보 추가 실험",
        "",
        "11월 27일 A·B 두 편에서 접점 후보를 보강해 파인튜닝했다. C 한 편의 검증 ρ를 기준으로 10 mm와 30 mm 모두 후보를 추가하고 거리 계수를 0.4로 낮춘 설정을 선택했다. [검증 결과](revised/validation.csv)와 [선택 기록](revised/choice.json)을 남긴 뒤 12월 9일 A의 106조건을 평가했다.",
        "",
        "세 시드는 3·17·37이다. 각 시드마다 같은 HOT3D 체크포인트에서 시작했다. S1 지도학습은 196조건의 두 표면으로 한 에포크에 392개 입력을 사용했다. 기존 22,899개와 새 후보 26,090개를 합해 48,989개를 물리 검산했다. 학습법과 관계없이 추론 시 4개 또는 8개 후보를 평가했다.",
        "",
        "## 기본 표면에서의 외력 여유와 접점 거리",
        "",
        "| 초기 모델 | 학습 설정 | 검증 ρ | 평가 ρ | 최대 거리 평균 | 10 mm 이내 지지율 | 실제 무게의 ρ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in RADII:
        for m in METHODS:
            v = d["validation"][str(r)]["means"][m]["score"]
            t = metric(d, r, m)
            notes.append(
                f"| {r} mm | {NAMES[m]} | {v:.3f} | {t['rho']:.3f} | {t['max_mm']:.1f} mm | {pct(t['near'])} | {t['gravity_rho']:.3f} |"
            )
    c = d["original"]["fixed", "best", "all", "all"]
    notes += [
        "",
        f"같은 106조건에서 ConDexScale 원본의 ρ는 {c['rho']:.3f}, 최대 거리의 평균은 {c['max_mm']:.1f} mm였다. 평가 ρ는 물체의 −Z 방향 1 N을 지지하는 최대 외력 여유로 지지 실패는 0이다. 실제 무게의 ρ는 동일한 접점을 실제 중력과 질량중심으로 다시 계산했다. 접점 거리의 평균은 각 조건에서 담당 손 부위까지 가장 멀리 떨어진 대표점을 기준으로 구했다.",
        "",
        "30 mm 모델에서 파인튜닝 전과 비교해 ρ가 오른 조건은 95개, 내린 조건은 10개, 동일한 조건은 1개다. 네트워크의 단일 예측도 1.848에서 2.972로 올랐다. 1차 학습과 동일한 거리 계수 2를 유지한 채 후보만 추가해도 ρ가 1.786에서 3.632로 올랐다. 거리 계수를 낮췄을 때의 추가 이득은 작고, 접점이 시연에서 더 멀어졌다.",
        "",
        "## MuJoCo 외력 시험",
        "",
        "팁이 접근할 수 있는 표면에서 ρ가 최대인 조합을 골랐다. 부품의 실제 질량을 적용하고 가상 팁으로 누른 뒤 질량중심에 5 N을 가했다. 매번 처음 자세에서 시작해 ±X, ±Y, ±Z를 따로 시험했다. 최대 이동 10 mm, 회전 10° 이내, 충돌 없음과 팁당 법선력 10 N 이하를 만족해야 통과한다. 모든 팁이 동시에 0.1 N을 넘는 시간도 0.3초 이후 구간과 마지막 0.2초에서 각각 80% 이상이어야 한다. 로봇 팔의 관절과 도달성은 포함하지 않았다.",
        "",
        "| 초기 모델 | 학습 설정 | 다리 통과 | 다리 통과율 | 6방향 모두 | 근접 및 통과 | 중력 배분 시 | 상판 통과 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in RADII:
        for m in METHODS:
            v = dynamic(d, r, m)
            tb = dynamic(d, r, m, "top")
            bal = dynamic(d, r, m, policy="balanced")
            notes.append(
                f"| {r} mm | {NAMES[m]} | {v['passed']}/{v['trials']} | {pct(v['rate'])} | {v['all_six']}/{v['seed_cases']} | {pct(v['near_rate'])} | {pct(bal['rate'])} | {tb['passed']}/{tb['trials']} |"
            )
    notes += [
        "",
        "기본 가압은 팁당 5 N이다. 중력 배분은 다리에서 접촉별 힘을 조절한 별도 시험이다. 여섯 방향 모두를 통과한 비율의 분모는 42조건 × 3시드다. 근접 및 통과는 여섯 방향 각각에 대해 시연에서 10 mm 이내인 접점으로 해당 외력 시험을 통과한 비율이다.",
        "",
        "30 mm 모델의 후보 추가·거리 완화 실험은 수평 네 방향에서 학습 전 153/504회에서 316/504회로 늘었고, 수직 두 방향에서는 252/252회에서 242/252회로 줄었다. 여섯 방향을 합친 다리 시험에서 3점은 188/378회에서 218/378회로, 4점은 217/378회에서 340/378회로 올랐다. 같은 가압 방식에서 후보만 추가한 설정은 562회, 거리 계수까지 낮춘 설정은 558회 통과했다. 따라서 거리 계수 완화가 외력 통과율을 높였다고 볼 근거는 부족하다.",
        "",
        "## 외력을 가하기 전의 자세 유지",
        "",
        "기준 하중 1 N과 달리, 실제 부품의 무게는 다리 0.82 N, 상판 17.52 N이다. 30 mm 거리 계수 완화 모델에서 접근 가능 표면의 접점을 실제 질량중심과 무게로 다시 계산한 결과 상판 192건 중 3건만 정적 평형을 만족했다. 팁당 5 N 가압 시 상판은 192건 모두 0.0535~0.0985초에 자세 기준을 벗어났다. 외력은 0.75초부터 시작되므로 상판은 가압 단계에서 이미 실패했다. 다리 126건은 모두 외력 직전까지 자세를 유지했다. 자세 기준은 이동 10 mm, 회전 10° 이내다. [자체 무게와 초기 자세 유지 기록](s1-revised-gravity.csv)에서 조건별 결과를 확인할 수 있다.",
        "",
        "## 거리 기준을 우선한 탐색적 비교",
        "",
        "각 후보 목록에서 10 mm 이내 하중 지지 후보 중 ρ가 가장 큰 조합을 선택했다. 해당 후보가 없으면 거리 제한을 풀고 ρ가 최대인 조합을 선택했다. ‘두 모델 절반씩’은 1차 모델과 후보 추가·거리 완화 모델에서 각각 확률순으로 2개씩 또는 4개씩 사용한다. 물리 검사 횟수는 동일하지만 네트워크를 두 번 실행한다.",
        "",
        "| 초기 모델 | 학습 설정 | 다리 ρ | 다리 근접 지지 | 다리 통과 | 두 기준 충족 | 상판 통과 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in RADII:
        for m in (*METHODS, "half"):
            c = combo[r, m, "leg", "all", "five"]
            t = combo[r, m, "top", "all", "five"]
            notes.append(
                f"| {r} mm | {NAMES[m]} | {float(c['rho']):.3f} | {pct(float(c['near']))} | {pct(float(c['pass_rate']))} | {pct(float(c['near_rate']))} | {pct(float(t['pass_rate']))} |"
            )
    notes += [
        "",
        "시연 근처를 우선해 고른 30 mm 모델의 다리 시험에서 접점 거리와 외력 기준을 모두 통과한 비율은 학습 전 48.7%, 1차 50.1%, 후보 추가 21.2%, 후보 추가·거리 완화 21.2%, 두 모델 절반씩 49.5%였다. 이번에 추가한 후보로 두 기준을 함께 만족한 비율은 1차 학습 때보다 낮았다.",
        "",
        f"외력 시험에 쓰인 고유 조합 {simul['distinct']:,}개 중 {simul['new']:,}개를 추가로 시뮬레이션했다. 동일한 부품, 프레임, 담당 부위, 위치와 법선이 모두 일치하는 경우 기존 시험을 재사용하고 대조 시험 {simul['controls']}회를 다시 실행했다. [재현 자료](evaluation/s1_near/protocol.json)와 [전체 집계](evaluation/s1_near/summary.csv)를 참조할 수 있다.",
        "",
        "## 해석 범위",
        "",
        "같은 가구를 다룬 다른 날짜의 시연 1편이다. 1차 성적을 보고 후보 추가 실험을 설계했고, 추가 시험에서 거리 손실을 관찰한 뒤 두 모델의 조합을 시험했다. 이 결과로 새 물체, 다른 과제, 미관측 시연에서의 성능을 보장할 수 없다. 10 mm·30 mm는 학습 후보 보강 반경이다. 평가 시 별도로 둔 거리 기준과 구분한다.",
        "",
        "[그림 7쪽](s1-revised.pdf) · [세 모델의 +Y 동영상](s1-revised-mujoco.mp4) · [시점별 수치](s1-results.html) · [3D 접촉점](s1-viewer.html) · [엑셀](s1-all-numbers.xlsx) · [실험 재현](revised/README.md)",
        "",
        "[정적 평가 전체](s1-revised-static.csv) · [거리 기준별 비교](s1-revised-locality.csv) · [최대 ρ 후보의 외력 시험](s1-revised-directions.csv) · [근접 후보 우선 외력 시험](evaluation/s1_near/observations.csv)",
    ]
    (BASE / "s1-revised.md").write_text("\n".join(notes) + "\n")
    print(BASE / "s1-revised.md")


if __name__ == "__main__":
    write_result()
