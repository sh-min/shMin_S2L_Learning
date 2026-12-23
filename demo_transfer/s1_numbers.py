"""Build auditable S1 comparison workbooks from completed evaluation files.

uv run --no-project --with xlsxwriter python -m demo_transfer.s1_numbers
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import fmean
from typing import ClassVar

import xlsxwriter

BASE = Path(__file__).resolve().parents[1] / "runs/demo_middle/s1_finetune"
SEEDS = (3, 17, 37)
AXES = ("px", "nx", "py", "ny", "pz", "nz")
SURF = {"fixed": "기본", "clear": "팁 접근 가능"}
PARTS = {"all": "전체", "leg": "다리", "top": "상판"}
NPTS = {"all": "전체", "PPP": "3점", "PPPP": "4점"}
POL = {"five": "팁당 5 N", "balanced": "중력 배분"}
METHOD = {
    "rho10": "10 mm",
    "rho30": "30 mm",
    "local30": "30 mm 거리 강조",
    "mined10": "10 mm 후보 추가",
    "mined30": "30 mm 후보 추가",
    "margin10": "10 mm 거리 완화",
    "margin30": "30 mm 거리 완화",
}
TEAL, DARK, BLUE, GRAY, RED = "#006C60", "#14304A", "#195782", "#435869", "#A23924"


def read(path):
    return json.loads(path.read_text())


def checked(path, sig):
    if sha256(path.read_bytes()).hexdigest() != sig:
        raise ValueError("Input changed " + str(path))
    with path.open(encoding="utf-8-sig") as fp:
        yield from csv.DictReader(fp)


def source(m, seed):
    return "one_region" + m[-2:] + ("" if seed == 3 else "_s" + str(seed))


def collect(folder, methods):
    root = BASE / "evaluation" / folder
    summary = read(root / "summary.json")
    if summary["unique_conditions"] != 106 or set(summary["training"]) != {
        f"{n}_s{s}" for n in methods for s in SEEDS
    }:
        raise ValueError("Expected training cases not found")
    # Verify each starting checkpoint, reported aggregate and held condition.
    for m in methods:
        for seed in SEEDS:
            if summary["training"][f"{m}_s{seed}"]["source"] != summary["sources"][source(m, seed)]:
                raise ValueError("Initial weights changed")

    def read_csv(name):
        return checked(root / name, summary["files"][name])

    table = {}
    for r in read_csv("metrics.csv"):
        if r["unique"] != "True" or r["rule"] != "best":
            continue
        k = r["surface"], r["id"], r["profile"], r["model"]
        if k in table or not r["id"].startswith("261209_S1A2_"):
            raise ValueError("Unpaired metric")
        table[k] = r
    forces = {}
    meta = read(root / "force/summary.json")
    for r in checked(root / "force/by-condition.csv", meta["by_condition"]):
        if r["unique"] != "True":
            continue
        k = r["id"], r["profile"], r["model"], r["policy"]
        if k in forces or sum(int(r[a]) for a in AXES) != int(r["success"]):
            raise ValueError("Unpaired forces")
        forces[k] = r
    controls = {
        (r["model"], r["surface"], r["kind"], r["profile"]): r
        for r in read_csv("paired.csv")
        if r["compare"] == "before" and r["rule"] == "best"
    }
    static = []
    dynamic = []
    for m in methods:
        ids = sorted((tag, p) for s, tag, p, name in table if name == "original" and s == "fixed")
        if len(ids) != 106:
            raise ValueError("Invalid denominator")
        for tag, p in ids:
            for seed in SEEDS:
                pre = source(m, seed)
                post = f"{m}_s{seed}"
                for s in SURF:
                    a, b = (table[s, tag, p, key] for key in (pre, post))
                    if a["budget"] != b["budget"] or a["kind"] != b["kind"]:
                        raise ValueError("Unmatched condition")
                    kind = a["kind"]
                    row = {
                        "model": m,
                        "id": tag,
                        "p": p,
                        "kind": kind,
                        "s": s,
                        "seed": seed,
                        "budget": int(a["budget"]),
                    }
                    for field in ("rho", "max_mm", "near", "gravity_rho", "support"):
                        for j, r in enumerate((a, b)):
                            row[field + str(j)] = float(r[field])
                    static.append(row)
                for pol in POL:
                    a, b = (forces[tag, p, key, pol] for key in (pre, post))
                    dynamic.append(
                        {
                            "model": m,
                            "id": tag,
                            "p": p,
                            "kind": kind,
                            "pol": pol,
                            "seed": seed,
                            "before": tuple(int(a[k]) for k in AXES),
                            "after": tuple(int(b[k]) for k in AXES),
                            "near0": int(table["clear", tag, p, pre]["near"]),
                            "near1": int(table["clear", tag, p, post]["near"]),
                        }
                    )
    return static, dynamic, controls


def average(items, metric):
    a, b = (fmean(z[metric + str(k)] for z in items) for k in range(2))
    return a, b, b - a


def static_summary(group, reference):
    scores = defaultdict(list)
    for z in group:
        scores[z["id"], z["p"]].append(z["rho1"] - z["rho0"])
    if any(len(v) != 3 for v in scores.values()):
        raise ValueError("Missing seed")
    ups = sum(fmean(v) > 1e-6 for v in scores.values())
    downs = sum(fmean(v) < -1e-6 for v in scores.values())
    n = len(scores)
    ties = n - ups - downs
    a, b, d = average(group, "rho")
    ma, mb, md = average(group, "max_mm")
    ha, hb, hd = average(group, "near")
    if (n, ups, downs, ties) != tuple(int(reference[k]) for k in ("n", "up", "down", "tie")) or not all(
        isclose(u, float(reference[k]), abs_tol=1e-8)
        for u, k in zip(
            (a, b, d, md, hd),
            ("before_rho", "after_rho", "delta_rho", "delta_max_mm", "delta_near"),
            strict=True,
        )
    ):
        raise ValueError("Static means do not match the original table")
    return [n, a, b, d, d / a if a else None, ups, downs, ties, ma, mb, md, ha, hb, 100 * hd]


def dynamic_summary(group):
    count = Counter((a, b) for r in group for a, b in zip(r["before"], r["after"], strict=True))
    n = sum(count.values())
    if n % 18 or n != 6 * len(group):
        raise ValueError("Wrong number of force trials")
    a, b = ((count[1, 1] + count[x]) / n for x in ((1, 0), (0, 1)))
    all6 = [fmean(all(r[k]) for r in group) for k in ("before", "after")]
    close = [
        sum(sum(r[k]) * r[f"near{j}"] for r in group) / n for j, k in enumerate(("before", "after"))
    ]
    return [
        n // 18,
        n,
        a,
        b,
        100 * (b - a),
        count[1, 1],
        count[1, 0],
        count[0, 1],
        count[0, 0],
        *all6,
        *close,
    ]


def subsets(items, fields):
    out = defaultdict(list)
    for z in items:
        key = tuple(z[f] for f in fields)
        for part in ("all", z["kind"]):
            for p in ("all", z["p"]):
                out[key + (part, p)].append(z)
    return out


class Book:
    formats: ClassVar[dict] = {
        "i": "0",
        "r": "0.000",
        "d": "+0.000;-0.000;0.000",
        "p": "0.0%",
        "q": "+0.0%;-0.0%;0.0%",
        "m": "0.0",
        "c": "+0.0;-0.0;0.0",
        "a": '+0.0" %p";-0.0" %p";0.0" %p"',
    }

    def __init__(self, workbook):
        self.w = workbook
        self.styles = {}

    def style(self, **kw):
        key = tuple(sorted(kw.items()))
        if key not in self.styles:
            self.styles[key] = self.w.add_format(
                {
                    "font_name": "맑은 고딕",
                    "font_size": 10,
                    "font_color": DARK,
                    "align": "center",
                    "valign": "vcenter",
                    **kw,
                }
            )
        return self.styles[key]

    def sheet(self, name, title, notes, columns, rows, freeze, first, wide=False):
        ws = self.w.add_worksheet(name)
        ws.hide_gridlines(2)
        ws.set_landscape()
        ws.set_paper(9)
        ws.set_margins(0.25, 0.25, 0.44, 0.44)
        ws.set_tab_color(first)
        ws.set_zoom(85)
        ws.fit_to_pages(1, 0)
        ws.repeat_rows(0, 3)
        ws.set_footer("&L자체 시연 S1    /    " + name + "&R&P / &N")
        ws.freeze_panes(4, freeze)
        for i, text in enumerate([title, *notes]):
            ws.set_row(i, 36 if not i else 23)
            ws.merge_range(
                i,
                0,
                i,
                len(columns) - 1,
                text,
                self.style(
                    font_size=15 if i == 0 else 10,
                    bold=not i,
                    font_color="#FFFFFF" if not i else GRAY,
                    bg_color=DARK if not i else "#F0F5F8",
                    align="left",
                    indent=1,
                ),
            )
        ws.set_row(3, 34)
        for j, (header, width, code) in enumerate(columns):
            ws.set_column(j, j, width)
            tone = BLUE if header.endswith("전") else TEAL if header.endswith("후") else "#35526A"
            ws.write(
                3, j, header, self.style(bold=True, font_color="#FFFFFF", bg_color=tone, text_wrap=True)
            )
        for i, row in enumerate(rows, 4):
            if len(row) != len(columns):
                raise ValueError((name, len(row), len(columns)))
            ws.set_row(i, 21)
            prominent = wide and row[1] == row[2] == "전체" and row[3] == "기본"
            for j, (value, (_, _, code)) in enumerate(zip(row, columns, strict=True)):
                tone = DARK
                if code in ("q", "d", "a", "c") and value is not None and abs(value) > 1e-6:
                    positive = value < 0 if code == "c" else value > 0
                    tone = TEAL if positive else RED
                ws.write(
                    i,
                    j,
                    value,
                    self.style(
                        bg_color="#DFF2EC" if prominent else "#F1F5F7" if i % 2 else "#FFFFFF",
                        font_color=tone,
                        bold=prominent or code in ("q", "d", "a"),
                        num_format=self.formats.get(code, "General"),
                    ),
                )
        ws.autofilter(3, 0, 3 + len(rows), len(columns) - 1)
        return ws


def make(revised):
    methods = list(METHOD)[:3]
    static, dynamic, refs = collect("s1_transfer", methods)
    if revised:
        added = list(METHOD)[3:]
        more, sims, extra = collect("s1_revised", added)
        methods += added
        static += more
        dynamic += sims
        refs.update(extra)
    summary = subsets(static, ("model", "s"))
    trial = subsets(dynamic, ("model", "pol"))
    fixed = []
    force = []
    for part, part_name in PARTS.items():
        for profile, point_name in NPTS.items():
            for s, surf_name in SURF.items():
                for m in methods:
                    key = (m, s, part, profile)
                    fixed.append(
                        [
                            METHOD[m],
                            part_name,
                            point_name,
                            surf_name,
                            *static_summary(summary[key], refs[key]),
                        ]
                    )
    for part in ("leg", "top", "all"):
        for profile, point_name in NPTS.items():
            for pol, pol_name in POL.items():
                for m in methods:
                    key = (m, pol, part, profile)
                    force.append(
                        [METHOD[m], PARTS[part], point_name, pol_name, *dynamic_summary(trial[key])]
                    )

    def scene(r):
        return [
            METHOD[r["model"]],
            r["id"].split("_")[2],
            PARTS[r["kind"]] + (r["id"][-1] if r["kind"] == "leg" else ""),
            NPTS[r["p"]],
            r["seed"],
        ]

    cases = [
        [
            *scene(r),
            SURF[r["s"]],
            r["budget"],
            r["rho0"],
            r["rho1"],
            r["rho1"] - r["rho0"],
            r["max_mm0"],
            r["max_mm1"],
            r["max_mm1"] - r["max_mm0"],
            r["near0"],
            r["near1"],
            r["gravity_rho0"],
            r["gravity_rho1"],
        ]
        for r in static
    ]
    dirs = [
        [
            *scene(r),
            POL[r["pol"]],
            sum(r["before"]),
            sum(r["after"]),
            *[f"{a} → {b}" for a, b in zip(r["before"], r["after"], strict=True)],
        ]
        for r in dynamic
    ]
    path = BASE / ("s1-all-numbers.xlsx" if revised else "s1-numbers.xlsx")
    tmp = path.with_suffix(".tmp")
    method_cols = [("학습 설정", 24, ""), ("부품", 10, ""), ("점 수", 10, "")]
    scene_cols = [
        ("학습 설정", 24, ""),
        ("시점", 10, ""),
        ("부품", 11, ""),
        ("점 수", 10, ""),
        ("시드", 9, "i"),
    ]
    rho = [("ρ 전", 10, "r"), ("ρ 후", 10, "r"), ("ρ 차이", 11, "d")]
    pos = [("거리 전", 11, "m"), ("거리 후", 11, "m"), ("거리 차이", 13, "c")]
    condition_note = "학습 전은 HOT3D 시작 모델, 후는 11월 27일 A·B로 추가 학습하고 C에서 고른 모델입니다. 평가 시연은 12월 9일 A 한 편입니다."
    add_note = (
        "후보 추가는 거리 계수 2, 거리 완화는 후보 추가와 계수 0.4를 사용합니다."
        if revised
        else "거리 강조는 거리 계수를 2에서 12로 바꾼 30 mm 실험입니다."
    )
    with xlsxwriter.Workbook(str(tmp)) as w:
        w.set_properties({"title": "자체 시연 파인튜닝 전후 수치", "author": "Contact Transfer"})
        b = Book(w)
        b.sheet(
            "정적 비교",
            "평균 ρ와 손 접촉 거리    /    시드 3 · 17 · 37 평균",
            [
                condition_note,
                "차이는 후에서 전을 뺀 값입니다. 거리는 담당 손까지 최대 거리의 평균(mm), 근접은 10 mm 이내이면서 하중을 지지한 비율입니다.",
            ],
            [
                *method_cols,
                ("표면", 16, ""),
                ("조건 수", 10, "i"),
                *rho,
                ("ρ 변화율", 13, "q"),
                ("ρ 상승", 10, "i"),
                ("ρ 하락", 10, "i"),
                ("ρ 동일", 10, "i"),
                *pos,
                ("근접 전", 11, "p"),
                ("근접 후", 11, "p"),
                ("근접 차이", 13, "a"),
            ],
            fixed,
            4,
            BLUE,
            True,
        )
        b.sheet(
            "외력 비교",
            "MuJoCo 통과율    /    접근 가능 표면, 가상 라운드팁, 6방향 5 N",
            [
                "시험 수는 조건 수 × 3시드 × 6방향입니다. 같은 시점과 부품, 접촉점 수, 시드, 방향, 가압 방식을 일치시켰습니다.",
                "모두는 6방향을 전부 버틴 조건의 비율입니다. 근접은 손과의 최대 거리 10 mm 이내와 외력 통과를 동시에 만족한 시험의 비율입니다.",
            ],
            [
                *method_cols,
                ("가압", 15, ""),
                ("조건 수", 10, "i"),
                ("시험 수", 10, "i"),
                ("통과율 전", 12, "p"),
                ("통과율 후", 12, "p"),
                ("통과율 차이", 14, "a"),
                ("양쪽 통과", 13, "i"),
                ("통과→실패", 14, "i"),
                ("실패→통과", 14, "i"),
                ("양쪽 실패", 13, "i"),
                ("모두 전", 12, "p"),
                ("모두 후", 12, "p"),
                ("근접 전", 12, "p"),
                ("근접 후", 12, "p"),
            ],
            force,
            4,
            TEAL,
        )
        b.sheet(
            "접촉점 상세",
            "조건별 전후 비교    /    기본 표면과 팁 접근 가능 표면",
            [
                "각 행에서 같은 수의 후보 중 최대 ρ인 조합을 골랐습니다. ρ는 −Z 방향 1 N, 중력 ρ는 1배율 부품 무게를 적용했습니다. 무지지는 0입니다.",
                "거리 단위는 mm입니다. 근접은 최대 거리 10 mm 이내이며 1 N을 지지하면 1입니다. "
                + add_note,
            ],
            [
                *scene_cols,
                ("표면", 16, ""),
                ("후보 수", 10, "i"),
                *rho,
                *pos,
                ("근접 전", 11, "i"),
                ("근접 후", 11, "i"),
                ("중력 ρ 전", 13, "r"),
                ("중력 ρ 후", 13, "r"),
            ],
            cases,
            5,
            BLUE,
        )
        b.sheet(
            "6방향 상세",
            "방향별 시험    /    0은 실패, 1은 통과",
            [
                "화살표 왼쪽이 파인튜닝 전, 오른쪽이 후입니다. 각 방향에서 0 → 1은 개선, 1 → 0은 악화입니다. 통과 수는 여섯 방향 중 통과한 횟수입니다.",
                "2초간 최대 이동 10 mm, 최대 회전 10°, 0.3초 이후와 마지막 0.2초에 각각 동시 접촉률 80% 이상, 힘 상한과 충돌 조건을 함께 검사했습니다.",
            ],
            [
                *scene_cols,
                ("가압", 15, ""),
                ("통과 수 전", 14, "i"),
                ("통과 수 후", 14, "i"),
                *[(t, 12, "") for t in ("+X", "−X", "+Y", "−Y", "+Z", "−Z")],
            ],
            dirs,
            5,
            TEAL,
        )
    tmp.replace(path)
    report = BASE / "s1-results.html"
    template = Path(__file__).with_name("s1_results.html").read_text()
    content = {
        "workbook": path.name,
        "models": [METHOD[m] for m in methods],
        "static": cases,
        "trials": dirs,
        "extra": revised,
        "supplements": [
            (filename, title)
            for filename, title in [
                ("s1-revised-highlights.png", "한 장 요약"),
                ("s1-revised.pdf", "추가 실험 PDF"),
                ("s1-revised-mujoco.mp4", "세 모델 영상"),
            ]
            if revised and (BASE / filename).is_file()
        ],
    }
    html = template.replace(
        "@@DATA@@",
        json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
            "</", "<\\/"
        ),
    )
    report.with_suffix(".tmp").write_text(html)
    report.with_suffix(".tmp").replace(report)
    print(path, len(fixed), len(force), len(cases), len(dirs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revised", action="store_true")
    make(parser.parse_args().revised)
