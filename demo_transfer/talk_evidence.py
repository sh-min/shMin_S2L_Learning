"""Verify two HOT3D poses and the HOT3D epoch choices for the presentation Q&A."""

import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "processed/hot3d"
HOT = ROOT / "runs/hot3d_study"
OUT = ROOT / "runs/demo_middle/network_talk"
SHOTS = (75, 20)
DIGITS = ("엄지", "검지", "중지", "약지", "소지", "손바닥")


def metadata():
    with np.load(HOT / "figures/scene-338.npz") as src:
        ref = json.loads(str(src["metadata"]))
    assert ref["clip"].endswith("002399.npz") and ref["frame"] == 75
    matches = {}
    with (HOT / "one_region30_both/metrics.jsonl").open() as f:
        for entry in map(json.loads, f):
            m = entry["meta"]
            if entry["profile"] != "PPPP" or m["frame"] not in SHOTS:
                continue
            if not all(
                m[k] == ref[k] for k in ("clip", "object_id", "object_uid", "surface", "sequence")
            ):
                continue
            row = entry["out"]["base"]
            assert m["frame"] not in matches and row["best"] is not None
            matches[m["frame"]] = (m, row["selected"][row["best"]]["part"])
    assert matches[75][0] == ref and set(matches) == set(SHOTS)
    return matches


def geometry():
    from contactnet.scene_data import prepare
    from hot3d_preprocess.clips import annotations
    from hot3d_preprocess.geometry import hands_world, surface

    config = json.loads((DATA / "config.json").read_text())
    assert config["unit_order"] == ["thumb", "index", "middle", "ring", "little", "palm"]
    assert config["hand_order"] == ["left", "right"] and config["min_vertices"] == 3
    assert config["distance_mm"] == 5.0 and config["max_dot"] == -0.3
    cols = []
    for frame, (m, part) in metadata().items():
        scene = prepare(m)
        path = ROOT / "datasets/hot3d"
        shape, _, _, hands, _ = annotations((path / m["clip"]).with_suffix(".tar"), 1)
        hv, hn, _, units = hands_world(shape, [hands[frame]])
        tree, v, f, fn, _ = surface(path / "object_models" / f"obj_{m['object_id']:06d}.glb")
        with np.load(DATA / m["clip"]) as z:
            i = m["row"]
            T = z["T_world_from_object"][i]
            a, b = z["offsets"][i : i + 2]
            p = (hv[0] - T[:3, 3]) @ T[:3, :3]
            n = hn[0] @ T[:3, :3]
            assert np.allclose(p, scene["hands"])
            for hand in range(2):
                d2, t, _ = tree.squared_distance(v, f, p[hand])
                d = np.sqrt(d2) * 1000
                dot = (n[hand] * fn[t]).sum(1)
                valid = (
                    (d <= config["distance_mm"])
                    & (dot <= config["max_dot"])
                    & (np.linalg.norm(n[hand], axis=1) > 0.99)
                )
                if valid.sum() < config["min_vertices"]:
                    valid[:] = False
                inds = z["vertex_id"][a:b][z["hand_id"][a:b] == hand]
                assert np.array_equal(np.flatnonzero(valid), np.sort(inds))
                for u, name in enumerate(DIGITS):
                    region = units == u
                    slot = hand * 6 + u
                    cnt = int((valid & region).sum())
                    assert cnt == int((scene["slots"] == slot).sum()) and bool(cnt) == (part[slot] >= 0)
                    cols.append(
                        {
                            "clip": m["clip"],
                            "frame": frame,
                            "side": ("왼손", "오른손")[hand],
                            "digit": name,
                            "min_distance_mm": round(float(d[region].min()), 5),
                            "points_within_5mm": int(((d <= 5) & region).sum()),
                            "accepted": cnt,
                            "tip": part[slot] + 1 if cnt else "",
                        }
                    )
        if frame == 75:
            with np.load(HOT / "figures/scene-338.npz") as src:
                for k, vv in scene.items():
                    assert np.allclose(src[k], vv)
        else:
            np.savez_compressed(OUT / f"art/cup-{frame}.npz", **scene)
    with (OUT / "cup-contact-points.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols[0]))
        w.writeheader()
        w.writerows(cols)


def epochs():
    courses = [
        ("prn_stats", "양손", 4350, 6, 0.0001),
        ("one_axis_metric", "기존", 6375, 3, 0.00003),
        ("one_region10", "10 mm", 6375, 3, 0.00003),
        ("one_region30", "30 mm", 6375, 3, 0.00003),
    ]
    rows = []
    history = {}
    best = {}
    for branch, name, n, total, lr in courses:
        run = []
        for seed in [3] if total == 6 else [3, 17, 37]:
            sub = branch + ("" if seed == 3 else f"_s{seed}")
            with (HOT / sub / "fit.jsonl").open() as f:
                records = list(map(json.loads, f))
            assert len(records) == total
            s = [r["metrics"]["score"] for r in records]
            run.append(s)
            for j, r in enumerate(records):
                config = r["options"]
                assert config["epochs"] == total and config["seed"] == seed and config["lr"] == lr
                assert config["accumulate"] == 8 and r["metrics"]["train"]["samples"] == n
                if total == 3:
                    assert config["init"].endswith("prn_stats/fit.best.pt")
                rows.append(
                    {
                        "folder": sub,
                        "stage": name,
                        "seed": seed,
                        "samples": n,
                        "lr": lr,
                        "epoch": j + 1,
                        "score": s[j],
                        "selected": int(j == s.index(max(s))),
                    }
                )
        history[name] = [st.fmean(v) for v in zip(*run, strict=True)]
        best[name] = ([v.index(max(v)) + 1 for v in run], st.fmean(max(v) for v in run))
    with (OUT / "hot3d-epochs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return history, best


def distribution():
    from collections import defaultdict

    rows = []
    for section in ("train", "val"):
        where = defaultdict(set)
        with (HOT / f"labels/{section}.jsonl").open() as f:
            for entry in map(json.loads, f):
                if "meta" not in entry:
                    continue
                m = entry["meta"]
                where[m["clip"]].add(m["row"])
        lookup = {}
        for tag, chosen in where.items():
            with np.load(DATA / tag) as data:
                for row, a in zip(sorted(chosen), data["active_mask"][sorted(chosen)], strict=True):
                    lookup[tag, row] = a
        assert len(lookup) == {"train": 2175, "val": 218}[section]
        for (tag, num), active in lookup.items():
            assert active[:6].any() and active[6:].any()
            rows.append((f"HOT3D {section}", tag, num, active))
        if section == "val":
            prediction = {}
            grouping = []
            with (HOT / "one_region30_both/metrics.jsonl").open() as f:
                for entry in map(json.loads, f):
                    if entry["profile"] != "PPPP":
                        continue
                    m = entry["meta"]
                    key = m["clip"], m["row"]
                    beam = entry["out"]["base"]
                    chosen = beam["selected"][beam["best"] or 0]["part"]
                    assert key not in prediction and np.array_equal(np.array(chosen) >= 0, lookup[key])
                    prediction[key] = chosen
                    if np.flatnonzero(lookup[key][:6]).tolist() == [0, 1]:
                        assert beam["best"] is not None
                        grouping.append((m["clip"], m["row"], m["frame"], chosen[0] + 1, chosen[1] + 1))
            assert lookup.keys() == prediction.keys()
    sessions = json.loads((ROOT / "runs/demo_middle/s1_finetune/sessions.json").read_text())
    for split, ls in sessions["splits"].items():
        duplicates = {r[0] for r in sessions["groups"][split]["duplicates"]}
        count = 0
        for session in ls:
            data = json.loads((ROOT / f"processed/demo_middle/{session}.json").read_text())
            for frame in data["frames"]:
                for obj in frame["targets"]:
                    tag = frame["id"] + "_" + obj["name"]
                    if len(obj["active"]) >= 3 and tag not in duplicates:
                        active = np.zeros(12, bool)
                        active[obj["active"]] = True
                        rows.append(("S1 " + split, tag, obj["row"], active))
                        count += 1
        assert count == sessions["groups"][split]["by_profile"]["PPP"]

    def table(name, header, records):
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(records)

    table(
        "active-regions.csv",
        ["dataset", "source", "row", *[side + s for side in ("왼손 ", "오른손 ") for s in DIGITS]],
        [(d, t, r, *map(int, a)) for d, t, r, a in rows],
    )
    table("two-fingers.csv", ["clip", "row", "frame", "thumb_tip", "index_tip"], grouping)
    values = {}
    for ds in dict.fromkeys(r[0] for r in rows):
        a = np.stack([r[3][:6] for r in rows if r[0] == ds])
        values[ds] = {
            "n": len(a),
            "left": int(a.any(1).sum()),
            "pair": int((a[:, 0] & a[:, 1] & (a.sum(1) == 2)).sum()),
            "all": int(a.all(1).sum()),
            "hist": np.bincount(a.sum(1), minlength=7).tolist(),
            "counts": a.sum(0).tolist(),
        }
    return values, sum(r[3] == r[4] for r in grouping)


def draw():
    import cairo

    from contactnet import draw_pipeline as g
    from contactnet.draw_contacts import LEFT, RIGHT, View

    width, height = 1920, 1080
    nav = "#142E48"
    blue = "#1752A2"
    gray = "#4A6277"
    light = "#EDF4F8"

    def word(x, y, s, size=26, color=nav, bold=False, align="left", w=None):
        g.word(x, y, str(s), size, color, 700 if bold else 400, align, w)

    def header(page, title, note):
        g.box(0, 0, width, height, g.white)
        g.box(0, 0, width, 11, nav)
        word(80, 62, "Small2Large    /    HOT3D    /    발표 보충 자료", 23, blue, True)
        word(1840, 62, f"{page}   /   3", 23, gray, False, "end")
        word(80, 136, title, 48, nav, True, "left", 1745)
        word(80, 205, note, 27, gray, False, "left", 1745)
        g.path([(80, 250), (1840, 250)], nav, 2)

    def foot(note):
        g.path([(80, 974), (1840, 974)], g.line, 2)
        word(80, 1025, note, 23, gray, False, "left", 1740)

    with (OUT / "cup-contact-points.csv").open(encoding="utf-8-sig") as f:
        source = list(csv.DictReader(f))
    views = {}
    for frame, path in ((75, HOT / "figures/scene-338.npz"), (20, OUT / "art/cup-20.npz")):
        with np.load(path) as z:
            views[frame] = View(dict(z), (0.3, 0.8, 1.0), 420, 260, True, 2)
    freq, merged = distribution()
    history, chosen = epochs()

    def hands():
        header(
            1,
            "왼손은 왜 엄지와 검지만 표시했을까?",
            "양손에서 각각 손가락 다섯 개와 손바닥을 검사한다. 컵과의 거리와 표면 방향이 기준을 만족한 부위만 PRN이 배정한다.",
        )
        g.path([(960, 284), (960, 940)], g.line, 1.6)
        for f, x in zip(SHOTS, [80, 1000], strict=True):
            rows = [r for r in source if int(r["frame"]) == f and r["side"] == "왼손"]
            word(
                x,
                303,
                ("발표 예시   ·   75번 프레임" if f == 75 else "같은 컵   ·   20번 프레임"),
                33,
                nav,
                True,
            )
            v = views[f]
            g.c.save()
            g.c.translate(x, 349)
            g.c.scale(1.13, 1.13)
            v.show(v.w / 2, v.h / 2)
            g.c.restore()
            for j, (side, color) in enumerate([("왼손", LEFT), ("오른손", RIGHT)]):
                count = sum(
                    int(r["accepted"]) for r in source if int(r["frame"]) == f and r["side"] == side
                )
                g.dot(x + 509, 440 + 68 * j, 9, color)
                word(x + 533, 440 + 68 * j, f"{side} 접촉점 {count}개", 27, color, True)
            g.box(x, 663, 836, 63, light)
            cols = [x + 65, x + 295, x + 533, x + 730]
            for cx, txt in zip(cols, ["왼손", "최단 거리", "통과한 점", "담당 팁"], strict=True):
                word(cx, 695, txt, 24, nav, True, "mid")
            for j, r in enumerate(rows[:4]):
                y = 754 + j * 52
                a = int(r["accepted"])
                for cx, txt in zip(
                    cols,
                    [
                        r["digit"],
                        f"{float(r['min_distance_mm']):.2f} mm",
                        f"{a}개",
                        str(r["tip"]) + "번" if a else "—",
                    ],
                    strict=True,
                ):
                    word(cx, y, txt, 26, LEFT if a else gray, a != 0, "mid")
                if j < 3:
                    g.path([(x, y + 26), (x + 836, y + 26)], light, 1.5)
        foot(
            "왼손 새끼손가락과 손바닥은 두 프레임 모두 0개다. 표면 거리 ≤ 5 mm, 법선 내적 ≤ −0.3, 한 손에서 점 3개 이상으로 접촉을 추정했다.  ·  HOT3D P0009  /  002399"
        )

    def cases():
        f = freq["HOT3D val"]
        train = freq["HOT3D train"]
        held = freq["S1 held"]
        header(
            2,
            f"왼손 엄지와 검지만 닿은 장면은 {f['n']}개 중 {f['pair']}개({100*f['pair']/f['n']:.1f}%)",
            "HOT3D 양손 검증에서 3점과 4점에 쓰인 같은 장면을 한 번만 셌다. 장면에 따라 접촉 부위도, 묶음을 배정하는 방식도 달라진다.",
        )
        word(80, 319, "왼손에서 감지한 부위 수", 33, nav, True)
        word(80, 376, "손가락 5개와 손바닥을 합쳐 최대 6곳", 25, gray)
        vals = f["hist"][1:]
        for i, val in enumerate(vals):
            y = 464 + i * 80
            word(80, y, f"{i + 1}곳", 27, nav, True)
            w = val / max(vals) * 603
            g.box(170, y - 18, w, 36, LEFT if i == 3 else "#9EBFC9")
            word(191 + w, y, f"{val}장면", 26, nav, True)
        g.path([(942, 308), (942, 925)], g.line, 1.7)
        word(1000, 319, "접촉을 감지한 뒤 팁을 배정한다", 33, nav, True)
        word(1000, 376, "30 mm 모델의 라운드팁 4개 예측  ·  시드 3", 25, gray)
        word(1000, 469, "왼손 엄지와 검지만 접촉한 8장면", 29, nav, True)
        for j, (cnt, col, name) in enumerate(
            [(merged, LEFT, "한 팁에 묶음"), (f["pair"] - merged, blue, "다른 팁에 나눔")]
        ):
            x = 1000 + 820 * (0 if j == 0 else merged / f["pair"])
            w = 820 * cnt / f["pair"]
            g.box(x, 526, w - 4, 86, col)
            word(x + w / 2, 568, f"{name}   {cnt}장면", 25, g.white, True, "mid", w - 18)
        for y, ttl, cap in [
            (
                705,
                "HOT3D 양손 학습",
                f"왼손 엄지와 검지만 닿은 장면은 {train['n']:,}개 중 {train['pair']}개({100 * train['pair'] / train['n']:.1f}%)였다.",
            ),
            (
                846,
                "12월 9일 자체 시연  ·  S1A2",
                f"왼손이 닿은 부품별 장면 {held['left']}개 중 엄지와 검지만 기록된 경우는 {held['pair']}개였다.",
            ),
        ]:
            word(1000, y, ttl, 27, nav, True)
            word(1000, y + 51, cap, 25, gray, False, "left", 822)
        foot(
            "검증에서 왼손 두 부위가 닿은 29장면 중 8장면이 엄지·검지 조합이었다. HOT3D는 메시로 접촉을 추정하고 자체 시연은 기록된 접촉을 쓴다."
        )

    def curve():
        header(
            3,
            "왜 양손 학습 6회, 혼합 학습 3회로 정했을까?",
            "실험마다 학습량을 맞추기 위해 정한 횟수다. 매 에포크의 검증 ρ를 비교해 가중치를 선택했고, 더 오래 학습하는 경우와 비교하지는 않았다.",
        )
        for j, (name, heading, legend, col, labels) in enumerate(
            (
                (
                    "양손",
                    "양손 지도학습   ·   6에포크",
                    "4,350조건 × 6회   /   학습률 0.0001   /   시드 3",
                    LEFT,
                    (2.65, 2.70, 2.75, 2.8, 2.85, 2.9),
                ),
                (
                    "30 mm",
                    "한 손과 양손 혼합   ·   3에포크",
                    "6,375조건 × 3회   /   학습률 0.00003   /   30 mm 모델",
                    blue,
                    (2.90, 2.94, 2.98, 3.02, 3.06, 3.10),
                ),
            )
        ):
            x = 80 + j * 900
            word(x, 320, heading, 35, nav, True)
            word(x, 380, legend, 25, gray)
            word(x, 454, "검증 ρ" if j == 0 else "시드 3개 평균 검증 ρ", 24, col, True)
            series = history[name]
            n = len(series)

            def py(val, labels=labels):
                return 750 - 245 * (val - labels[0]) / (labels[-1] - labels[0])

            for t in labels:
                y = py(t)
                word(x + 65, y, f"{t:.2f}", 21, gray, False, "end")
                g.path([(x + 83, y), (x + 820, y)], "#D6E2E8", 1.5)
            pts = [(x + 143 + 605 * k / (n - 1), py(v)) for k, v in enumerate(series)]
            g.path(pts, col, 5)
            for i, ((xx, yy), val) in enumerate(zip(pts, series, strict=True)):
                g.dot(xx, yy, 9, col, g.white, 2)
                word(xx, yy - 35, f"{val:.3f}", 24, col, True, "mid")
                word(xx, 792, str(i + 1) + "회", 22, gray, False, "mid")
            msg = (
                f"6회차 검증 ρ가 {max(series):.3f}로 가장 높았다."
                if j == 0
                else "시드 3·17·37에서 각각 3·3·2회차를 선택했다."
            )
            extra = (
                "양손에서 익힌 가중치로 혼합 학습을 시작했다."
                if j == 0
                else f"각 시드에서 선택한 검증 ρ의 평균은 {chosen[name][1]:.3f}이다."
            )
            word(x, 866, msg, 28, nav, True)
            word(x, 921, extra, 24, gray)
        foot(
            "두 단계는 검증 구성이 다르다. 혼합 학습은 양손 4,350조건에 한 손 2,025조건을 더했다.  ·  사전학습 10회 및 자체 시연 파인튜닝 6회는 별도 단계다."
        )

    pdf = cairo.PDFSurface(str(OUT / "qa-contact-and-epochs.pdf"), width * 0.60, height * 0.60)
    for name, method in (("cup-contact", hands), ("left-hand-cases", cases), ("hot3d-epochs", curve)):
        pic = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        g.c = cairo.Context(pic)
        method()
        pic.write_to_png(str(OUT / f"{name}.png"))
        pic.finish()
        g.c = cairo.Context(pdf)
        g.c.scale(0.60, 0.60)
        method()
        g.c.show_page()
    pdf.finish()


if __name__ == "__main__":
    if sys.argv[1:] == ["--geometry"]:
        geometry()
    elif len(sys.argv) == 1:
        draw()
    else:
        raise SystemExit("Run with --geometry to recompute hand distances or no flags for drawing.")
