"""Read the paired tabletop predictions and recheck the raw surface samples and distances."""

import argparse
import base64
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .common import DATA, RUN

BASE = RUN / "s1_finetune"
RES = BASE / "evaluation/s1_revised"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text())


def csvrows(f):
    with f.open(encoding="utf-8-sig") as fp:
        yield from csv.DictReader(fp)


def key(r):
    return r["id"], r["profile"], r["model"]


def export(here, file, items):
    with (here / file).open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def short(x, n=2):
    return round(float(x), n)


def xyz(a):
    return [short(x, 6) for x in a]


def summary(v):
    return float(np.mean(v))


def direction(normal):
    return 1 if normal[2] >= 2**-0.5 else -1 if normal[2] <= -(2**-0.5) else 0


FINGERS = ["엄지", "검지", "중지", "약지", "새끼손가락", "손바닥"]


def ko(slots):
    return ", ".join(FINGERS[i % 6] for i in slots)


seeds = [3, 17, 37]


def pair(sd):
    return (
        "one_region30" + ("" if sd == 3 else "_s" + str(sd)),
        "margin30_s" + str(sd),
    )


methods = [m for sd in seeds for m in pair(sd)]


def build(here):
    """Validate the frozen experiment and render a standalone local comparison."""
    if not __debug__:
        raise RuntimeError("Run without -O to keep archive integrity checks enabled")
    here.mkdir(exist_ok=True, parents=True)
    choice = read(BASE / "revised/choice.json")
    assert choice["models"]["30"]["selected"] == "margin"
    for sd in seeds:
        a, b = pair(sd)
        cfg = read(BASE / "revised" / b / "protocol.json")
        assert (
            cfg["source"] == a
            and cfg["tuple_penalty"] == 0.4
            and cfg["source_radius_mm"] == 30
        )
        assert (
            cfg["weights"]
            == read(BASE.parent / "condex/architecture" / ("fixed-" + a + ".json"))[
                "checkpoint_sha256"
            ]
        )
    assert (
        digest(RES / "force/by-condition.csv")
        == read(RES / "force/summary.json")["by_condition"]
    )
    records, details, contacts, table = [], [], [], []
    views = {}
    for surface, directory in [("clear", "tip_clear"), ("fixed", "objects")]:
        assert (
            digest(RES / (surface + ".jsonl"))
            == read(RES / (surface + ".json"))["sha256"]
        )
        metrics = {
            key(r): r
            for r in csvrows(RES / "metrics.csv")
            if r["kind"] == "top"
            and r["rule"] == "best"
            and r["surface"] == surface
            and r["unique"] == "True"
            and r["model"] in methods
        }
        first_metrics = {
            key(r): r
            for r in csvrows(RES / "metrics.csv")
            if r["kind"] == "top"
            and r["rule"] == "first"
            and r["surface"] == surface
            and r["unique"] == "True"
            and r["model"] in methods
        }
        forces = {
            key(r): r
            for r in csvrows(RES / "force/by-condition.csv")
            if r["kind"] == "top"
            and r["policy"] == "five"
            and r["unique"] == "True"
            and r["model"] in methods
        }
        assert set(metrics) == set(forces) and len(metrics) == 384
        frames = {
            f["id"] + "_top": t
            for f in read(DATA / "261209_S1A2.json")["frames"]
            for t in f["targets"]
            if t["name"] == "top"
        }
        source = DATA / directory / "obj_000201.npz"
        assert (
            digest(source)
            == read(DATA / "tip_clear/index.json")["objects"]["top"][
                "surface" if surface == "clear" else "original"
            ]
        )
        with np.load(source) as f:
            pts = (f["object_xyz"] + f["mesh_centroid"]) * 1000
            normals = f["object_normal"].astype(float)
            cloud_id = hashlib.sha256(
                f["object_xyz"].tobytes() + f["object_normal"].tobytes()
            ).hexdigest()
        assert len(pts) == 2048
        out = {}
        rows = []
        nsamples = len(details)
        for r in map(json.loads, (RES / (surface + ".jsonl")).open()):
            sid, pr, k = r["id"], r["profile"], r["k"]
            if (sid, pr, methods[0]) not in metrics:
                continue
            assert (
                r["surface"] == cloud_id
                and r["kind"] == "top"
                and sid == f"261209_S1A2_K{k:02d}_top"
            )
            demo = frames[sid]
            slots = np.array(demo["slot_ids"])
            hp = np.array(demo["surface_mesh_m"]) * 1000
            assert len(slots) == len(hp) == r["contacts"] and set(slots // 6) == {
                int(r["side"] == "right")
            }
            assert len(set(np.sign(hp[:, 1]))) == 1
            hand = "왼손" if r["side"] == "left" else "오른손"
            if k not in out:
                out[k] = {
                    "h": [xyz(p) + [int(s % 6)] for p, s in zip(hp, slots)],
                    "side": hand,
                    "data": {},
                }
                for j, (p, s) in enumerate(zip(hp, slots)):
                    if surface == "clear":
                        contacts.append(
                            dict(
                                frame=f"K{k:02d}",
                                hand=hand,
                                contact=j + 1,
                                region=ko([s]),
                                x_mm=p[0],
                                y_mm=p[1],
                                z_mm=p[2],
                            )
                        )
            assert len(pr) not in out[k]["data"]
            samples = out[k]["data"][len(pr)] = {}
            for sd in seeds:
                samples[sd] = []
                for step, model in enumerate(pair(sd)):
                    s = r["results"][model + "_lp"]
                    met = metrics[sid, pr, model]
                    mj = forces[sid, pr, model] if surface == "clear" else None
                    assert len(s["checked"]) == r["matched_beam"] == int(
                        met["budget"]
                    ) and r["matched_beam"] in (4, 8)
                    assert abs((s["rho"] or 0) - float(met["rho"])) < 1e-6
                    assert (s["rho"] or 0) == max(i["rho"] or 0 for i in s["checked"])
                    if mj is not None:
                        assert int(mj["success"]) == sum(
                            int(mj[j]) for j in ["px", "nx", "py", "ny", "pz", "nz"]
                        )
                    tag = "파인튜닝 후" if step else "파인튜닝 전"
                    data = []
                    for stage, ix in [("selected", s["index"]), ("first", 0)]:
                        c = s["checked"][ix]
                        part = np.array(c["part"])
                        assert len(c["anchors"]) == len(pr) and set(
                            np.where(part >= 0)[0]
                        ) == set(slots)
                        gpoints = []
                        ds = []
                        flip = False
                        if stage == "first":
                            mfirst = first_metrics[sid, pr, model]
                            assert abs((c["rho"] or 0) - float(mfirst["rho"])) < 1e-6
                        for j, idx in enumerate(c["anchors"]):
                            sl = np.flatnonzero(part == j)
                            region = np.flatnonzero(np.isin(slots, sl))
                            p = pts[idx]
                            normal = normals[idx]
                            near = region[
                                np.linalg.norm(hp[region] - p, axis=1).argmin()
                            ]
                            distance = float(np.linalg.norm(hp[near] - p))
                            ds.append(distance)
                            across = bool(hp[near, 1] * p[1] < 0)
                            flip |= across
                            if stage == "selected":
                                v = s["selected"]["groups"][j]
                                assert (
                                    v["source_slots"] == sl.tolist()
                                    and v["anchor"] == idx
                                )
                                np.testing.assert_allclose(
                                    np.array(v["mesh_xyz_m"]) * 1000, p, atol=1e-5
                                )
                                np.testing.assert_allclose(
                                    normal, v["mesh_normal"], atol=2e-6
                                )
                                assert abs(v["distance_mm"] - distance) < 0.002
                            face = direction(normal)
                            gpoints.append(
                                xyz(p)
                                + [
                                    face,
                                    (sl % 6).tolist(),
                                    int(near),
                                    short(distance, 6),
                                ]
                            )
                            details.append(
                                dict(
                                    sampling=surface,
                                    frame=f"K{k:02d}",
                                    seed=sd,
                                    n_points=len(pr),
                                    hand=hand,
                                    model=model,
                                    training=tag,
                                    stage=stage,
                                    rank=ix + 1,
                                    tip=j + 1,
                                    regions=ko(sl),
                                    x_mm=p[0],
                                    y_mm=p[1],
                                    z_mm=p[2],
                                    normal_x=normal[0],
                                    normal_y=normal[1],
                                    normal_z=normal[2],
                                    surface={1: "윗면", -1: "아랫면", 0: "옆면"}[face],
                                    distance_mm=distance,
                                    nearest_hand_contact=int(near + 1),
                                    other_half=int(across),
                                    rho_N=c["rho"],
                                    anchor=idx,
                                )
                            )
                        assert abs(max(ds) - c["max_distance_mm"]) < 0.002
                        if stage == "first":
                            assert abs(max(ds) - float(mfirst["max_mm"])) < 0.002
                        if stage == "selected":
                            assert abs(max(ds) - float(met["max_mm"])) < 0.002
                            assert int(met["gravity_support"]) == int(
                                s["x1_rho"] is not None
                            )
                        row = dict(
                            sampling=surface,
                            frame=f"K{k:02d}",
                            seed=sd,
                            n_points=len(pr),
                            hand=hand,
                            model=model,
                            training=tag,
                            stage=stage,
                            rank=ix + 1,
                            candidates=len(s["checked"]),
                            rho_N=c["rho"] or 0,
                            support_1N=int(c["rho"] is not None),
                            mean_gap_mm=summary(ds),
                            max_gap_mm=max(ds),
                            other_half=int(flip),
                            gravity_support=met["gravity_support"]
                            if stage == "selected"
                            else "",
                            passed_out_of_6=mj["success"]
                            if stage == "selected" and surface == "clear"
                            else "",
                        )
                        rows.append(row)
                        data.append(
                            [
                                gpoints,
                                short(c["rho"], 6) if c["rho"] is not None else None,
                                ix + 1,
                            ]
                        )
                    samples[sd].append(
                        [
                            *data,
                            int(mj["success"]) if surface == "clear" else None,
                            int(met["gravity_support"]),
                            len(s["checked"]),
                        ]
                    )
        assert len(out) == 33 and len(rows) == 768 and len(details) - nsamples == 2676
        assert Counter(
            x["n_points"]
            for x in rows
            if x["stage"] == "selected"
            and x["seed"] == 3
            and x["model"] == "one_region30"
        ) == {3: 33, 4: 31}
        views[surface] = out
        records.extend(rows)
        for count in [3, 4, None]:
            for t in ["파인튜닝 전", "파인튜닝 후"]:
                z = [
                    r
                    for r in rows
                    if r["stage"] == "selected"
                    and (count is None or r["n_points"] == count)
                    and r["training"] == t
                ]
                item = dict(
                    sampling=surface,
                    n=count or "전체",
                    model=t,
                    conditions=len(z) // 3,
                    predictions=len(z),
                    rho_N=summary([r["rho_N"] for r in z]),
                    mean_max_gap_mm=summary([r["max_gap_mm"] for r in z]),
                    median_max_gap_mm=np.median([r["max_gap_mm"] for r in z]),
                    other_half=sum(r["other_half"] for r in z),
                    gravity_support=sum(int(r["gravity_support"]) for r in z),
                    passed=sum(int(r["passed_out_of_6"]) for r in z)
                    if surface == "clear"
                    else "",
                    trials=6 * len(z) if surface == "clear" else "",
                )
                table.append(item)
                print(
                    surface,
                    count,
                    t,
                    "n",
                    len(z),
                    "rho",
                    short(item["rho_N"], 3),
                    "gap",
                    short(item["mean_max_gap_mm"], 1),
                    "other half",
                    item["other_half"],
                )
    assert views["clear"].keys() == views["fixed"].keys()
    for k, f in views["clear"].items():
        assert (
            f["h"] == views["fixed"][k]["h"] and f["side"] == views["fixed"][k]["side"]
        )
        f["fixed"] = views["fixed"][k]["data"]
        assert f["data"].keys() == f["fixed"].keys()

    def motion_key(r):
        return tuple(
            r[k]
            for k in (
                "sampling",
                "frame",
                "seed",
                "n_points",
                "stage",
                "hand",
                "regions",
            )
        )

    before = {motion_key(r): r for r in details if r["training"] == "파인튜닝 전"}
    after = {motion_key(r): r for r in details if r["training"] == "파인튜닝 후"}
    assert len(before) == len(after) == len(details) // 2
    moves = []
    for k, x in before.items():
        if k not in after:
            continue
        y = after[k]
        d = [float(y[a + "_mm"]) - float(x[a + "_mm"]) for a in "xyz"]
        moves.append(
            dict(
                sampling=k[0],
                frame=k[1],
                seed=k[2],
                n_points=k[3],
                stage=k[4],
                hand=k[5],
                regions=k[6],
                before_model=x["model"],
                after_model=y["model"],
                before_tip=x["tip"],
                after_tip=y["tip"],
                dx_mm=d[0],
                dy_mm=d[1],
                dz_mm=d[2],
                displacement_mm=float(np.linalg.norm(d)),
            )
        )
    export(here, "motions.csv", moves)
    export(here, "points.csv", details)
    export(here, "hand-contacts.csv", contacts)
    export(here, "by-condition.csv", records)
    export(here, "summary.csv", table)
    with np.load(DATA / "draw/top.npz") as f:
        vertices = np.round(f["v"] * 1000 * 50).astype("<i2")
        faces = f["f"].astype("<u2")
        assert (
            faces.max() < len(vertices) < 65535
            and np.max(np.abs(vertices.astype(float) / 50 - f["v"] * 1000)) < 0.011
        )
        mesh = base64.b64encode(vertices.tobytes() + faces.tobytes()).decode()
    pack = {"mesh": mesh, "length": len(vertices), "frames": views["clear"]}
    template = Path(__file__).with_name("s1_top_view.html").read_text(encoding="utf-8")
    if template.count("DATA_TOKEN") != 1:
        raise ValueError("Broken comparison template")
    payload = json.dumps(
        pack, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", chr(92) + "u003c")
    (here / "top-viewer.html").write_text(
        template.replace("DATA_TOKEN", payload), encoding="utf-8"
    )
    print("Saved", here)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "top_contacts")
    build(parser.parse_args().out)
