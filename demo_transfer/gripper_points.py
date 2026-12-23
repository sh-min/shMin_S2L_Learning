"""Export the recorded mixed-tool contacts in the unscaled tabletop coordinate system."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "runs/demo_middle"
MJ = DEMO / "mujoco"
SLOTS = ["엄지", "검지", "중지", "약지", "새끼손가락", "손바닥"]


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(f, rows):
    with f.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load_model(name):
    base = DEMO / name
    pred = base / "predictions.jsonl"
    assert digest(pred) == read(base / "summary.json")["sha256"]
    with pred.open() as handle:
        return {
            (q["id"], q["profile"]): q
            for q in map(json.loads, handle)
            if q["session"] == "261209_S1A2"
            and q["kind"] == "top"
            and q.get("selected")
        }


def as_rows(q, model):
    s = q["selected"]
    pads = s["gripper"]["mesh_pair_m"]
    assert len(s["groups"]) == len(q["profile"])
    assert math.dist(pads[0], s["groups"][0]["mesh_xyz_m"]) < 1e-7
    side = "왼손" if s["groups"][0]["source_slots"][0] < 6 else "오른손"
    for i, g in enumerate(s["groups"]):
        labels = ", ".join(SLOTS[t % 6] for t in g["source_slots"])
        for j, p in enumerate(pads if i == 0 else [g["mesh_xyz_m"]]):
            yield dict(
                frame="K%02d" % q["k"],
                sample=q["id"],
                model=model,
                profile=q["profile"],
                group="G" if i == 0 else f"P{i}",
                contact=f"G{j + 1}" if i == 0 else f"P{i}",
                x_mm=p[0] * 1e3,
                y_mm=p[1] * 1e3,
                z_mm=p[2] * 1e3,
                hand=side,
                regions=labels,
                distance_mm=g["distance_mm"] if j == 0 else "",
                pad_contact_distance_mm=math.dist(*pads) * 1e3 if i == 0 else "",
                gripper_opening_mm=s["gripper"]["width_at_contact_m"] * 1e3
                if i == 0
                else "",
                static_rho=q.get("rho"),
                load="actual" if model.startswith("x1_") else "1N",
            )


def main():
    if not __debug__:
        raise RuntimeError(
            "Run without -O to verify the saved traces and model outputs."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEMO / "s1_finetune/top_contacts")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mixed = load_model("enriched")
    gd = read(MJ / "loads/enriched/261209_S1A2/margin.json")
    assert gd["source"] == digest(DEMO / "enriched/predictions.jsonl")
    byid = {(r["id"], r["profile"]): r for r in gd["rows"]}
    points = []
    for key, q in sorted(mixed.items()):
        m = byid[key]
        assert q["winner"] == m["source"]
        for r in as_rows(q, "enriched"):
            r["same_points_gravity_support"] = int(m["scores"][m["source"]] is not None)
            points.append(r)
    assert len(mixed) == 66 and len(points) == 296
    save(args.out / "gripper-points.csv", points)
    trials = []
    models = {m: load_model(m) for m in ["axis8", "x1_top_adaptive_axis8_local"]}
    for k in [6, 4]:
        for trial, rel in [
            ("기존", "match/K%02d_axis8_standard" % k),
            ("하중 반영", "tip_norm/K%02d_9.75" % k),
        ]:
            folder = MJ / rel
            r = read(folder / "result.json")
            for f, h in [("trace.npz", "trace_sha256"), ("scene.xml", "xml_sha256")]:
                assert r[h] == digest(folder / f)
            assert r["id"] == f"261209_S1A2_K{k:02d}_top" and r["profile"] == "GPPP"
            assert (
                r["axis"] == [1.0, 0.0, 0.0] and abs(r["actual_peak_push_n"] - 5) < 1e-6
            )
            q = models[r["mode"]][r["id"], r["profile"]]
            assert abs(q["rho"] - r["rho"]) < 1e-6
            for row in as_rows(q, r["mode"]):
                row.update(
                    test=trial,
                    duration_s=r["duration"],
                    peak_force_x_N=r["actual_peak_push_n"],
                    max_translation_mm=r["max_mm"],
                    max_rotation_deg=r["max_deg"],
                    passed=int(r["pass_full"]),
                    tip_norm_cap_N=r.get("tip_norm_cap_n", ""),
                    trial_file=rel + "/result.json",
                )
                trials.append(row)
    assert len(trials) == 20
    save(args.out / "gripper-video-points.csv", trials)
    print(
        "Mixed-tool observations",
        len(mixed),
        "points",
        len(points),
        "video points",
        len(trials),
    )


if __name__ == "__main__":
    main()
