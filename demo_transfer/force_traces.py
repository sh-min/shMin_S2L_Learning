"""Rerun every leg trial under the same constant preload and preserve the actual 3-D poses.

One chart entry = one independently integrated simulation. Recheck the original
full-resolution judgments before downsampling trajectories to 10 ms for display.
"""

import argparse, json, time
from pathlib import Path
import numpy as np
from .common import save_npz, save_json, digest
from .condex_tables import BASE, AXES
from .condex_mujoco import query, reduce_result
from .mj_run import run
from .mj_scene import build, clear_start
from .one_tip import trace_pack
from .preload_testbed import load_inputs
from .preload_report import load
from .preload import BASE as PRELOAD, FIXED

ROOT = BASE / "force-traces"
SEEDS = (3, 17, 37)
SOURCES = {"deployed": ("paired_frozen", "original_lp")}
for seed in SEEDS:
    SOURCES["original" + str(seed)] = (f"paired_seed{seed}_e24", "original_lp")
    SOURCES["ahead" + str(seed)] = (f"paired_seed{seed}_e24", "ahead_lp")
    SOURCES["axis" + str(seed)] = (f"paired_seed{seed}_mechanics", "axis_lp")


def make(tag):
    name, method = SOURCES[tag]
    src, rows = load_inputs(name)
    outputs = {}
    fingerprints = {}
    for axis in AXES:
        outputs[axis], fingerprints[axis] = load(name, axis + "_5N_500us")
    folder = ROOT / tag
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "records.jsonl"
    options = dict(
        source=src, fingerprints=fingerprints, name=name, method=method, policy="five", axes=AXES
    )
    settings = folder / "config.json"
    if settings.exists() and json.loads(settings.read_text()) != options:
        raise ValueError("Inputs changed")
    save_json(settings, options)
    done = {}
    if path.exists():
        for z in map(json.loads, path.read_text().splitlines()):
            key = z["id"], z["profile"], z["axis"]
            if key in done or digest(folder / z["file"]) != z["sha256"]:
                raise ValueError("Modified trajectory")
            done[key] = z
    start = time.monotonic()
    expected = set()
    with path.open("a") as stream:
        for (identity, p), row in sorted(rows.items()):
            if row["kind"] != "leg":
                continue
            item = query(row, method)
            m, d, xml, meta = build(item)
            clear_start(m, d, xml, meta)
            normals = [g["world_normal"] for g in item["selected"]["groups"]]
            forces = np.tile([0.0, 0.0, FIXED], (len(p), 1))
            for axis, direction in AXES.items():
                key = identity, p, axis
                expected.add(key)
                if key in done:
                    continue
                full, v = run(
                    "preload/" + method + "/five",
                    identity,
                    p,
                    push=5.0,
                    axis=direction,
                    dt=0.0005,
                    preload=PRELOAD,
                    row=item,
                    clear=True,
                    load="gravity",
                    exact=True,
                    bias=forces,
                )
                event = reduce_result(row, method, full)
                result = outputs[axis][identity, p, method]["five"]
                if full["object_driven"] or any(result[k] != event[k] for k in event):
                    raise ValueError(("Reproduction failed", tag, key))
                states = trace_pack(m, d, v, meta["tips"], meta["bodies"][0])
                if (
                    not np.isfinite(states).all()
                    or abs(float(states[-1, 0]) - event["end_s"]) > 1e-6
                ):
                    raise ValueError("Corrupt frames")
                fn = f"{row['k']:02d}_{p}_{axis}.npz"
                save_npz(folder / fn, states=states)
                z = dict(
                    event,
                    k=row["k"],
                    axis=axis,
                    normals=normals,
                    file=fn,
                    sha256=digest(folder / fn),
                    frames=len(states),
                    steps=len(v["time"]),
                )
                done[key] = z
                stream.write(json.dumps(z, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                if len(done) == 1 or len(done) % 60 == 0:
                    print(tag, len(done), round(time.monotonic() - start, 1), flush=True)
    if len(expected) != 252 or expected != set(done):
        raise ValueError("Missing trials")
    result = dict(
        options=options,
        n=len(done),
        strict=sum(r["strict"] for r in done.values()),
        steps=sum(r["steps"] for r in done.values()),
        frames=sum(r["frames"] for r in done.values()),
        sha256=digest(path),
    )
    save_json(folder / "summary.json", result)
    print(tag, result["n"], result["strict"], "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", choices=list(SOURCES), nargs="+")
    for t in p.parse_args().tags:
        make(t)
