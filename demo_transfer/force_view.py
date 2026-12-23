"""Pack verified MuJoCo joint trajectories and local CAD geometry in a standalone viewer."""

import base64, gzip, html, json, os, subprocess
from pathlib import Path
import numpy as np
from .common import ROOT, digest, save_json
from .webdata import NODE, SOURCE, vertices
from .condex_tables import BASE, read, AXES
from .force_traces import ROOT as TRACES, SOURCES, SEEDS
from .preload_report import load


def compress(b):
    return base64.b64encode(gzip.compress(b, 6, mtime=0)).decode("ascii")


def entry(row, folder):
    p = folder / row["file"]
    if digest(p) != row["sha256"]:
        raise ValueError("Edited trace")
    with np.load(p, allow_pickle=False) as temp:
        t = temp["states"].astype(float)
    m = len(row["profile"])
    if t.shape != (row["frames"], 14 + 4 * m):
        raise ValueError("Wrong frame layout")
    # Rows contain t, translation, angle, push, m normal forces, body xyz,
    # quaternion wxyz, COM xyz and m world-space tip centers, in that order.
    scales = np.array([1e5, 1e3, 1e3, 1e4] + [1e4] * m + [1e6] * (10 + 3 * m))
    quant = np.rint(t * scales)
    if abs(quant).max() > 2**30 or np.max(np.abs(t - quant / scales) * scales) > 0.5001:
        raise ValueError("Quantization error")
    delta = np.diff(quant, axis=0, prepend=np.zeros_like(quant[:1])).astype("<i4")
    if not np.array_equal(delta.cumsum(0), quant):
        raise ValueError("Overflow")
    active = ((t[:, 4 : 4 + m] > 0.1) @ (2 ** np.arange(m))).astype(np.uint8)
    stream = np.vstack((delta.T, active.astype("<i4")[None])).astype("<i4").tobytes()
    reasons = []
    if not row["clean"]:
        reasons.append("초기 겹침")
    if not row["pose_hold"]:
        reasons.append("자세 이탈")
    if min(row["on"], row["end_on"]) < 0.8 and row["end_s"] >= 1.999:
        reasons.append("동시 접촉 부족")
    if row["max_tip_n"] > 10:
        reasons.append("수직력 초과")
    if row["bad_collision"]:
        reasons.append("충돌")
    if bool(reasons) == bool(row["strict"]):
        raise ValueError("Inconsistent verdict")
    meta = {
        k: row[k]
        for k in [
            "id",
            "k",
            "axis",
            "strict",
            "first_exit",
            "near",
            "rho",
            "max_distance_mm",
            "max_tip_n",
            "max_mm",
            "max_deg",
            "normals",
            "on",
            "end_on",
            "frames",
            "prepush",
        ]
    }
    meta.update(tips=m, why=reasons)
    return meta, compress(stream)


def collect():
    audit = {}
    labels = {}
    data = {}
    buffers = []
    keys = None
    for tag, (name, method) in SOURCES.items():
        folder = TRACES / tag
        cfg = json.loads((folder / "summary.json").read_text())
        options = cfg["options"]
        if (
            options["name"] != name
            or options["method"] != method
            or cfg["n"] != 252
            or options["policy"] != "five"
        ):
            raise ValueError("Incorrect decoder or load")
        results = {}
        for ax in AXES:
            out, stamp = load(name, ax + "_5N_500us")
            if stamp != options["fingerprints"][ax]:
                raise ValueError("Changed test records")
            results[ax] = out
        entries = {}
        for r in read(folder / "records.jsonl", cfg):
            idx = f"{r['k']}-{len(r['profile'])}-{r['axis']}"
            ref = results[r["axis"]][r["id"], r["profile"], method]["five"]
            for k in (
                "strict",
                "prepush",
                "end_s",
                "max_mm",
                "max_deg",
                "max_tip_n",
                "rho",
                "near",
                "first_exit",
            ):
                if r[k] != ref[k]:
                    raise ValueError(("Changed outcome", idx, k))
            if idx in entries or r["kind"] != "leg":
                raise ValueError("Repeated trajectory")
            z, b = entry(r, folder)
            z["i"] = len(buffers)
            buffers.append(b)
            entries[idx] = z
            if labels.setdefault(r["k"], r["id"]) != r["id"]:
                raise ValueError("Incompatible frame")
        if keys is None:
            keys = set(entries)
        if (
            keys != set(entries)
            or len(keys) != 252
            or sum(x["strict"] for x in entries.values()) != cfg["strict"]
        ):
            raise ValueError("Wrong trial list")
        data[tag] = entries
        audit[tag] = dict(summary=digest(folder / "summary.json"), n=cfg["n"], strict=cfg["strict"])
        print(tag, cfg["strict"], flush=True)
    if len(labels) != 21 or len(buffers) != 2520:
        raise ValueError("Missing scenes")
    return (
        dict(mesh=vertices("leg"), axes=AXES, seeds=SEEDS, ids=sorted(labels), data=data),
        buffers,
        audit,
    )


def render():
    meta, buffers, stats = collect()
    encoded = compress(json.dumps(meta, separators=(",", ":"), allow_nan=False).encode())
    code = subprocess.check_output(
        [
            "node",
            "-e",
            "process.stdout.write(require('esbuild').buildSync({entryPoints:['demo_transfer/force_view.js'],bundle:true,minify:true,format:'iife',write:false,nodePaths:[process.env.NODE_PATH]}).outputFiles[0].text)",
        ],
        cwd=ROOT,
        env={**os.environ, "NODE_PATH": str(NODE)},
    ).decode()
    credits = html.escape((NODE / "three/LICENSE").read_text())
    document = (SOURCE / "force_view.html").read_text()
    document = (
        document.replace("@@HEAD@@", encoded)
        .replace("@@DATA@@", "\n".join(buffers))
        .replace("@@CODE@@", code.replace("</script", "<\\/script"))
        .replace("@@CREDITS@@", credits)
    )
    out = BASE / "force-viewer.html"
    out.with_suffix(".tmp").write_text(document)
    out.with_suffix(".tmp").replace(out)
    save_json(
        TRACES / "viewer.json",
        dict(experiments=stats, n=len(buffers), sha256=digest(out), bytes=out.stat().st_size),
    )
    print(out, out.stat().st_size, flush=True)


if __name__ == "__main__":
    render()
