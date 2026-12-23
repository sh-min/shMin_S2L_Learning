"""Test the opt-in axis branch on supervised public data, without updating any weights."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import torch
from .experiment import create_model, labeled, snapshot

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "runs/hot3d_study"


def check(device):
    labels = STUDY / "single_mix"
    with (labels / "train.jsonl").open() as f:
        cfg = json.loads(next(f))
        count = lambda r: sum(c["feasible"] for g in r["candidates"] for c in g["tuples"])
        maximum = max(count(json.loads(line)) for line in f)
    torch.manual_seed(3)
    opts = dict(
        data=ROOT / "processed/hot3d",
        labels=labels,
        command="fit",
        device=device,
        init=STUDY / "prn_stats/fit.best.pt",
        **cfg["split"],
    )
    base = create_model(SimpleNamespace(**opts)).eval()
    model = create_model(SimpleNamespace(**opts, round_axes=True)).eval()
    found = set()
    saved = False
    for q, rows in labeled(SimpleNamespace(**opts), "train", None, None):
        size = count(dict(candidates=rows))
        if not size or (q["profile"] in found and size < maximum):
            continue
        groups = [r["part"] for r in rows]
        found.add(q["profile"])
        with torch.no_grad():
            a = base.prepare(q, groups)
            b = model.prepare(q, groups)
            for key in ("rank", "quality", "feasible", "point"):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            assert base.predict(q, groups) == model.predict(q, groups)
        for metric in (False, True):
            model.zero_grad(set_to_none=True)
            loss, _ = model.supervised(q, rows, 1.0, 8.0, 2.0, metric_targets=metric)
            if not metric:
                with torch.no_grad():
                    ref, _ = base.supervised(q, rows, 1.0, 8.0, 2.0)
                torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-6)
            loss.backward()
            for branch in (model.preview.axis, model.complete.axis):
                if not 0 < float(branch[-1].weight.grad.norm()) < float("inf"):
                    raise ValueError("Missing gradients")
            g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            print(
                "supervised",
                q["profile"],
                size,
                "/",
                maximum,
                "tuples",
                metric,
                float(loss.detach()),
                float(g),
                "peak MiB",
                round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0,
                flush=True,
            )
        if not saved:
            with tempfile.TemporaryDirectory() as directory:
                o = SimpleNamespace(**opts, round_axes=True, out=Path(directory))
                snapshot(o, model, 1, dict(score=0.0), cfg)
                restored = create_model(
                    SimpleNamespace(
                        init=o.out / "fit.pt", **cfg["split"], device=device, command="predict"
                    )
                )
                if not restored.round_axes or not restored.partition_mechanics:
                    raise ValueError("Flags lost")
                for k, w in restored.state_dict().items():
                    torch.testing.assert_close(w, model.state_dict()[k])
                del restored
            saved = True
        if len(found) == 2 and size == maximum:
            break
    if len(found) != 2 or not saved:
        raise ValueError("Profiles missing")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    check(p.parse_args().device)
