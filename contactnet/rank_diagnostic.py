"""Validation only: compare partition ordering while holding the decoded CAN beams fixed."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .experiment import create_model, labeled
from .quality import load_scorer
from .decoding import estimate
from .teacher import proposals, score

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def measure(args):
    cfg = torch.load(args.init, map_location="cpu", weights_only=True)["details"]
    with (args.labels / "train.jsonl").open() as f:
        if json.loads(next(f)) != cfg:
            raise ValueError("Need labels matching model")
    settings = SimpleNamespace(
        **cfg["split"],
        device=args.device,
        data=args.data,
        labels=args.labels,
        command="predict",
        init=args.init,
    )
    model = create_model(settings).eval()
    scorer = load_scorer(args.quality, cfg["task"], cfg["split"], args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "partitions.jsonl"
    with path.with_suffix(".tmp").open("w") as stream:
        for count, (q, rows) in enumerate(labeled(settings, "val", None), 1):
            parts = proposals(q, cfg["partitions"], cfg["seed"])
            if parts != [g["part"] for g in rows]:
                raise ValueError("Inconsistent partition proposals")
            z = model.prepare(q, parts)
            primary = z["rank"].tolist()
            predicted = z["quality"].tolist()
            proto = z["dist"].argmin(-1).tolist()
            candidates = [dict(part=p, anchors=a) for p, a in zip(parts, proto)]
            estimate(q, candidates, cfg["task"], scorer)
            generated = model.predict(q, parts, 4, len(parts))
            details = []
            memo = {}
            for j, part in enumerate(parts):
                subset = [c for c in generated if c["part"] == part]
                scores = []
                for c in subset:
                    key = tuple(c["anchors"])
                    if key not in memo:
                        memo[key] = score(q, key, cfg["task"], part)
                    scores.append(memo[key])
                details.append(
                    dict(
                        part=part,
                        rank=primary[j],
                        quality=predicted[j],
                        prototype=candidates[j]["predicted_utility"],
                        logprob=subset[0]["log_probability"],
                        scores=scores,
                        teacher=max(t["rho"] or 0.0 for t in rows[j]["tuples"]),
                    )
                )
            stream.write(
                json.dumps(
                    dict(meta=q["meta"], profile=q["profile"], parts=details),
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            if count == 1 or count % 100 == 0:
                print(count, flush=True)
            if args.limit and count >= args.limit:
                break
    path.with_suffix(".tmp").replace(path)
    summary = statistics(path)
    (args.out / "partitions.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def statistics(path):
    stats = defaultdict(lambda: defaultdict(list))
    for r in map(json.loads, path.open()):
        parts = r["parts"]
        if len(parts) < 2:
            continue
        for p in parts:
            p["achieved"] = max(x or 0 for x in p["scores"])
        per = stats[r["profile"]]
        for key in ("rank", "quality", "prototype", "logprob", "teacher", "achieved"):
            order = sorted(parts, key=lambda p: -p[key])
            per[key].append(
                [order[0]["achieved"], max(p["achieved"] for p in order[:2]), order[0]["teacher"]]
            )
        values = [p["achieved"] for p in parts]
        per["random"].append(
            [
                np.mean(values),
                np.mean([max(a, b) for a, b in combinations(values, 2)]),
                np.mean([p["teacher"] for p in parts]),
            ]
        )
    return {
        p: {
            k: dict(queries=len(v), best4=float(m[0]), best8=float(m[1]), teacher=float(m[2]))
            for k, v in results.items()
            for m in [np.mean(v, axis=0)]
        }
        for p, results in stats.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("init", "quality", "labels", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "processed/hot3d")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int)
    measure(p.parse_args())
