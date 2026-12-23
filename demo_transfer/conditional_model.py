"""A shared support and decoding protocol for fixed-partition conditional predictors.

Original architecture is imported from the pinned Git tree. No upstream files
are modified. Transfer checks load released weights. Architecture comparisons
create fresh networks and use identical labeled tuples.
"""

from collections import Counter
from statistics import fmean, median
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from contactnet.model import ContactNet
from contactnet.teacher import condition, score
from contactnet.decoding import geometry
from contactnet.data import observation
from .architecture import load as load_tro
from .conditional_teacher import OUT, verify_queries, validate_record
from .condex_predict import eligible_cases
from .condex_hot3d import HOT
from .condex_original import Original
from .scenes import key_name

NAMES = ("original", "focused", "ahead")
MECHANICS = ("closure", "preview", "axis")
BOX = ("box", "axis_box")
FAMILIES = {
    "standard": NAMES,
    "mechanics": MECHANICS,
    "matched": ("original", "ahead", "axis"),
    "box": BOX,
}


class Population:
    def __init__(self, ds):
        self.ds = ds
        self.folder = OUT / ds
        self.info = verify_queries(ds, self.folder)
        self.task = self.info["task"]
        self.rows = self.info["rows"]
        self.index = [
            (j, p)
            for j, r in enumerate(self.rows)
            for p in (r["labeled"] if ds == "train" else r["profiles"])
        ]
        if len(set(self.index)) != len(self.index) or not self.index:
            raise ValueError("Population mismatch")
        self.fixed = {}
        if ds in ("fixed", "clear"):
            self.fixed = {
                key_name(e, n): obs for e, n, ts, obs in eligible_cases(False, ds == "clear")
            }
            if set(self.fixed) != {m["id"] for m in self.rows}:
                raise ValueError("Unmatched S1 observations")

    def item(self, index):
        j, p = self.index[index]
        row = self.rows[j]
        data = torch.load(self.folder / row["file"], map_location="cpu", weights_only=True)
        if data["id"] != row["id"]:
            raise ValueError("Cached input changed")
        if self.ds in ("fixed", "clear"):
            obs = self.fixed[data["id"]]
            block = row["session"]
            kind = row["kind"]
        else:
            obs = observation(HOT, (row["clip"], row["row"]))
            block = obs["meta"]["sequence"]
            kind = str(obs["meta"]["object_id"])
        if data["meta"] != obs["meta"]:
            raise ValueError("Input drift")
        q = condition(obs, self.task, p)
        q = dict(q, inputs=dict(q["inputs"], history=np.zeros_like(q["inputs"]["history"])))
        attrs = data["conditions"][p]
        # Keep training targets outside the structure visible to the predictors.
        x = dict(
            features=data["features"], part=attrs["part"], mask=attrs["mask"], ug=attrs["ug"], q=q
        )
        if not torch.all(x["mask"].sum(1) >= len(p)):
            raise ValueError("Insufficient common mask")
        case = dict(id=data["id"], profile=p, block=block, kind=kind)
        return case, x, attrs.get("target")


class Models:
    def __init__(self, device, seed, mode="scratch", names=NAMES):
        if mode not in ("scratch", "frozen"):
            raise ValueError("Unknown initialization")
        self.device = device
        self.seed = seed
        self.original = Original("cpu")
        self.models = {}
        self.mode = mode
        self.names = names
        for name in names:
            torch.manual_seed(seed)
            if name == "original":
                if mode == "frozen":
                    net = self.original.two
                else:
                    net = type(self.original.two)(self.original.vocab, d_pf=11, d_ptf=10)
                    if any(
                        k in self.original.two.state_dict()
                        and v.shape != self.original.two.state_dict()[k].shape
                        for k, v in net.state_dict().items()
                    ):
                        raise ValueError("Unexpected original architecture")
                    if all(
                        torch.equal(a, b)
                        for a, b in zip(
                            net.parameters(), self.original.two.parameters(), strict=True
                        )
                    ):
                        raise ValueError("Expected a fresh Net2")
            elif name in BOX:
                if mode != "scratch":
                    raise ValueError("Box descriptors are experimental")
                from contactnet.box_decoder import BoxDecoder

                net = BoxDecoder(axes=(name == "axis_box"))
            elif name in MECHANICS:
                if mode != "scratch":
                    raise ValueError("No deployed version for this conditional trial")
                from contactnet.axis_decoder import AxisDecoder, PreviewOnly

                net = {
                    "closure": lambda: ContactNet(relational=True, closure=True),
                    "preview": PreviewOnly,
                    "axis": AxisDecoder,
                }[name]()
            elif name in ("focused", "ahead", "prn_stats"):
                mechanical = name != "focused"
                if mode == "frozen":
                    net = load_tro(name)[0]
                else:
                    if name == "prn_stats":
                        raise ValueError(
                            "Partition scoring has no gradient with a fixed assignment"
                        )
                    net = ContactNet(relational=True, closure=mechanical, lookahead=mechanical)
            else:
                raise ValueError("Unknown model")
            self.models[name] = net.to(device).eval()
        if mode == "scratch" and "focused" in names and "ahead" in names:
            # The ablation and full model start with identical common parameters.
            base = self.models["focused"].state_dict()
            other = self.models["ahead"].state_dict()
            if not set(base).issubset(other):
                raise ValueError("Cannot align common parameters")
            other.update(base)
            self.models["ahead"].load_state_dict(other, strict=True)
        self.params = {
            name: sum(p.numel() for p in net.parameters()) for name, net in self.models.items()
        }

    def to_device(self, x):
        return dict(
            x,
            mask=x["mask"].to(self.device),
            ug=x["ug"].to(self.device),
            features={k: v.to(self.device) for k, v in x["features"].items()},
        )

    def encode(self, name, x):
        net = self.models[name]
        if name == "original":
            run = dict(
                x["features"],
                cond_ug=x["ug"][None],
                cond_mask=x["mask"][None],
                cond_n=torch.tensor([len(x["q"]["profile"])], device=self.device),
            )
            _, _, z, h = net.embed(run)
            return run, z, h
        return net.prepare(x["q"], [x["part"]])

    def step(self, name, x, state, i, prefix, cache):
        if name == "original":
            run, z, h = state
            b = len(prefix)
            batch = {
                k: run[k].expand(b, *run[k].shape[1:])
                for k in ("cond_n", "cond_pos", "cond_nrm", "cond_mask")
            }
            _, _, lp = next(
                self.models[name].chain_logits(
                    z.expand(b, -1, -1), h.expand(b, -1, -1), batch, prefix, k_from=i, k_to=i + 1
                )
            )
            cache = None
        else:
            group = prefix.new_zeros(len(prefix))
            lp, cache = self.models[name].step(state, group, i, prefix, cache)
        valid = x["mask"][i].expand(len(prefix), -1).clone()
        valid.scatter_(1, prefix, False)
        logits = lp.masked_fill(~valid, -torch.inf)
        return F.log_softmax(logits, dim=1), cache

    def loss(self, name, x, targets, power=4.0):
        if self.mode != "scratch":
            raise ValueError("Frozen checkpoint")
        labels = torch.tensor([c["anchors"] for c in targets], device=self.device)
        values = torch.tensor([c["rho"] for c in targets], device=self.device)
        if len(labels) == 0 or labels.shape[1] != len(x["q"]["profile"]):
            raise ValueError("Missing targets")
        state = self.encode(name, x)
        chain = torch.zeros_like(values)
        cache = None
        for i in range(labels.shape[1]):
            lp, cache = self.step(name, x, state, i, labels[:, :i], cache)
            chain = chain + lp.gather(1, labels[:, i, None]).squeeze(1)
        return -((power * values.log1p()).softmax(0) * chain).sum() / labels.shape[1]

    def beam(self, name, x, state, width):
        prefix = torch.empty((1, 0), dtype=torch.long, device=self.device)
        vals = torch.zeros(1, device=self.device)
        cache = None
        for i in range(len(x["q"]["profile"])):
            lp, cache = self.step(name, x, state, i, prefix, cache)
            scores = vals[:, None] + lp
            vals, order = scores.flatten().topk(width)
            parent = order // lp.shape[1]
            prefix = torch.cat((prefix[parent], (order % lp.shape[1])[:, None]), 1)
            if cache is not None:
                cache = cache[parent]
        result = [
            dict(anchors=a, part=x["part"], log_probability=b)
            for a, b in zip(prefix.tolist(), vals.tolist())
        ]
        if not all(np.isfinite(c["log_probability"]) for c in result):
            raise ValueError("Insufficient conditional support")
        return result

    @torch.inference_mode()
    def evaluate(self, data, full=False, limit=None, writer=None):
        if data.ds == "train":
            raise ValueError("Require held-out inputs")
        for net in self.models.values():
            net.eval()
        results = []
        for i in range(min(limit or len(data.index), len(data.index))):
            case, inp, labels = data.item(i)
            if labels is not None:
                raise ValueError("Unexpected answer key")
            x = self.to_device(inp)
            paths = {}
            for name in self.names:
                state = self.encode(name, x)
                paths[name] = {"beam": self.beam(name, x, state, 4)}
                if full:
                    paths[name]["greedy"] = self.beam(name, x, state, 1)
            q = x["q"]
            memo = {}
            for name, modes in paths.items():
                geometry(q, [c for candidates in modes.values() for c in candidates])
                for mode, candidates in modes.items():
                    for c in candidates:
                        ids = tuple(c["anchors"])
                        if len(set(ids)) != len(ids) or not all(
                            inp["mask"][j, a].item() for j, a in enumerate(ids)
                        ):
                            raise ValueError("Invalid common prediction")
                        if ids not in memo:
                            memo[ids] = score(q, ids, data.task, x["part"])
                        c["rho"] = memo[ids]
                    c = max(candidates, key=lambda z: z["rho"] if z["rho"] is not None else -1.0)
                    results.append(
                        dict(
                            **case,
                            policy=mode,
                            method=name,
                            rho=c["rho"],
                            max_mm=c["max_distance_mm"],
                        )
                    )
            if writer:
                writer(dict(case, paths=paths))
        return results


def summary(rows):
    groups = {}
    for r in rows:
        for p in ("all", r["profile"]):
            for k in ("all", r["kind"]):
                groups.setdefault((r["method"], r["policy"], k, p), []).append(r)
    out = []
    for (name, mode, kind, p), group in sorted(groups.items()):
        out.append(
            dict(
                method=name,
                policy=mode,
                kind=kind,
                profile=p,
                n=len(group),
                avg_rho=fmean(r["rho"] or 0.0 for r in group),
                feasible=sum(r["rho"] is not None for r in group),
                near=sum(r["rho"] is not None and r["max_mm"] <= 10 for r in group),
                median_max_mm=median(r["max_mm"] for r in group),
            )
        )
    return out
