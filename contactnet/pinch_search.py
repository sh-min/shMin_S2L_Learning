"""Local proposals with explicit holding-group coverage and no learned generator."""

import numpy as np
from .teacher import search_rng, group_dist
from .articulated import group_links
from .decoding import geometry


def sample_regions(q, parts, count, seed=3):
    """Independent draws at several metric scales, interleaved across parts.

    Scores describe the draw distribution only. The routine has no access to
    LP scores, precomputed candidate labels or any network parameters.
    """
    if count < 1 or not parts:
        return []
    ns = len(q["surf"]["points"])
    m = len(q["profile"])
    sites = q["pinch"]["anchor"]
    block = np.unpackbits(q["pinch"]["blocked"], axis=1).astype(bool)
    lookup = np.full(ns, -1, int)
    lookup[sites] = np.arange(len(sites))
    result = [None] * count
    for j, part in enumerate(parts):
        rows = np.arange(j, count, len(parts))
        n = len(rows)
        if not n:
            continue
        rng = search_rng(q, seed, part)
        radii = np.resize(np.array([1.5, 4.0, 8.0, 4.0, 12.0, 3.0, 6.0, 2.5]), n)
        d = group_dist(q, part) * float(q["surf"]["radius"]) * 1000.0
        # Keep legal candidates on the correct link even when the opposite
        # face is closer in a folded scene.
        links = group_links(q, part) if "point_link" in q else None
        anchors = np.full((n, m), -1, int)
        lp = np.full(n, -np.log(len(parts)))
        for i in range(m):
            if i == 0:
                idx = sites if links is None else sites[q["point_link"][sites] == links[0]]
                valid = np.ones((n, len(idx)), bool)
            else:
                idx = np.arange(ns) if links is None else np.flatnonzero(q["point_link"] == links[i])
                valid = ~block[lookup[anchors[:, 0], None], idx[None]]
                for h in range(i):
                    valid &= idx[None] != anchors[:, h, None]
            if not valid.any(1).all():
                raise ValueError("Incomplete proposal")
            # Inverse CDF sampling over the actual feasible set after masking.
            costs = np.where(valid, d[i, idx][None], np.inf)
            w = np.exp(-(costs - costs.min(1, keepdims=True)) / radii[:, None])
            c = np.cumsum(w, axis=1)
            u = rng.random(n) * c[:, -1]
            k = (c <= u[:, None]).sum(1)
            if not valid[np.arange(n), k].all():
                raise ValueError("Invalid sample")
            anchors[:, i] = idx[k]
            lp += np.log(w[np.arange(n), k] / c[:, -1])
        for r, x, v, b in zip(rows, anchors, lp, radii):
            result[r] = dict(part=part, anchors=x.tolist(), log_probability=float(v), scale_mm=float(b))
    geometry(q, result)
    return result
