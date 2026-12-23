"""Compare a sample of both reconstructed hands per sequence to smplx.MANO.

The reference library and the preprocessing dependencies may live in separate
Python environments. Only read trusted official ARCTIC / MANO records.
"""

import argparse
import os
import sys
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def samples(root):
    data = root / "arctic_data/data"
    split = json.loads((data / "splits_json/protocol_p1.json").read_text())
    for name in split["train"] + split["val"]:
        raw = np.load(data / "raw_seqs" / (name + ".mano.npy"), allow_pickle=True).item()
        ids = np.linspace(0, len(raw["left"]["pose"]) - 1, 4, dtype=int)
        yield name, raw, ids


def reference(root, path):
    # Chumpy in the reference environment uses legacy NumPy aliases.
    for key, t in dict(
        bool=bool, float=float, int=int, complex=complex, str=str, object=object, unicode=str
    ).items():
        if key not in vars(np):
            setattr(np, key, t)
    import smplx
    import torch

    torch.set_num_threads(1)
    directory = root / "body_models/mano"
    models = {
        s: smplx.MANO(
            str(directory),
            use_pca=False,
            flat_hand_mean=False,
            is_rhand=s == "right",
            create_transl=False,
        ).eval()
        for s in ("left", "right")
    }
    xyz = []
    with torch.no_grad():
        for _, raw, frames in samples(root):
            row = []
            for side, layer in models.items():
                p = raw[side]
                args = dict(
                    global_orient=p["rot"][frames],
                    hand_pose=p["pose"][frames],
                    transl=p["trans"][frames],
                    betas=np.tile(np.asarray(p["shape"]).reshape(-1, 10)[0], (len(frames), 1)),
                )
                value = layer(**{k: torch.as_tensor(v, dtype=torch.float32) for k, v in args.items()})
                row.append(value.vertices.numpy())
            xyz.append(np.stack(row, 1))
    np.save(path, np.stack(xyz), allow_pickle=False)


def compare(root, python):
    from arctic_preprocess.mano import reconstruct, model

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "expected.npy"
        subprocess.run(
            [python, str(Path(__file__).resolve()), "--root", str(root), "--reference", str(path)],
            check=True,
        )
        expected = np.load(path, allow_pickle=False)
        errors = []
        for (name, raw, frames), gt in zip(samples(root), expected, strict=True):
            verts = np.stack(
                [
                    reconstruct(
                        raw[s], model(root / "body_models/mano" / f"MANO_{s.upper()}.pkl"), frames
                    )
                    for s in ("left", "right")
                ],
                1,
            )
            error = np.linalg.norm(verts - gt, axis=-1)
            if not (error < 1.0e-6).all():
                raise ValueError(f"MANO mismatch {name}: {error.max()} m")
            errors.append(error)
        d = np.stack(errors)
        return dict(
            sequences=len(d),
            frames=d.shape[0] * d.shape[1],
            vertices=int(d.size),
            mean_m=float(d.mean()),
            max_m=float(d.max()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ARCTIC_ROOT", Path(__file__).resolve().parents[1] / "datasets/arctic")).expanduser())
    parser.add_argument(
        "--smplx-python", type=Path, default=Path(sys.executable)
    )
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        reference(args.root, args.reference)
    else:
        print(json.dumps(compare(args.root, args.smplx_python), indent=2))
