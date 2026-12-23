"""Private demonstration inputs. These paths are independent of all training splits."""
from pathlib import Path
import json
import os
from functools import lru_cache
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("S2L_DEMO_ROOT", ROOT / "datasets/demos")).expanduser().resolve()
DATA = ROOT / "processed/demo_middle"
RUN = ROOT / "runs/demo_middle"
PARTS = {"top":201, "leg":202, "base":203, "lid":204, "socket":205, "stand":206,
         "plate":207, "s1_pedestal":208, "holder_base":209, "holder_wall":210, "s2_pedestal":211}
LABELS = ["thumb","index","middle","ring","little","palm"]
SLOTS = [side + ":" + label for side in ("left","right") for label in LABELS]

def shape(ident,box=False):
    if ident.startswith("leg"):return "leg"
    if ident.startswith("sock"):return "socket"
    if ident.startswith("stand"):return "stand"
    if ident=="pedestal":return "s2_pedestal" if box else "s1_pedestal"
    return ident

def point_slot(side, segment):
    unit=segment.split("_")[0]
    if unit=='pinky':unit="little"
    return SLOTS.index(side+":"+unit)

def world_matrix(p, scale):
    """Right-handed, in metres at full-scale. Rigid part translations scale once."""
    T=np.eye(4)
    T[:3,3]=np.array([p[0],-p[1],p[2]])/(100*scale)
    T[:3,:3]=Rotation.from_quat([-p[3],p[4],-p[5],p[6]]).as_matrix()
    return T

def save_npz(path, **data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f,**data)
    tmp.replace(path)

def save_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

@lru_cache(maxsize=16)
def obj(oid):
    with np.load(DATA/"objects"/f"obj_{oid:06d}.npz",allow_pickle=False) as z:return dict(z)
