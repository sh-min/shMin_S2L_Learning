"""Isolate the original geometry from a fixed-network coverage experiment."""

import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "processed" / "robotiq"
PROFILE = os.environ.get("TRO_PINCH_CATALOG", "standard")
if PROFILE not in ("standard", "extended"):
    raise ValueError("Unknown 2F-85 catalog")
ACTIVE = BASE if PROFILE == "standard" else BASE.with_name("robotiq_extended")
NATIVE = BASE / "native.npz"
