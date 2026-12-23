"""CLI for HOT3D contact preprocessing."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time
from zipfile import BadZipFile

import numpy as np
import trimesh

from .clips import FRAME_MODES, process_clip, stats
from .geometry import SIDES, UNITS, load_mesh

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {"train_aria": "Aria", "train_quest3": "Quest3"}


def arguments():
    p = argparse.ArgumentParser(description="HOT3D-Clips → object-frame contact observations")
    p.add_argument("--data", type=Path, default=ROOT / "datasets/hot3d")
    p.add_argument("--out", type=Path, default=ROOT / "processed/hot3d")
    p.add_argument("--split", choices=["all", *SPLITS], default="all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="Maximum number of clips per split, including cached clips")
    p.add_argument("--stride", type=int, default=1, help="Keep every Nth frame")
    p.add_argument("--points", type=int, default=2048)
    p.add_argument("--distance-mm", type=float, default=5.0)
    p.add_argument("--max-dot", type=float, default=-0.3)
    p.add_argument("--min-vertices", type=int, default=3, help="Per object instance, frame and hand")
    p.add_argument("--follow", action="store_true", help="Wait for missing train tar files after each pass")
    p.add_argument("--force", action="store_true", help="Rebuild cached files with the same settings")
    args = p.parse_args()
    if min(args.workers, args.points, args.stride, args.min_vertices) < 1:
        p.error("workers, points, stride and min-vertices must be positive")
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    if not 0 < args.distance_mm < float("inf") or not -1 <= args.max_dot <= 1:
        p.error("distance-mm must be positive, max-dot must lie in [-1, 1]")
    if args.follow and args.limit:
        p.error("--follow requires an unlimited run")
    return args


def save(path, data):
    """Publish only fully written files on the same filesystem."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            if path.suffix == ".npz":
                np.savez_compressed(stream, **data)
            else:
                stream.write((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(args, models):
    digest = sha256()
    for model in models:
        digest.update(model.name.encode())
        digest.update(model.read_bytes())
    config = dict(schema=1, units="m", contact_source="umetrack_mesh_proximity",
                  hand_order=list(SIDES), unit_order=list(UNITS), frame_modes=list(FRAME_MODES),
                  stride=args.stride, points=args.points, distance_mm=args.distance_mm,
                  max_dot=args.max_dot, min_vertices=args.min_vertices,
                  models_sha256=digest.hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    settings = args.out / "config.json"
    if settings.exists():
        if json.loads(settings.read_text()) != config:
            raise SystemExit("전처리 설정 또는 모델이 다릅니다. --out 으로 새 출력 경로를 지정하세요.")
    else:
        save(settings, config)
    signature = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    clouds = args.out / "objects"
    clouds.mkdir(exist_ok=True)
    for path in models:
        target = clouds / (path.stem + ".npz")
        if not args.force and cached(target, signature):
            continue
        mesh = load_mesh(path)
        oid = int(path.stem.split("_")[1])
        xyz, faces = trimesh.sample.sample_surface(mesh, args.points, seed=oid)
        save(target, dict(object_id=oid, signature=signature, object_xyz=xyz.astype(np.float32),
                          object_normal=mesh.face_normals[faces].astype(np.float32)))
    return config, signature


def cached(path, signature):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["signature"].item() == signature:
                    return json.loads(data["summary"].item()) if "summary" in data else True
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    return None


def process_job(job):
    path, out, config, signature, force = job
    target = out / path.parent.name / (path.stem + ".npz")
    try:
        st = path.stat()
        source_key = f"{signature}/{st.st_size}/{st.st_mtime_ns}"
        if not force:
            summary = cached(target, source_key)
            if summary:
                return path, "cached", summary
        data = process_clip(path, path.parent.parent / "object_models", config)
        summary = stats(data)
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            raise ValueError("Source tar changed while being read. Retry after download.")
        save(target, dict(**data, signature=source_key, summary=json.dumps(summary)))
        return path, "processed", summary
    except Exception as exc:
        return path, "failed", f"{type(exc).__name__}: {exc}"


def ignore_interrupt():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def main():
    args = arguments()
    split_ids = json.loads((args.data / "clip_splits.json").read_text())["train"]
    selected = list(SPLITS) if args.split == "all" else [args.split]
    expected = {split: [args.data / split / f"clip-{i:06d}.tar" for i in split_ids[SPLITS[split]]]
                for split in selected}
    models = sorted((args.data / "object_models").glob("obj_*.glb"))
    if len(models) != 33:
        raise SystemExit(f"물체 GLB 파일 {len(models)}/33개. object_models 다운로드를 확인하세요.")
    print(f"출력 {args.out} | workers {args.workers} | 프레임 간격 {args.stride}", flush=True)
    config, signature = prepare(args, models)
    for split in selected:
        (args.out / split).mkdir(exist_ok=True)
    seen, errors, totals = set(), {}, Counter()
    states = Counter()
    started = time.monotonic()
    last_notice = 0
    with mp.get_context("spawn").Pool(args.workers, initializer=ignore_interrupt) as pool:
        while True:
            batch = []
            availability = {}
            for split, paths in expected.items():
                available = [p for p in paths if p.is_file()]
                availability[split] = [len(available), len(paths)]
                batch.extend(p for p in available[:args.limit] if p not in seen)
            missing = sum(total - n for n, total in availability.values())
            if batch or (not seen and not last_notice):
                print(" | ".join(f"{s} {n}/{t}" for s, (n, t) in availability.items()),
                      f"| 이번 배치 {len(batch)}개", flush=True)
            jobs = ((path, args.out, config, signature, args.force) for path in batch)
            for i, (path, state, result) in enumerate(pool.imap_unordered(process_job, jobs), 1):
                seen.add(path)
                states[state] += 1
                if state == "failed":
                    errors[str(path)] = result
                    print(f"오류 {path.name} {result}", file=sys.stderr, flush=True)
                else:
                    totals.update(result)
                if i == 1 or i % 20 == 0 or i == len(batch):
                    print(f"[{i}/{len(batch)}] 누적 신규 {states['processed']} | "
                          f"재사용 {states['cached']} | 실패 {states['failed']} | "
                          f"경과 {time.monotonic() - started:.0f}초", flush=True)
            if batch or not last_notice:
                save(args.out / "last_run.json", dict(available_expected=availability,
                     limit_per_split=args.limit, clips=dict(states), totals=dict(totals), errors=errors))
            if not args.follow or not missing:
                break
            if batch:
                continue  # Include clips that finished downloading during this batch.
            if time.monotonic() - last_notice >= 300 or not last_notice:
                print(f"다운로드 대기 중 {missing}개 남음. 30초마다 확인합니다. Ctrl+C로 종료 가능.",
                      flush=True)
                last_notice = time.monotonic()
            time.sleep(30)
    if missing:
        print(f"시작 시점에 미다운로드 {missing}개. 다운로드 후 같은 명령을 다시 실행하세요.")
    print(f"프레임 {totals['frames']:,} | 접촉이 있는 프레임-물체 쌍 {totals['contact_rows']:,} | "
          f"접촉점 {totals['contacts']:,} | 양손 동일 물체 {totals['both_same']:,} 프레임")
    if errors or not seen:
        raise SystemExit("오류 또는 처리할 데이터 없음. last_run.json을 확인하세요.")
