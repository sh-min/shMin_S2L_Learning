"""Replay the original three S1 examples with all three model generations.

The three scenes, seed, force, and arm-free controller are fixed by s1_movie.
The third model is selected on the held-out November validation demonstration.
"""

import argparse
import json
import subprocess
from contextlib import ExitStack

import numpy as np
from PIL import Image, ImageDraw

from .common import digest, save_json
from .mj_movie import AMBER, DARK, MUTED, PALE, TEAL, View, label
from .mj_replay import replay
from .preload_testbed import integrate
from .round_movie import CAMERA
from .s1_data import OUT
from .s1_force import DT, FORCE, load_eval, prepare, read_all
from .s1_movie import DATA as FIRST
from .s1_movie import EXAMPLES, FPS, INKBLUE, PINK, PREFIX, panel
from .s1_movie import TRACES as OLD_TRACES

RERUN = OUT / "evaluation/s1_revised"
NEW_TRACES = OUT / "movie-revised"
FILE = OUT / "s1-revised-mujoco"
CHOICE = OUT / "revised/choice.json"
AXES = ("px", "nx", "py", "ny", "pz", "nz")
W, H = 2400, 1350
GENS = ("학습 전", "1차 학습", "추가 실험")
TONES = (INKBLUE, "#795481", TEAL)
LABELS = ("HOT3D로 학습한 초기 모델", "S1 시연으로 파인튜닝", "후보 추가 및 거리 가중치 완화")
EXPLANATION = "단일 시드의 고정 사례입니다. 각 방향마다 물체를 초기 자세에 놓은 뒤 5 N으로 밀었습니다. 6방향을 연속으로 가하지 않았습니다."


def model_names():
    d = json.loads(CHOICE.read_text())
    if d["selection_sessions"] != ["261127_S1C2"] or d["models"]["30"]["selected"] != "margin":
        raise ValueError("Unexpected validation decision")
    return ("one_region30", "rho30_s3", "margin30_s3")


def folder(short, model):
    return (NEW_TRACES if model.startswith("margin") else OLD_TRACES) / short / model


def evidence():
    return {
        str(p.relative_to(OUT)): digest(p)
        for p in [
            CHOICE,
            OLD_TRACES / "manifest.json",
            *(d / f for d in [FIRST, RERUN] for f in ("clear.jsonl", "force/trials.jsonl")),
        ]
    }


def capture():
    models = model_names()
    old = json.loads((OLD_TRACES / "manifest.json").read_text())
    if old["seed"] != 3 or old["axis"] != "py" or old["force"] != 5 or old["policy"] != "five":
        raise ValueError("Original comparison changed")
    original = {(z["case"], z["profile"], z["model"]): z for z in old["cases"]}
    past = read_all(FIRST)
    new = read_all(RERUN)
    rows, adapted, base = load_eval(RERUN)
    if models[0] not in base or models[-1] not in adapted:
        raise ValueError("Model unavailable")
    proof = []
    for short, p, status, _ in EXAMPLES:
        tag = PREFIX + short
        obs = rows[tag, p]
        if obs["kind"] != "leg" or obs["session"] != "261209_S1A2":
            raise ValueError("Example mismatch")
        initial = None
        for i, m in enumerate(models):
            key = (tag, p, m, "five")
            axes = (past if i < 2 else new)[key]
            if not i and axes != new[key]:
                raise ValueError("Shared control changed")
            ref = axes["py"]
            loc = folder(short, m)
            if i < 2:
                first = original[short, p, m]
                result = first["result"]
                if (
                    result["strict"] != status[i]
                    or first["trace"] != digest(loc / "trace.npz")
                    or first["control"] != digest(loc / "scene.xml")
                ):
                    raise ValueError("Original comparison not reproducible")
            else:
                result = integrate(obs, m + "_lp", prepare(obs, m), "five", FORCE, "py", DT, loc)
            if not all(ref[k] == v for k, v in result.items()):
                raise ValueError("Recorded scene differs from complete force table")
            recipe = json.loads((loc / "result.json").read_text())
            if (
                recipe["object_driven"]
                or recipe["robot_arms"]
                or recipe["axis"] != [0, 1, 0]
                or len(recipe["tips"]) != len(p)
            ):
                raise ValueError("Different physics")
            check = replay(loc)
            if not check["close"] or not check["same_pose_verdict"]:
                raise ValueError("Actuator recheck failed")
            with np.load(loc / "trace.npz") as z:
                a = (z["qpos"][0, :7], z["time"], z["push_n"])
                if a[1][-1] < 1.999 or abs(a[2].max() - 5) > 1.0e-7:
                    raise ValueError("Interruption during force test")
                if initial is None:
                    initial = a
                for v, w in zip(a, initial, strict=True):
                    np.testing.assert_allclose(v, w, rtol=0, atol=1e-11)
            proof.append(
                {
                    "id": tag,
                    "model": m,
                    "case": short,
                    "profile": p,
                    "result": result,
                    "axes": {ax: bool(axes[ax]["strict"]) for ax in AXES},
                    "trace": digest(loc / "trace.npz"),
                    "control": digest(loc / "scene.xml"),
                    "replay_error_mm": check["max_com_difference_mm"],
                }
            )
            print(
                short,
                m,
                result["rho"],
                result["strict"],
                result["max_mm"],
                check["max_com_difference_mm"],
                flush=True,
            )
    save_json(
        NEW_TRACES / "manifest.json",
        {
            "sources": evidence(),
            "axis": "py",
            "seed": 3,
            "force": 5,
            "policy": "five",
            "cases": proof,
            "selection": "Repeat the three original S1 video cases without reselection.",
        },
    )


def frame(j, vs, records, t, scale):
    case, p, _, _ = EXAMPLES[j]
    img = Image.new("RGB", (W, H), PALE)
    d = ImageDraw.Draw(img)
    label(
        d,
        (42, 42),
        f"개선 파이프라인     /     S1     ·     12월 9일     ·     {case[:3]}     ·     다리 {case[-1]}     ·     라운드팁 {len(p)}개",
        26,
        True,
        TEAL,
    )
    label(
        d,
        (W - 46, 42),
        f"30 mm 초기 모델    ·    시드 3        {j + 1:02d}  /  03",
        25,
        True,
        MUTED,
        "rm",
    )
    label(d, (39, 112), "같은 다리와 외력에서 세 모델의 자세 유지 비교", 47, True, DARK)
    load = float(vs[0].t["push_n"][min(vs[0].rows - 1, round(t / DT))])
    state = "외력 전" if t < 0.75 else "외력 작용 중" if t <= 1.35 else "외력 제거 후"
    label(
        d,
        (W - 45, 112),
        f"{state}     +Y   {load:.1f} N      ·      {t:.2f} / 2.00초      ·      0.25배속",
        31,
        True,
        PINK if load > 0.01 else DARK,
        "rm",
    )
    for i, (view, z) in enumerate(zip(vs, records, strict=True)):
        x = 42 + 778 * i
        panel(d, img, x, view, z, t, TONES[i], GENS[i], scale)
        label(d, (x + 10, 884), LABELS[i], 26, True, TONES[i])
    d.line((42, 932, W - 43, 932), fill="#BCCDD7", width=2)
    label(d, (42, 971), "같은 접점에 여섯 방향으로 힘을 가한 결과", 30, True, DARK)
    label(d, (W - 46, 971), "모든 방향에서 개별 시험     ·     영상은 +Y 방향", 24, False, MUTED, "rm")
    for i, r in enumerate(records):
        x = 42 + 778 * i
        for k, ax in enumerate(AXES):
            ok = r["axes"][ax]
            left = x + k * 97
            d.rectangle(
                (left, 1015, left + 89, 1100),
                fill="white",
                outline=PINK if ax == "py" else "#D8E2E8",
                width=3 if ax == "py" else 1,
            )
            label(d, (left + 45, 1037), ["+X", "−X", "+Y", "−Y", "+Z", "−Z"][k], 20, True, MUTED, "mm")
            label(d, (left + 45, 1076), "통과" if ok else "실패", 22, True, TEAL if ok else AMBER, "mm")
        label(d, (x + 667, 1058), f"{sum(r['axes'].values())} / 6", 35, True, TONES[i], "mm")
    msg = "그래프는 시간에 따른 이동 거리입니다. 0.75~1.35초에 질량중심을 +Y 방향으로 밀고 분홍색 구간으로 표시했습니다."
    if t > 1.999:
        msg = "   ·   ".join(
            f"{name}   {'통과' if a['result']['strict'] else '실패'}  ({a['result']['max_mm']:.2f} mm, {a['result']['max_deg']:.2f}°)"
            for name, a in zip(GENS, records, strict=True)
        )
    label(d, (43, 1166), msg, 28, True, DARK)
    label(
        d,
        (43, 1236),
        "실제 부품 무게와 가상 팁을 사용했습니다. 팁당 5 N으로 누르고 이동 10 mm, 회전 10°, 동시 접촉률 80%, 힘 상한 및 간섭 조건을 검사했습니다.",
        23,
        False,
        MUTED,
    )
    label(d, (43, 1293), EXPLANATION, 23, False, MUTED)
    return img


def render(stills=False):
    cfg = json.loads((NEW_TRACES / "manifest.json").read_text())
    if cfg["sources"] != evidence() or len(cfg["cases"]) != 9:
        raise ValueError("Rebuild traces")
    models = model_names()
    cases = {(v["case"], v["profile"], v["model"]): v for v in cfg["cases"]}
    tmp = FILE.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = None if stills else subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for j, (k, p, _, _) in enumerate(EXAMPLES):
            with ExitStack() as stack:
                views = []
                records = []
                for m in models:
                    item = cases[k, p, m]
                    path = folder(k, m)
                    if (
                        digest(path / "trace.npz") != item["trace"]
                        or digest(path / "scene.xml") != item["control"]
                    ):
                        raise ValueError("Trace mismatch")
                    view = View(path, camera=CAMERA)
                    stack.callback(view.close)
                    views.append(view)
                    records.append(item)
                scale = max(14.0, 1.08 * max(v.ms.max() for v in views))
                for time, stem in [(1.0, "push"), (2.0, "end")]:
                    im = frame(j, views, records, time, scale)
                    im.save(NEW_TRACES / k / (stem + ".png"))
                    if not j and stem == "end":
                        im.save(FILE.with_suffix(".png"))
                if proc:
                    for i in range(8 * FPS + 1):
                        raw = frame(j, views, records, i / (4 * FPS), scale).tobytes()
                        for _ in range(18 if i == 0 else 43 if i == 8 * FPS else 1):
                            proc.stdin.write(raw)
                print("rendered", k, flush=True)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
    if proc:
        tmp.replace(FILE.with_suffix(".mp4"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.capture:
        capture()
    render(args.preview)
