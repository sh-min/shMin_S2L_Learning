"""Matched pre/post S1 MuJoCo replay. Render checked physical traces at 0.25x."""

import argparse
import json
import subprocess
from contextlib import ExitStack

import numpy as np
from PIL import Image, ImageDraw

from .common import digest, save_json
from .mj_movie import AMBER, DARK, MUTED, PALE, PW, TEAL, View, label
from .mj_replay import replay
from .preload_testbed import integrate
from .round_movie import CAMERA
from .s1_data import OUT
from .s1_force import DT, FORCE, load_eval, prepare, read_all

DATA = OUT / "evaluation/s1_transfer"
TRACES = OUT / "movie"
FILE = OUT / "s1-mujoco"
EXAMPLES = [
    (
        "K06_leg4",
        "PPPP",
        (True, False),
        "파인튜닝 전에는 물체를 유지했고, 후에는 힘을 받으며 물체가 회전해 접촉을 잃었습니다.",
    ),
    (
        "K07_leg4",
        "PPP",
        (False, True),
        "파인튜닝 후에는 최대 이동이 10 mm 아래로 줄었습니다. 정적 ρ는 두 경우 모두 약 2.01입니다.",
    ),
    (
        "K04_leg4",
        "PPPP",
        (True, True),
        "이 장면에서는 파인튜닝 전후 모두 2초간 물체를 유지했습니다.",
    ),
]
MODELS = ("one_region30", "rho30_s3")
INKBLUE = "#15517F"
PINK = "#A42562"
W, H, FPS = 1600, 1000, 25
PREFIX = "261209_S1A2_"


def capture():
    data, new, old = load_eval(DATA)
    controls = read_all(DATA)
    if not (MODELS[0] in old and MODELS[1] in new):
        raise ValueError("Inconsistent models")
    proof = []
    for short, p, status, _ in EXAMPLES:
        tag = PREFIX + short
        r = data[tag, p]
        if r["kind"] != "leg" or r["session"] != "261209_S1A2":
            raise ValueError("Wrong observation")
        poses = []
        for i, model in enumerate(MODELS):
            orig = controls[tag, p, model, "five"]["py"]
            plan = prepare(r, model)
            folder = TRACES / short / model
            v = integrate(r, model + "_lp", plan, "five", FORCE, "py", DT, folder)
            if any(orig[k] != v[k] for k in v) or bool(v["strict"]) != status[i]:
                raise ValueError("Trial differs from complete run")
            a = json.loads((folder / "result.json").read_text())
            if (
                a["object_driven"]
                or a["robot_arms"]
                or a["axis"] != [0, 1, 0]
                or len(a["tips"]) != len(p)
            ):
                raise ValueError("Unmatched replay")
            info = replay(folder)
            if not info["close"]:
                raise ValueError("Replaying the actuators failed")
            save_json(folder / "recheck.json", info)
            with np.load(folder / "trace.npz") as tr:
                poses.append(tr["qpos"][0, :7].copy())
                if tr["time"][-1] < 1.999 or abs(tr["push_n"].max() - 5) > 1e-7:
                    raise ValueError("Truncated video input")
            proof.append(
                {
                    "id": tag,
                    "model": model,
                    "case": short,
                    "profile": p,
                    "result": v,
                    "trace": digest(folder / "trace.npz"),
                    "control": digest(folder / "scene.xml"),
                    "replay_error_mm": info["max_com_difference_mm"],
                }
            )
            print(
                short, p, model, v["strict"], v["max_mm"], info["max_com_difference_mm"], flush=True
            )
        np.testing.assert_allclose(*poses, atol=1e-11, rtol=0)
    save_json(
        TRACES / "manifest.json",
        {
            "seed": 3,
            "cases": proof,
            "force": 5,
            "axis": "py",
            "policy": "five",
            "clear": digest(DATA / "clear.jsonl"),
            "post": digest(DATA / "force/trials.jsonl"),
            "selection": "Illustrative loss, gain, and retained success with a common +Y force.",
        },
    )


def panel(d, pic, x, v, record, t, tone, text, scale):
    k = round(t / v.r["dt"])
    if k >= v.rows:
        k = v.rows - 1
    r = record["result"]
    tr = v.t
    d.rectangle((x, 163, x + PW + 13, 847), fill="white")
    d.rectangle((x, 163, x + PW + 13, 168), fill=tone)
    label(d, (x + 18, 199), text, 26, True, tone)
    label(
        d,
        (x + 200, 201),
        f"정적 ρ   {r['rho']:.3f}     ·     손까지 최대 거리   {r['max_distance_mm']:.1f} mm",
        18,
        False,
        MUTED,
    )
    fail = r["first_exit"] is not None and r["first_exit"] <= t + 1e-9
    final = t >= 1.9999
    status = ("통과" if r["strict"] else "실패") if final else "자세 이탈" if fail else "유지 중"
    d.rounded_rectangle(
        (x + 632, 181, x + 741, 220), radius=14, fill=("#FEEDDD" if fail else "#E5F3EB")
    )
    label(d, (x + 687, 199), status, 18, True, AMBER if fail else TEAL, "mm")
    pic.paste(v.render(k), (x + 7, 233))
    on = int((tr["force"][k] > 0.1).sum())
    for j, (cap, num, bad) in enumerate(
        [
            ("최대 이동", f"{v.ms[: k + 1].max():.2f} mm", v.ms[: k + 1].max() > 10),
            ("최대 회전", f"{v.degs[: k + 1].max():.2f}°", v.degs[: k + 1].max() > 10),
            ("현재 접촉", f"{on} / {len(v.r['tips'])}", False),
        ]
    ):
        xx = x + 23 + j * 259
        label(d, (xx, 683), cap, 17, False, MUTED)
        label(d, (xx, 715), num, 24, True, AMBER if bad else DARK)
    lo = x + 23
    hi = x + 664
    bottom = 827
    d.rectangle((lo, 747, hi, bottom), fill="#F1F5F7")

    def sx(ti):
        return lo + (hi - lo) * ti * 0.5

    def sy(y):
        return bottom - 77 * min(scale, y) / scale

    d.rectangle((sx(0.75), 747, sx(1.35), bottom), fill="#F7DFEA")
    for a in range(lo, hi, 14):
        d.line((a, sy(10), min(hi, a + 8), sy(10)), fill="#A66A26", width=2)
    label(d, (hi + 10, sy(10)), "10 mm", 16, True, AMBER)
    ids = np.linspace(0, k, max(2, int(t * 350))).astype(int)
    d.line([(sx(tr["time"][j]), sy(v.ms[j])) for j in ids], fill=tone, width=4, joint="curve")
    xx, yy = sx(t), sy(v.ms[k])
    d.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=tone)


def frame(j, vs, records, t, scale):
    case, p, _, message = EXAMPLES[j]
    img = Image.new("RGB", (W, H), PALE)
    d = ImageDraw.Draw(img)
    label(
        d,
        (32, 28),
        f"개선 파이프라인    /    MUJOCO     ·     12월 9일 S1A2     ·     {case[:3]}     ·     다리 {case[-1]}     ·     라운드팁 {len(p)}개",
        19,
        True,
        TEAL,
    )
    label(
        d,
        (1567, 28),
        f"30 mm 모델     ·     시드 3         {j + 1:02d}  /  03",
        18,
        True,
        MUTED,
        "rm",
    )
    label(d, (30, 77), "자체 시연 파인튜닝 전후의 외력 시험", 34, True, DARK)
    u = vs[0]
    load = float(u.t["push_n"][min(u.rows - 1, round(t / DT))])
    text = "외력 전" if t < 0.75 else "외력 작용 중" if t <= 1.35 else "외력 제거 후"
    label(
        d,
        (1567, 79),
        f"{text}    +Y  {load:.1f} N     ·     {t:.2f} / 2.00초     ·     0.25배속",
        22,
        True,
        PINK if load > 0.01 else DARK,
        "rm",
    )
    label(
        d,
        (32, 128),
        "팁이 접근 가능한 표면에서 팁마다 5 N으로 누르고, 0.75초부터 1.35초까지 물체의 질량중심에 최대 5 N을 가했습니다.",
        20,
        False,
        MUTED,
    )
    for i, x in enumerate((32, 808)):
        panel(
            d,
            img,
            x,
            vs[i],
            records[i],
            t,
            (INKBLUE, TEAL)[i],
            ("파인튜닝 전", "파인튜닝 후")[i],
            scale,
        )
    label(
        d,
        (34, 884),
        message
        if t > 1.45
        else "그래프는 2초 동안의 물체 이동입니다. 분홍색 구간에 외력을 가하고, 빈 원은 접촉을 잃은 팁을 표시합니다.",
        22,
        True,
        DARK,
    )
    label(
        d,
        (34, 933),
        "통과 기준     2초간 이동 10 mm·회전 10° 이내, 전체와 종료 구간에서 모든 팁이 동시에 접촉한 시간 80% 이상, 팁당 법선력 10 N 이내, 간섭 없음",
        18,
        False,
        MUTED,
    )
    label(
        d,
        (34, 968),
        "실제 부품 무게와 무게중심을 사용한 가상 팁 시험입니다. 같은 시드에서 실패와 성공 사례를 골랐습니다. 전체 평가 결과는 비교표에서 확인할 수 있습니다.",
        17,
        False,
        MUTED,
    )
    return img


def render(preview):
    meta = json.loads((TRACES / "manifest.json").read_text())
    if meta["post"] != digest(DATA / "force/trials.jsonl") or meta["clear"] != digest(
        DATA / "clear.jsonl"
    ):
        raise ValueError("Archived inputs have changed")
    items = {(r["case"], r["model"]): r for r in meta["cases"]}
    proc = None
    tmp = FILE.with_suffix(".tmp.mp4")
    if not preview:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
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
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for j, (key, p, _, _) in enumerate(EXAMPLES):
            with ExitStack() as stack:
                vs = []
                records = []
                for name in MODELS:
                    h = items[key, name]
                    folder = TRACES / key / name
                    if h["trace"] != digest(folder / "trace.npz") or h["control"] != digest(
                        folder / "scene.xml"
                    ):
                        raise ValueError("Changed input")
                    v = View(folder, camera=CAMERA)
                    stack.callback(v.close)
                    vs.append(v)
                    records.append(h)
                scale = max(14.0, 1.08 * max(v.ms.max() for v in vs))
                print("render", key, p, flush=True)
                for t in [1.0, 2.0]:
                    img = frame(j, vs, records, t, scale)
                    img.save(TRACES / key / ("push.png" if t == 1 else "end.png"))
                    if j == 0 and t == 2:
                        img.save(FILE.with_suffix(".png"))
                if proc:
                    for i in range(8 * FPS + 1):
                        content = frame(j, vs, records, i / (4 * FPS), scale).tobytes()
                        for _ in range(18 if i == 0 else 43 if i == 8 * FPS else 1):
                            proc.stdin.write(content)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoder failed")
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
