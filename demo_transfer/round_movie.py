"""Four synchronized MuJoCo cameras. Always use the stored rigid-body states."""

import json
import subprocess
from argparse import ArgumentParser
from contextlib import ExitStack

import numpy as np
from PIL import Image, ImageDraw

from .common import RUN, digest
from .mj_movie import DARK, MUTED, PH, PW, TEAL, View, label
from .round_capture import CLIPS, OUT, PROFILES, TITLES

W, H, FPS = 1920, 1080, 25
SX = (47, 510, 973, 1436)
PWID = 437
BLUE = "#204EB5"
PINK = "#A3235D"
RED = "#A63921"
C = (BLUE, "#445A71", TEAL, "#A64810")
BASE = RUN / "condex" / "round-comparison"
CAMERA = ([0.0, 0.033, -0.017], [1.0, -0.22, 0.18], 0.447)
NOTES = (
    "원본은 이동 또는 회전 한계를 넘었고, 나머지 세 방식은 유지했습니다.",
    "10 mm 모델만 유지했습니다. 이때 손에서 가장 먼 대표점은 약 41 mm 떨어졌습니다.",
    "이 3점 사례에서는 기존 파이프라인과 10 mm 모델이 버텼습니다.",
    "원본만 유지했습니다. 손에 가까운 점을 골라도 물체를 놓칠 수 있습니다.",
)


def load_scene(j, records, stack):
    case, p, pattern = CLIPS[j]
    views = []
    for i, (_, method) in enumerate(PROFILES):
        meta = records[case, method]
        path = OUT / case / method
        if (
            meta["trace"] != digest(path / "trace.npz")
            or meta["control"] != digest(path / "scene.xml")
            or not json.loads((path / "recheck.json").read_text())["close"]
        ):
            raise ValueError("Stale trace")
        v = View(path, camera=CAMERA)
        stack.callback(v.close)
        if v.r["axis"] != [0, 1, 0] or len(v.r["tips"]) != len(p):
            raise ValueError("Incorrect impulse or tip count")
        stop = np.flatnonzero(v.ms >= 90.0)
        last = int(stop[0]) if len(stop) else v.rows - 1
        views.append(dict(v=v, last=last, record=meta["verdict"]))
    return views


def shot(a, t):
    v = a["v"]
    k = min(int(round(t / v.r["dt"])), a["last"])
    if k != a.get("k"):
        pic = v.render(k)
        width = 381
        left = (PW - width) // 2
        a["image"] = pic.crop((left, 0, left + width, PH)).resize(
            (PWID, 484), Image.Resampling.LANCZOS
        )
        a["k"] = k
    return a["image"], k


def compose(j, views, t):
    img = Image.new("RGB", (W, H), "#F3F6F8")
    d = ImageDraw.Draw(img)
    case, p, _ = CLIPS[j]
    caption = (
        f"261209  S1A2     /     {case[:3]}     /     다리 {case[-1]}     /     라운드팁 {len(p)}개"
    )
    label(d, (48, 34), "MUJOCO     /     " + caption, 21, True, TEAL)
    label(
        d,
        (1870, 34),
        f"시드 3    ·    자체 시연 학습 전             {j + 1:02d}   /   04",
        19,
        True,
        MUTED,
        "rm",
    )
    label(d, (45, 92), "같은 장면에서 접촉점 선택이 바뀌면", 38, True, DARK)
    phase = "중력만 작용" if t < 0.75 else "외력 작용 중" if t <= 1.35 else "외력 제거 후"
    load = np.sin(0.5 * np.pi * np.clip(min(t - 0.75, 1.35 - t) / 0.1, 0.0, 1.0)) ** 2 * 5
    label(
        d,
        (1871, 87),
        f"{phase}       +Y   {load:.1f} N         {t:.2f} / 2.00 s",
        26,
        True,
        PINK if load > 0.01 else DARK,
        "rm",
    )
    label(
        d,
        (48, 146),
        "팁마다 5 N으로 누르며 질량중심에 최대 5 N의 수평 외력을 가합니다.    10 mm와 30 mm는 학습용 대표점을 찾을 때 쓴 반경입니다.",
        22,
        False,
        MUTED,
    )
    label(d, (1871, 146), "0.25배속", 20, True, MUTED, "rm")
    for i, (x, a) in enumerate(zip(SX, views, strict=True)):
        v, r = a["v"], a["record"]
        d.rectangle((x, 192, x + PWID - 1, 853), fill="white")
        d.rectangle((x, 190, x + PWID - 1, 196), fill=C[i])
        label(d, (x + PWID // 2, 232), TITLES[i], 25, True, C[i], "mm")
        m0 = r["max_distance_mm"]
        label(d, (x + 16, 278), f"정적 ρ   {r['rho']:.2f}", 19, True, DARK)
        label(d, (x + PWID - 16, 278), f"손 접촉과 최대 거리   {m0:.1f} mm", 17, False, MUTED, "rm")
        pic, k = shot(a, t)
        img.paste(pic, (x, 308))
        lost = r["first_exit"] is not None and t + 1.0e-8 >= r["first_exit"]
        end = t >= 1.9999
        stopped = k == a["last"] and t - v.t["time"][k] > 0.002
        if end:
            key = "통과" if r["strict"] else "실패"
        else:
            key = "자세 이탈" if lost else "유지 중"
        tone = RED if lost or (end and not r["strict"]) else TEAL
        d.rounded_rectangle((x + 14, 324, x + 131, 362), radius=9, fill="white")
        label(d, (x + 72, 342), key, 19, True, tone, "mm")
        active = int((v.t["force"][k] > 0.1).sum())
        label(d, (x + PWID - 14, 341), f"접촉   {active} / {len(p)}", 17, True, DARK, "rm")
        if stopped:
            d.rectangle((x, 740, x + PWID - 1, 791), fill=DARK)
            label(
                d,
                (x + PWID // 2, 764),
                f"{v.t['time'][k]:.3f}초에서 정지   ·   이동 90 mm 도달",
                17,
                True,
                "white",
                "mm",
            )
        label(d, (x + 15, 821), f"이동  {v.ms[k]:.1f} mm", 21, True, RED if v.ms[k] > 10 else DARK)
        label(
            d,
            (x + PWID - 15, 821),
            f"회전  {v.degs[k]:.1f}°",
            21,
            True,
            RED if v.degs[k] > 10 else DARK,
            "rm",
        )

    def u(b):
        return int(48 + b * (W - 96) * 0.5)

    d.rounded_rectangle((48, 879, W - 48, 891), radius=6, fill="#BDD0D9")
    d.rectangle((u(0.75), 879, u(1.35), 891), fill="#DA82A7")
    d.ellipse((u(t) - 9, 876, u(t) + 9, 894), fill=DARK)
    for moment, tag, anchor in [
        (0, "0초", "lm"),
        (0.75, "0.75초   밀기 시작", "mm"),
        (1.35, "1.35초   외력 제거", "mm"),
        (2, "2초", "rm"),
    ]:
        label(d, (u(moment), 915), tag, 17, True, MUTED, anchor)
    msg = (
        NOTES[j]
        if t >= 1.50
        else "채운 원은 접촉 중인 팁, 빈 원은 접촉이 끊긴 팁입니다. 분홍색 화살표는 가해지는 외력을 나타냅니다."
    )
    label(d, (48, 972), msg, 23, True, DARK)
    label(
        d,
        (48, 1033),
        "통과 기준    2초간 이동 10 mm·회전 10° 이내, 동시 접촉 80% 이상, 팁당 법선력 10 N 이내, 간섭 없음     /     가상 팁을 사용한 성공·실패 예시 4개",
        19,
        False,
        MUTED,
    )
    return img


def render(preview=False):
    cfg = json.loads((OUT / "manifest.json").read_text())
    records = {(r["case"], r["id"]): r for r in cfg["cases"]}
    if len(records) != 16 or cfg["seed"] != 3:
        raise ValueError("Expected all seed-3 examples")
    proc = None
    if not preview:
        cmd = [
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
            str(BASE.with_suffix(".tmp.mp4")),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for j, (case, p, _) in enumerate(CLIPS):
            with ExitStack() as stack:
                views = load_scene(j, records, stack)
                for t, suffix in [(0.70, "start"), (0.95, "push"), (2.0, "end")]:
                    still = compose(j, views, t)
                    still.save(OUT / case / (suffix + ".png"))
                    if j == 1 and suffix == "end":
                        still.save(BASE.with_suffix(".png"))
                print("rendering", case, p, flush=True)
                if not proc:
                    continue
                for k in range(8 * FPS + 1):
                    frame = compose(j, views, k / (4 * FPS)).tobytes()
                    for _ in range(20 if k == 0 else 48 if k == 8 * FPS else 1):
                        proc.stdin.write(frame)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failure")
    if proc:
        BASE.with_suffix(".tmp.mp4").replace(BASE.with_suffix(".mp4"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    render(parser.parse_args().preview)
