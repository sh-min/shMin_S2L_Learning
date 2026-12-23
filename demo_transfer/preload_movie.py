"""Synchronized 3D replay of the same contacts with three preload policies."""

import argparse, json, subprocess
import numpy as np
from PIL import Image, ImageDraw
from .common import digest
from .mj_movie import View, label, DARK
from .mj_movie import PALE, MUTED, TEAL, PW, PH, STROKE, BLUE
from .preload_examples import EXAMPLES, STAGES, METHODS, MOV, path, ROOT, NAME
from .preload_report import load
from .one_tip_movie import WARN, PINK, CAMERA

W, H, FPS = 1640, 1060, 25
X = (274, 730, 1186)
TOP = (223, 598)
NAMES = ("ConDexScale 원본", "개선 파이프라인")
LABELS = ("팁마다 2 N", "팁마다 5 N", "중력에 맞춰 힘 배분")
TITLES = (
    "네 점을 고정하고 누르는 힘을 바꾸면",
    "같은 다리에서 세 점을 고르면",
    "그 순간 네 점을 다시 고르면",
)
CAPTIONS = (
    "개선 파이프라인은 5 N씩 누르면 버팁니다. 원본은 각 점의 힘을 따로 계산했을 때 버팁니다.",
    "개선 파이프라인은 수평 외력을 가하기 전에 놓칩니다. 원본은 누르는 힘을 키운 두 조건에서 모두 버팁니다.",
    "이번에는 개선 파이프라인만 버팁니다. 점 개수를 바꾸면 네트워크가 선택하는 위치도 달라집니다.",
)
SRC = ROOT.parent / "preload"
TW, TH = 426, 300


def crop(panel, i):
    v = panel["view"]
    k = min(v.rows - 1, i, panel["stop"])
    if panel.get("last") != k:
        pic = v.render(k)
        pad = (PW - 584) // 2
        img = pic.crop((pad, 5, pad + 584, PH - 5)).resize((TW, TH), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(img)
        length = TH * PH * 0.05 / ((PH - 10) * v.scale)
        d.line((20, TH - 19, 20 + length, TH - 19), fill=MUTED, width=2)
        for x in (20, 20 + length):
            d.line((x, TH - 23, x, TH - 15), fill=MUTED, width=2)
        label(d, (20, TH - 37), "50 mm", 13, False, MUTED)
        panel["last"] = k
        panel["img"] = img
    return panel["img"], k


def compose(idx, panels, t):
    img = Image.new("RGB", (W, H), PALE)
    d = ImageDraw.Draw(img)
    key = EXAMPLES[idx]
    label(
        d,
        (33, 29),
        f"MUJOCO     /     261209 S1A2     •     {key[0].split('_')[-2]}    /    다리 {key[0][-1]}    /    팁 {len(key[1])}개",
        18,
        True,
        TEAL,
    )
    label(d, (32, 77), TITLES[idx], 36, True)
    label(d, (34, 127), CAPTIONS[idx], 21, False, MUTED)
    label(d, (W - 37, 30), f"재생   0.25×          {idx+1}   /   3", 18, True, MUTED, "rm")
    label(d, (W - 37, 77), f"{t:.2f} s   /   2.00 s", 27, True, DARK, "rm")
    label(d, (W - 37, 127), "질량중심에 수평 외력 최대 5 N", 20, True, PINK, "rm")
    for j, x in enumerate(X):
        label(d, (x + TW / 2, 185), LABELS[j], 24, True, NOTE, "mm")
    label(d, (35, 185), "접촉점 예측", 18, True, MUTED)
    for i, m in enumerate(METHODS):
        y = TOP[i]
        r = panels[i, 0]["z"]
        label(d, (33, y + 103), NAMES[i], 23, True, DARK)
        label(d, (35, y + 147), "Net1 + Net2" if i == 0 else "prn_stats", 17, True, MUTED)
        label(d, (35, y + 207), "시연과 최대 거리", 17, False, MUTED)
        label(
            d,
            (34, y + 245),
            f"{r['max_distance_mm']:.1f} mm",
            24,
            True,
            TEAL if r["near"] else DARK,
        )
        for j, p in enumerate(STAGES):
            x = X[j]
            panel = panels[i, j]
            z = panel["z"]
            v = panel["view"]
            d.rounded_rectangle((x, y, x + TW, y + 351), radius=12, fill="white")
            frame = round(t / v.r["dt"])
            pic, k = crop(panel, frame)
            img.paste(pic, (x, y))
            if k < frame:
                d.rounded_rectangle((x + 10, y + 11, x + 191, y + 42), radius=6, fill=DARK)
                label(d, (x + 21, y + 26), f"정지   {v.t['time'][k]:.3f} s", 16, True, "white")
            if p == "balanced" and z["reused"]:
                label(d, (x + TW - 11, y + 25), "해 없음 · 2 N 유지", 15, True, NOTE, "rm")
            if z["first_exit"] is not None and t + 1.0e-7 >= z["first_exit"]:
                txt = f"실패    {round(z['first_exit']*2000)/2:g} ms에 이탈"
                col = WARN
            elif t == 2.0:
                txt = f"통과    최대 {z['max_mm']:.2f} mm"
                col = TEAL
            else:
                txt = f"{v.ms[k]:.2f} mm    {v.degs[k]:.1f}°"
                col = DARK
            label(d, (x + 14, y + 324), txt, 19, True, col)
            label(
                d,
                (x + TW - 15, y + 324),
                f"접촉   {(v.t['force'][k]>.1).sum()} / {len(key[1])}",
                16,
                False,
                MUTED,
                "rm",
            )
    left, right = 36, W - 36

    def px(u):
        return left + u * (right - left) / 2

    d.rounded_rectangle((left, 971, right, 981), radius=4, fill="#c5d4de")
    d.rectangle((px(0.75), 971, px(1.35), 981), fill="#d58aa9")
    x = px(t)
    d.ellipse((x - 9, 967, x + 9, 985), fill=DARK)
    label(d, (34, 1010), "●  접촉 중    ○  비접촉", 17, True, BLUE)
    label(d, (281, 1010), "→  수평 외력    0.75~1.35초", 17, True, PINK)
    label(
        d,
        (615, 1010),
        "통과 기준    2초 유지   ·   이동 10 mm 이내   ·   회전 10° 이내   ·   수직력과 동시 접촉 조건 충족",
        17,
        True,
        NOTE,
    )
    label(
        d,
        (34, 1041),
        "각 행에서 접촉점은 고정합니다. 설정값은 팁이 누르는 명령의 기준값입니다. 이동 90 mm에 도달한 화면은 정지합니다. 로봇 팔과 지지대는 없습니다.",
        16,
        False,
        MUTED,
    )
    return img


NOTE = "#284661"


def render(preview=False):
    trials, signature = load(NAME, "px_5N_500us")
    refs = json.loads((ROOT / "examples.json").read_text())
    if refs["master"] != signature or len(refs["records"]) != 18:
        raise ValueError("Stale examples")
    verified = {r["path"]: r for r in refs["records"]}
    proc = None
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
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                "-movflags",
                "+faststart",
                str(SRC.with_suffix(".tmp.mp4")),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for idx, key in enumerate(EXAMPLES):
            views = {}
            try:
                for i, m in enumerate(METHODS):
                    for j, p in enumerate(STAGES):
                        where = path(key, m, p)
                        evidence = verified[str(where.relative_to(MOV))]
                        z = trials[(*key, m)][p]
                        if (
                            evidence["sha256"] != digest(where / "trace.npz")
                            or evidence["strict"] != z["strict"]
                            or evidence["error"] > 1e-7
                        ):
                            raise ValueError("Reproduction changed")
                        v = View(
                            where,
                            camera=CAMERA if idx != 1 else ([0.008, 0, -0.035], CAMERA[1], 0.44),
                        )
                        first = np.flatnonzero(v.ms >= 90.0)
                        views[i, j] = dict(view=v, stop=first[0] if len(first) else v.rows - 1, z=z)
                        if j:
                            np.testing.assert_array_equal(
                                v.t["qpos"][0], views[i, 0]["view"].t["qpos"][0]
                            )
                            np.testing.assert_array_equal(
                                v.t["com"][0], views[i, 0]["view"].t["com"][0]
                            )
                for t, name in [(1.0, "push"), (2.0, "end")]:
                    img = compose(idx, views, t)
                    img.save(ROOT / f"view-{idx+1}-{name}.png")
                    if not idx and t == 2.0:
                        img.save(SRC.with_suffix(".png"))
                print(key, "verified", flush=True)
                if proc:
                    for i in range(FPS * 8 + 1):
                        frame = compose(idx, views, i / (4 * FPS)).tobytes()
                        for _ in range(24 if i == 0 else 48 if i == FPS * 8 else 1):
                            proc.stdin.write(frame)
            finally:
                for p in views.values():
                    p["view"].close()
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoding failed")
    if proc:
        SRC.with_suffix(".tmp.mp4").replace(SRC.with_suffix(".mp4"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
