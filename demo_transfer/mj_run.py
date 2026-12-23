"""Release the full-size demo body under gravity. Only tools are actuated during integration."""

from pathlib import Path
import argparse, json, time
from functools import lru_cache
import numpy as np
import mujoco as mj
from .common import DATA, RUN, save_npz, save_json, digest
from .mj_scene import build, locate, DT, OUT, settings, ASSET, portable, clear_start


@lru_cache(maxsize=1)
def gain_curve():
    with np.load(DATA.parent / "robotiq/native.npz") as d:
        names = list(d["joint_names"])
        x = d["q"][:, [names.index(s + "_driver_joint") for s in ("left", "right")]].mean(1)
        y = d["aperture"]
    i = np.argsort(x)
    gain = -np.gradient(y[i], x[i])
    if np.any(gain <= 0):
        raise ValueError("Invalid virtual work gain")
    return x[i], gain


class Controller:
    def __init__(self, m, d, meta, push, preload=2.0, exact=False, tip_cap=10.0, tip_norm=None):
        self.m = m
        self.d = d
        self.dt = m.opt.timestep
        self.h = bool(meta["gripper_part"])
        self.objects = [m.body(b).id for b in meta["bodies"]]
        gt = meta["gripper_part"]
        self.support_names = (["G", "G2"] if self.h else []) + meta["tips"]
        self.lookup = {}
        self.targets = ([m.body(gt).id] * 2 if self.h else []) + [
            m.body(b).id for b in meta["tip_targets"]
        ]
        self.servo = None
        if self.h:
            self.x, self.g = gain_curve()
            self.cfg = settings()
            self.theta = float(d.actuator_length[0])
            self.velocity = 0.0
            for j, side in enumerate(("left", "right")):
                for i in ("1", "2"):
                    self.lookup[m.geom(side + "_pad" + i).id] = j
            if exact:
                from contact_transfer.robotiq import RobotiqForceServo

                drivers = {s + "_driver_joint": 0.5 for s in ("left", "right")}
                hold = {k: float(d.joint(k).qpos[0]) for k in drivers}
                self.servo = RobotiqForceServo(
                    dict(hold=hold, drivers=drivers, settings=self.cfg), ASSET
                )
        for i, n in enumerate(meta["tips"]):
            self.lookup[m.geom(n).id] = i + (2 if self.h else 0)
        self.force = np.zeros(len(self.support_names))
        self.tmp = np.zeros(6)
        if not 0.0 < tip_cap <= 10.0 or not 0.0 <= preload <= tip_cap:
            raise ValueError("Invalid P drive envelope")
        self.preload = preload
        self.tip_cap = tip_cap
        self.bias = None
        if tip_norm is not None and not 0.0 < tip_norm <= 10.0:
            raise ValueError("Invalid P vector limit")
        self.tip_norm = tip_norm
        self.tip_ids = [m.geom(n).id for n in meta["tips"]]
        self.nt = 3 * len(self.tip_ids)
        self.push = push
        self.tool_contacts = set()
        self.unexpected = set()
        self.max_overlaps = 0.0
        self.tip_peak = 0.0
        self.peak = np.zeros_like(self.force)
        self.axis = m.geom_bodyid
        self.sockets = {i for i in range(m.ngeom) if m.geom(i).name.startswith("sock")}

    def contacts(self):
        self.force.fill(0.0)
        d, m = self.d, self.m
        unintended = False
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            x, y = int(self.axis[a]), int(self.axis[b])
            if y in self.objects:
                x, y, a, b = y, x, b, a
            if x in self.objects and y not in self.objects:
                j = self.lookup.get(b)
                if a in self.sockets:
                    self.unexpected.add((m.geom(a).name.split(":")[0], m.body(y).name))
                    unintended = True
                elif j is not None and self.targets[j] == x:
                    mj.mj_contactForce(m, d, i, self.tmp)
                    self.force[j] += max(0.0, self.tmp[0])
                else:
                    self.unexpected.add((m.body(x).name, m.body(y).name))
                    unintended = True
            elif (
                x not in self.objects
                and y not in self.objects
                and (a in self.tip_ids or b in self.tip_ids)
            ):
                self.tool_contacts.add(tuple(sorted([m.body(x).name, m.body(y).name])))
                unintended = True
            if x in self.objects or a in self.tip_ids or b in self.tip_ids:
                self.max_overlaps = max(self.max_overlaps, -float(c.dist))
        self.peak = np.maximum(self.peak, self.force)
        return unintended

    def command(self):
        d, m = self.d, self.m
        if self.h:
            target = self.cfg["nominal_force_command_per_jaw_N"]
            if self.servo:
                self.theta = self.servo.command(
                    dict(zip(self.servo.names, d.qpos[:8])),
                    dict(zip(self.servo.names, d.qvel[:8])),
                    self.force[:2],
                    target,
                    self.dt,
                )
            else:
                # Same midpoint force admittance as the native clamp test. Use the
                # tabulated parallel-branch Jacobian in place of a per-step SVD.
                gain = np.interp(d.actuator_length[0], self.x, self.g)
                inertia = self.cfg["force_admittance_virtual_inertia"]
                damping = self.cfg["force_admittance_virtual_damping"]
                port = gain * (target - max(self.force[:2]))
                h = self.dt / (2 * inertia)
                mid = (self.velocity + h * port) / (1 + h * damping)
                self.velocity = 2 * mid - self.velocity
                self.theta = min(0.8, max(0.0, self.theta + self.dt * mid))
            d.ctrl[0] = min(
                255.0, max(0.0, -m.actuator_biasprm[0, 1] * self.theta / m.actuator_gainprm[0, 0])
            )
        if self.nt:
            # Local +z follows the inward normal. Neutral position is tangent
            # to the CAD surface. The guide only acts through the tool's mass.
            p = d.qpos[-self.nt :].reshape(-1, 3)
            v = d.qvel[-self.nt :].reshape(-1, 3)
            u = d.ctrl[-self.nt :].reshape(-1, 3)
            if self.bias is None:
                u[:, :2] = np.clip(-6000 * p[:, :2] - 26 * v[:, :2], -6.0, 6.0)
                u[:, 2] = np.clip(self.preload - 1800 * p[:, 2] - 12 * v[:, 2], 0.0, self.tip_cap)
            else:
                from .preload import RAMP

                # Gravity-only prescription, completed before any horizontal push.
                a = 0.5 - 0.5 * np.cos(np.pi * d.time / RAMP) if d.time < RAMP else 1.0
                u[:, :2] = np.clip(
                    a * self.bias[:, :2] - 6000 * p[:, :2] - 26 * v[:, :2], -6.0, 6.0
                )
                f = self.preload + a * (self.bias[:, 2] - self.preload)
                u[:, 2] = np.clip(f - 1800 * p[:, 2] - 12 * v[:, 2], 0.0, self.tip_cap)
            if self.tip_norm is not None:
                # A bound on the whole drive vector also covers a surface
                # normal tilted relative to the guide. Keep measuring fn.
                u *= self.tip_norm / np.maximum(
                    self.tip_norm, np.linalg.norm(u, axis=1, keepdims=True)
                )
            self.tip_peak = max(self.tip_peak, float(u[:, 2].max()))


def schedule(t):
    if t < 0.75 or t >= 1.35:
        return 0.0
    if t < 0.85:
        return 0.5 - 0.5 * np.cos(np.pi * (t - 0.75) / 0.1)
    if t < 1.25:
        return 1.0
    return 0.5 + 0.5 * np.cos(np.pi * (t - 1.25) / 0.1)


def classify(values, meta, stop, dt, duration):
    times = values["time"]
    distance = values["mm"].max(axis=1)
    angle = values["deg"].max(axis=1)
    acc = (distance <= 10.0) & (angle <= 10.0)
    loaded = times >= 0.3 - 1.0e-9
    active = values["force"] > 0.1
    all_on = active.all(axis=1) if active.shape[1] else np.zeros(len(times), bool)
    stable = bool(times[-1] >= duration - 0.5 * dt and acc.all())
    okhold = bool(times[-1] >= 0.75 - 0.5 * dt and acc[times < 0.75].all())
    retention = float(all_on[loaded].mean()) if loaded.any() else 0.0
    last = times > duration - 0.2
    end = float(all_on[last].mean()) if last.any() else 0.0
    bad = values["unexpected"].astype(bool)
    return dict(
        gravity_hold=okhold,
        pose_hold=stable,
        all_contacts_fraction=retention,
        last_all_contacts_fraction=end,
        unexpected_fraction=float(bad.mean()),
        max_mm=float(distance.max()),
        max_deg=float(angle.max()),
        end_mm=float(distance[-1]),
        end_deg=float(angle[-1]),
        first_limit_s=None if acc.all() else float(times[np.flatnonzero(~acc)[0]]),
        stop=stop,
        time_s=float(times[-1]),
        pass_full=bool(stable and min(retention, end) >= 0.8 and not bad.any()),
    )


def run(
    mode,
    tag,
    profile,
    stage="selected",
    control="all",
    push=5.0,
    dt=DT,
    preload=2.0,
    exact=False,
    duration=2.0,
    folder=None,
    row=None,
    load="gravity",
    axis=(1.0, 0.0, 0.0),
    clear=False,
    sockets=True,
    tip_cap=10.0,
    tip_norm=None,
    bias=None,
):
    start = time.monotonic()
    r = row if row is not None else locate(mode, tag, profile)
    m, d, xml, meta = build(r, stage, control, dt, sockets=sockets)
    if clear:
        xml = clear_start(m, d, xml, meta)
    if load == "pilot":
        if r["kind"] == "box":
            raise ValueError("Pilot loads for one free body only")
        m.opt.gravity[:] = 0.0
        mj.mj_forward(m, d)
    elif load != "gravity":
        raise ValueError(load)
    ctrl = Controller(m, d, meta, push, preload, exact, tip_cap, tip_norm)
    if bias is not None:
        ctrl.bias = np.asarray(bias, dtype=float)
        if (
            ctrl.h
            or ctrl.bias.shape != (len(meta["tips"]), 3)
            or not np.isfinite(ctrl.bias).all()
            or np.max(np.abs(ctrl.bias[:, :2])) > 6.0 + 1.0e-7
            or np.min(ctrl.bias[:, 2]) < -1.0e-7
            or np.max(ctrl.bias[:, 2]) > tip_cap + 1.0e-7
        ):
            raise ValueError("Invalid feedforward tip preload")
    ids = ctrl.objects
    anchor = d.xpos[ids].copy()
    init_rot = d.xmat[ids].copy()
    initial_q = d.qpos.copy()
    com0 = d.xipos[ids].copy()
    nominal = -np.array(r["T_world_from_object"])[:3, 2] if load == "pilot" else np.zeros(3)
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    n = int(round(duration / dt)) + 1
    data = dict(
        time=np.zeros(n),
        mm=np.zeros((n, len(ids))),
        deg=np.zeros((n, len(ids))),
        force=np.zeros((n, len(ctrl.force))),
        unexpected=np.zeros(n, bool),
        push_n=np.zeros(n),
        motor=np.zeros(n),
        qpos=np.zeros((n, m.nq)),
        qvel=np.zeros((n, m.nv)),
        ctrl=np.zeros((n, m.nu)),
        com=np.zeros((n, len(ids), 3)),
        actuator=np.zeros((n, m.nu)),
        loop_residual=np.zeros(n),
    )
    stop = "finished"
    initial_overlap = None
    for i in range(n):
        t = i * dt
        push_n = push * schedule(t)
        d.xfrc_applied[:] = 0
        d.xfrc_applied[ids[0], :3] = axis * push_n + nominal
        if load == "pilot":
            # The origin for the predeclared point task is the surface center.
            p = d.xpos[ids[0]] + d.xmat[ids[0]].reshape(3, 3) @ init_rot[0].reshape(3, 3).T @ (
                -anchor[0]
            )
            d.xfrc_applied[ids[0], 3:] = np.cross(p - d.xipos[ids[0]], nominal)
        # Recompute sensors and forward dynamics at the state saved below.
        mj.mj_forward(m, d)
        data["unexpected"][i] = ctrl.contacts()
        if i == 0:
            initial_overlap = ctrl.max_overlaps * 1.0e3
        ctrl.command()
        data["time"][i] = d.time
        data["com"][i] = d.xipos[ids]
        data["mm"][i] = np.linalg.norm(d.xipos[ids] - com0, axis=1) * 1.0e3
        data["deg"][i] = np.degrees(
            np.arccos(np.clip(0.5 * ((d.xmat[ids] * init_rot).sum(1) - 1), -1.0, 1.0))
        )
        data["force"][i] = ctrl.force
        data["qpos"][i] = d.qpos
        data["qvel"][i] = d.qvel
        data["ctrl"][i] = d.ctrl
        data["push_n"][i] = push_n
        if ctrl.h:
            eq = d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
            data["loop_residual"][i] = np.abs(d.efc_pos[eq]).max()
        if data["mm"][i].max() > 0.45e3:
            stop = "left_workspace"
            break
        if i < n - 1:
            mj.mj_step(m, d)
            data["actuator"][i] = d.actuator_force
            if ctrl.h:
                data["motor"][i] = d.actuator_force[0]
        if (d.warning.number > 0).any():
            raise RuntimeError("MuJoCo integration warning")
    data = {k: v[: i + 1] for k, v in data.items()}
    if not all(np.isfinite(v).all() for v in data.values()) or not np.isclose(
        data["time"][-1], dt * i
    ):
        raise ValueError("Non-finite or reset trajectory")
    if ctrl.h and abs(data["motor"]).max() > 5.00001:
        raise ValueError("Invalid motor torque")
    active = data["time"] >= 0.3
    stat = classify(data, meta, stop, dt, duration)
    if clear and not meta["clear_start_ok"]:
        stat["pass_full"] = False
    report = dict(
        **meta,
        **stat,
        id=tag,
        mode=mode,
        profile=profile,
        control=control,
        stage=stage,
        nominal_load=load,
        command_push_n=push,
        actual_peak_push_n=float(data["push_n"].max()),
        axis=axis.tolist(),
        dt=dt,
        duration=duration,
        preload_n=preload,
        tip_cmd_cap_n=tip_cap,
        tip_norm_cap_n=tip_norm,
        initial_penetration_mm=initial_overlap,
        peak_penetration_mm=ctrl.max_overlaps * 1.0e3,
        support_names=ctrl.support_names,
        peak_normal_force_n=ctrl.peak.tolist(),
        avg_normal_force_n=data["force"][active].mean(0).tolist() if active.any() else None,
        contact_fraction=(data["force"][active] > 0.1).mean(0).tolist() if active.any() else None,
        unexpected=sorted(ctrl.unexpected),
        interference=sorted(ctrl.tool_contacts),
        max_motor_torque_nm=float(np.abs(data["motor"]).max()),
        max_tip_cmd_n=ctrl.tip_peak,
        max_loop_error=float(data["loop_residual"].max()),
        exact_servo=exact,
        object_driven=False,
        robot_arms=False,
        initial_qpos=initial_q.tolist(),
        clear_start=clear,
        rho=r["rho"] if stage == "selected" else None,
        near=r[stage]["within10"],
        cost_s=time.monotonic() - start,
    )
    if bias is not None:
        from .preload import RAMP

        report.update(tip_bias_n=ctrl.bias.tolist(), bias_ramp_s=RAMP)
    if folder:
        path = Path(folder)
        path.mkdir(exist_ok=True, parents=True)
        scene_path = portable(path, xml, initial_q, data["ctrl"][0], load)
        report["xml_sha256"] = digest(scene_path)
        save_npz(path / "trace.npz", **data)
        report["trace_sha256"] = digest(path / "trace.npz")
        save_json(path / "result.json", report)
    return report, data


def line(r):
    return [
        r["mode"],
        r["id"],
        r["profile"],
        r["control"],
        r["command_push_n"],
        "pass" if r["pass_full"] else "fail",
        r["pose_hold"],
        round(r["all_contacts_fraction"], 3),
        round(r["max_mm"], 2),
        round(r["max_deg"], 2),
        r["first_limit_s"],
        None if r["avg_normal_force_n"] is None else np.round(r["avg_normal_force_n"], 2).tolist(),
        round(r["initial_penetration_mm"], 3),
        r["unexpected"],
        r["interference"],
        round(r["cost_s"], 2),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode")
    p.add_argument("tag")
    p.add_argument("profile")
    p.add_argument("--push", type=float, default=5.0)
    p.add_argument("--control", choices=("none", "gripper", "all", "tips"), default="all")
    p.add_argument("--stage", choices=("selected", "first_raw"), default="selected")
    p.add_argument("--dt", type=float, default=DT)
    p.add_argument("--preload", type=float, default=2.0)
    p.add_argument("--tip-cap", type=float, default=10.0)
    p.add_argument("--tip-norm", type=float)
    p.add_argument("--exact", action="store_true")
    p.add_argument("--clear", action="store_true")
    p.add_argument("--legacy-native-masks", dest="sockets", action="store_false")
    p.add_argument("--folder", type=Path)
    p.add_argument("--load", choices=("gravity", "pilot"), default="gravity")
    arguments = vars(p.parse_args())
    result, _ = run(**arguments)
    print(json.dumps(result, indent=2))
