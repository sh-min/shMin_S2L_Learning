"""Entry points for HOT3D and ARCTIC P1 experiments."""

import argparse
from pathlib import Path

import torch

from .experiment import pretrain, generate, fit
from .predict import predict

ROOT = Path(__file__).resolve().parents[1]


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return n


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="HOT3D and ARCTIC P1 contact transfer experiments")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=ROOT / "processed/hot3d")
    common.add_argument("--out", type=Path, default=ROOT / "runs/contactnet")
    common.add_argument("--seed", type=int, default=3)
    common.add_argument("--val-people", nargs="+", default=["P0002"])
    common.add_argument("--val-objects", type=int, nargs="*", default=[4, 9, 14, 19, 24, 29])
    common.add_argument("--test-people", nargs="+", default=[])
    common.add_argument("--test-objects", type=int, nargs="+", default=[])
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--init", type=Path, help="Initial model weights, fresh optimizer")
    training.add_argument("--lr", type=float, default=0.0001)
    training.add_argument("--epochs", type=positive, default=1)
    training.add_argument("--steps", type=positive, help="Cap training steps per epoch")
    training.add_argument("--val-steps", type=positive, help="Cap validation steps")
    sub = p.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("pretrain", parents=[common, training])
    pre.add_argument("--batch", type=positive, default=32)
    modes = [
        "single",
        "single-per-object",
        "both",
        "all",
        "arctic-single",
        "arctic-hinge",
        "arctic-mixed",
    ]
    pre.add_argument("--mode", choices=modes, default="single")
    pre.add_argument("--stride", type=positive, default=5)
    pre.add_argument("--min-units", type=positive, default=2)
    pre.add_argument("--shuffle-buffer", type=positive, default=256)
    gt = sub.add_parser("teacher", parents=[common])
    gt.add_argument("--task", type=Path, required=True)
    gt.add_argument("--mode", choices=modes, default="both")
    gt.add_argument("--stride", type=positive, default=5)
    gt.add_argument("--min-units", type=positive, default=3)
    gt.add_argument("--samples", type=positive, default=128)
    gt.add_argument("--val-samples", type=positive, default=32)
    gt.add_argument(
        "--per-clip",
        type=positive,
        default=4,
        help="Observation cap per clip, separately per scene type in arctic-mixed mode",
    )
    gt.add_argument("--partitions", type=positive, default=8)
    gt.add_argument("--trials", type=positive, default=6)
    gt.add_argument("--workers", type=positive, default=1)
    supervised = sub.add_parser("fit", parents=[common, training])
    supervised.add_argument("--labels", type=Path, required=True)
    supervised.add_argument("--accumulate", type=positive, default=1)
    supervised.add_argument("--cache-inputs", action="store_true")
    supervised.add_argument(
        "--save-every", type=int, default=0, help="Save restart state every N optimizer updates"
    )
    supervised.add_argument(
        "--resume", action="store_true", help="Continue the same run from its restart.pt"
    )
    supervised.add_argument(
        "--from-hot3d",
        action="store_true",
        help="Initialize ARCTIC P1 weights from a separate HOT3D checkpoint",
    )
    supervised.add_argument(
        "--closure",
        action="store_true",
        help="Condition the final point on approximate force responses for each possible completion",
    )
    supervised.add_argument(
        "--lookahead",
        action="store_true",
        help="Include --closure and estimate remaining anchors from observed geometry",
    )
    supervised.add_argument(
        "--round-axes",
        action="store_true",
        help="Add projected pair-axis capacities to the rigid PPP/PPPP decoder",
    )
    supervised.add_argument(
        "--metric-targets",
        action="store_true",
        help="Weight feasible groups and tuples by rho and distances in physical units",
    )
    supervised.add_argument(
        "--partition-mechanics",
        action="store_true",
        help="Give PRN force response statistics of local surface representatives",
    )
    supervised.add_argument(
        "--relational",
        action="store_true",
        help="Add contact distance, normal wrench and opposing-pair features to CAN",
    )
    supervised.add_argument(
        "--tuple-mix",
        type=float,
        default=0.5,
        help="Quality-weighted tuple CE fraction, 0 = original set loss",
    )
    supervised.add_argument("--beam", type=positive, default=4)
    supervised.add_argument(
        "--tuple-power",
        type=float,
        default=1.0,
        help="Exponent on (1+rho) in the tuple target distribution",
    )
    supervised.add_argument(
        "--tuple-penalty",
        type=float,
        default=0.0,
        help="Normalized mean contact distance penalty in the tuple targets",
    )
    supervised.add_argument("--top", type=positive, default=2)
    pred = sub.add_parser("predict", parents=[common])
    pred.add_argument("--init", type=Path, required=True)
    pred.add_argument("--task", type=Path, required=True)
    pred.add_argument("--partitions", type=positive, default=8)
    pred.add_argument("--beam", type=positive, default=4)
    pred.add_argument("--quality", type=Path, help="Supervised point-contact tuple scorer")
    pred.add_argument("--draws", type=int, default=0)
    pred.add_argument("--temperature", type=float, default=1.0)
    pred.add_argument("--extra-prior", type=float, default=0.0)
    pred.add_argument("--penalty", type=float, default=0.0)
    pred.add_argument("--sample-top", type=positive)
    pred.add_argument(
        "--reserve-near",
        type=int,
        default=0,
        help="Reserve up to this many LP checks for nearby tuples",
    )
    pred.add_argument("--distance-limit-mm", type=float, default=10.0)
    pred.add_argument("--guarded", action="store_true")
    pred.add_argument("--top", type=positive, default=2)
    pred.add_argument("--clip", help="e.g. train_aria/clip-001849.npz")
    pred.add_argument("--row", type=int)
    pred.add_argument("--samples", type=positive, default=8)
    pred.add_argument("--mode", choices=modes, default="both")
    pred.add_argument("--stride", type=positive, default=5)
    pred.add_argument("--min-units", type=positive, default=3)
    args = p.parse_args(argv)
    if args.seed < 0:
        p.error("seed must be nonnegative")
    if bool(args.test_people) != bool(args.test_objects):
        p.error("Specify both test people and test objects")
    if set(args.test_people) & set(args.val_people) or set(args.test_objects) & set(
        args.val_objects
    ):
        p.error("Validation and test identities must be disjoint")
    if args.command == "fit" and not 0 <= args.tuple_mix <= 1:
        p.error("tuple-mix must be in [0, 1]")
    if args.command == "fit" and (args.save_every < 0 or (args.resume and not args.save_every)):
        p.error("--resume requires a positive --save-every")
    if args.command == "fit" and not (
        0 < args.tuple_power < float("inf") and 0 <= args.tuple_penalty < float("inf")
    ):
        p.error("Invalid tuple weighting")
    if args.command in ("pretrain", "fit") and not 0 < args.lr < float("inf"):
        p.error("lr must be finite and positive")
    if args.command == "predict" and ((args.clip is None) != (args.row is None)):
        p.error("--clip and --row must be used together")
    if args.command == "predict" and (
        not 0 <= args.reserve_near <= args.beam * args.top
        or not 0 <= args.distance_limit_mm < float("inf")
        or (args.reserve_near and args.quality is None)
    ):
        p.error(
            "Use --quality with --reserve-near in [0, beam * top] and finite nonnegative distance"
        )
    if args.command == "predict" and (
        args.draws < 0 or args.temperature <= 0 or args.extra_prior < 0 or args.penalty < 0
    ):
        p.error("Invalid candidate generation settings")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    {"pretrain": pretrain, "teacher": generate, "fit": fit, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
