"""Command-line front for the dr_distill round: ``smoke`` or ``run``.

``main`` keeps the argparse surface of the old single module verbatim so
``python -m experiments.scripts.distill_camera smoke|run`` behaves identically.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .config import ROOT, SEEDS, TOTAL_STEPS, _facade


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``smoke`` or ``run --seeds N ...``.

    Args:
        argv: CLI args (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success).
    """
    # description comes from the facade's doc: the old module's first line.
    parser = argparse.ArgumentParser(
        description=_facade().__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_smoke = sub.add_parser("smoke", help="tiny CPU/GPU distillation + loss read")
    p_smoke.add_argument("--num-envs", type=int, default=8)
    p_smoke.add_argument("--iters", type=int, default=4)
    p_smoke.add_argument("--backend", default="cpu", choices=("cpu", "gpu"))
    p_smoke.add_argument("--root", default="runs/distill_camera/smoke")
    p_run = sub.add_parser("run", help="the real seeds (resume-aware, appends)")
    p_run.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p_run.add_argument("--steps", type=int, default=TOTAL_STEPS)
    p_run.add_argument("--root", default=ROOT)
    args = parser.parse_args(argv)

    if args.cmd == "smoke":
        print(json.dumps(_facade().smoke(num_envs=args.num_envs, iters=args.iters,
                                         backend=args.backend, root=args.root),
                         indent=2, default=str))
        return 0

    outcomes = []
    for seed in args.seeds:
        print(f"[distill] seed {seed} ...", flush=True)
        outcome = _facade().run_seed(seed, root=args.root, steps=args.steps)
        outcomes.append(outcome)
        print(json.dumps(outcome, indent=2, default=str), flush=True)
    print(json.dumps(outcomes, indent=2, default=str))
    return 0
