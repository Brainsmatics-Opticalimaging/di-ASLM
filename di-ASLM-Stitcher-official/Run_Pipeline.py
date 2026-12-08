#!/usr/bin/env python3
"""
Run the ANTs stitching pipeline steps sequentially with one shared config.

The four steps are:
  Step1  - XY plane alignment via overlapping projections + nonlinear
            per-layer deformation propagation (paper Step 1 + Step 2).
  Step2  - Z overlap NCC estimation + boundary fusion (paper Step 3).
  Step3  - Optional: commit Step 2's Fusion outputs back into the
            Transforms directory so that Step 4 reads a complete set.
  Step4  - Optional: intra-slice rigid strip stitching into a per-Z global
            canvas. In the official ANTs release this step runs *after*
            the non-rigid inter-section alignment (different convention
            from the Elastix-based demo).

Recommended sbatch pattern:
  export RUN_XY_ANTS=1
  export RUN_Z_FUSION=1
  export RUN_Z_FUSIONTOTRANS=1
  export RUN_XY_STITCH=1
  export PIPELINE_LAUNCHER="mpirun -np ${SLURM_NPROCS}"
  python3 Run_Pipeline.py -c config.json

Do not launch this wrapper itself with mpirun/srun. Use PIPELINE_LAUNCHER or
--launcher so each child step is launched once, in order.
"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


SCRIPT_DIR = Path(__file__).resolve().parent

STEPS = [
    ("STEP1_XY", "Step1_XY_Alignment_and_Nonlinear_Propagation.py", "RUN_XY_ANTS"),
    ("STEP2_Z",  "Step2_Z_Alignment_and_Fusion.py",                  "RUN_Z_FUSION"),
    ("STEP3_COMMIT", "Step3_Commit_Fusion_to_Transforms.py",        "RUN_Z_FUSIONTOTRANS"),
    ("STEP4_RIGID", "Step4_Intra_Slice_Rigid_Stitching.py",         "RUN_XY_STITCH"),
]

TRUE_VALUES = {"1", "true", "yes", "y", "on", "run", "enable", "enabled"}
FALSE_VALUES = {"0", "false", "no", "n", "off", "skip", "disable", "disabled"}


def parse_switch(value: str | None, default: bool = True) -> bool:
    if value is None or value == "":
        return default

    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False

    raise ValueError(f"invalid switch value: {value!r}, expected 1/0, true/false, yes/no, on/off")


def add_step_switch(parser: argparse.ArgumentParser, name: str, env_name: str) -> None:
    option_name = name.lower().replace("_", "-")
    parser.add_argument(
        f"--run-{option_name}",
        choices=["0", "1"],
        default=None,
        help=f"Whether to run {name}. Overrides {env_name}.",
    )


def step_enabled(args: argparse.Namespace, name: str, env_name: str) -> bool:
    attr = f"run_{name.lower()}"
    cli_value = getattr(args, attr)
    if cli_value is not None:
        return parse_switch(cli_value)
    return parse_switch(os.environ.get(env_name), default=True)


def build_command(launcher: str, python_executable: str, script_path: Path, config_path: Path) -> list[str]:
    command = []
    if launcher.strip():
        command.extend(shlex.split(launcher))
    command.extend([python_executable, str(script_path), "-c", str(config_path)])
    return command


def run_step(name: str, command: list[str], cwd: Path, dry_run: bool) -> int:
    printable = " ".join(shlex.quote(part) for part in command)
    print(f"\n========== {name} ==========", flush=True)
    print(f"[command] {printable}", flush=True)

    if dry_run:
        print(f"[dry-run] skip execute {name}", flush=True)
        return 0

    start = time.time()
    result = subprocess.run(command, cwd=str(cwd))
    elapsed = time.time() - start
    print(f"[{name}] exit code: {result.returncode}, elapsed: {elapsed:.2f}s", flush=True)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequential wrapper for Step1..Step4 of the ANTs stitching pipeline.")
    parser.add_argument("-c", "--config", required=True, type=Path, help="Shared config json path.")
    parser.add_argument(
        "--launcher",
        default=os.environ.get("PIPELINE_LAUNCHER", ""),
        help="Optional command prefix for every step, e.g. 'mpirun -np 32' or 'srun -n 32'. Defaults to PIPELINE_LAUNCHER.",
    )
    parser.add_argument(
        "--python",
        default=os.environ.get("PIPELINE_PYTHON", sys.executable),
        help="Python executable used for child scripts. Defaults to PIPELINE_PYTHON or current Python.",
    )
    parser.add_argument("--keep-going", action="store_true", help="Continue later enabled steps after a step fails.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing them.")

    for name, _, env_name in STEPS:
        add_step_switch(parser, name, env_name)

    args = parser.parse_args()

    config_path = args.config.resolve()
    if not config_path.exists():
        print(f"[Error] Config file not found: {config_path}", file=sys.stderr)
        return 2

    enabled_steps = []
    for name, script_name, env_name in STEPS:
        script_path = SCRIPT_DIR / script_name
        if not script_path.exists():
            print(f"[Error] Step script not found: {script_path}", file=sys.stderr)
            return 2

        enabled = step_enabled(args, name, env_name)
        status = "run" if enabled else "skip"
        print(f"[plan] {name}: {status} ({env_name}={os.environ.get(env_name, '')!r})", flush=True)
        if enabled:
            enabled_steps.append((name, script_path))

    if not enabled_steps:
        print("[Info] No enabled steps. Nothing to do.", flush=True)
        return 0

    failed = []
    for name, script_path in enabled_steps:
        command = build_command(args.launcher, args.python, script_path, config_path)
        return_code = run_step(name, command, cwd=SCRIPT_DIR, dry_run=args.dry_run)
        if return_code != 0:
            failed.append((name, return_code))
            if not args.keep_going:
                print(f"[Error] Stop after failed step: {name}", file=sys.stderr, flush=True)
                break

    if failed:
        print("\n========== failed steps ==========", file=sys.stderr, flush=True)
        for name, return_code in failed:
            print(f"{name}: exit code {return_code}", file=sys.stderr, flush=True)
        return failed[0][1] or 1

    print("\n========== pipeline complete ==========", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
