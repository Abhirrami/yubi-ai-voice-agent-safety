"""Single-command local runner for the Yubi Voice Safety project.

Run from the repository root with: python run.py
It installs pinned direct dependencies, executes tests/evaluation/benchmark,
then starts the API and dashboard. Use --no-install in prebuilt containers.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(label: str, command: list[str]) -> None:
    print(f"\n{'=' * 16} {label} {'=' * 16}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Yubi Voice Safety end-to-end")
    parser.add_argument(
        "--no-install", action="store_true",
        help="skip pip install when dependencies are already installed (Docker)",
    )
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    py = sys.executable
    if not args.no_install:
        run_step("Install locked dependencies", [py, "-m", "pip", "install", "-r", "requirements-lock.txt"])

    run_step("Regression tests", [py, "-m", "pytest", "-v"])
    run_step("Labeled evaluation", [py, "-m", "src.evaluate"])
    run_step("Sample workload benchmark", [py, "-m", "src.engine"])

    run_step(
        "Start API and seven-page dashboard",
        [py, "-m", "uvicorn", "src.api:app", "--host", args.host, "--port", str(args.port)],
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"\nStartup stopped: command failed with exit code {exc.returncode}.", file=sys.stderr)
        raise SystemExit(exc.returncode)
    except KeyboardInterrupt:
        print("\nYubi Voice Safety stopped.", flush=True)
