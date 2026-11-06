#!/usr/bin/env python
"""Minimal integration case for the declared function `hotpp.train`.

Runs the declared training program (`{python} -m hotpp.entrypoints.main train
-i input.yaml -o model`, the same argv the Studio hotpp.train adapter prepares)
for one epoch on the tracked charged-dimer subset, then checks the promised
artifacts. This proves user-environment availability (installation, CUDA,
entrypoint) and computation runnability only; it is not a correctness, accuracy
or convergence test.

Usage:
    python run-test.py [--repo-root <path to the hotpp checkout>]

Run it from a fresh working directory: the case creates ./run-train/ there.
Exit codes: 0 = passed, 1 = failed, 2 = blocked (environment/capability missing).
The last stdout line is `HOTPP_AIMLAB_TEST_RESULT {...}` for result recording.
"""

import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parent))
import hotpp_test_common as common  # noqa: E402


def main(argv):
    explicit_root = None
    if argv:
        if len(argv) != 2 or argv[0] != "--repo-root":
            print("usage: run-test.py [--repo-root <path to the hotpp checkout>]")
            return 1
        explicit_root = argv[1]
    report = {"case": "hotpp.train.basic"}
    try:
        report["environment"] = common.check_environment(require_cuda=True)
        repository_root = common.resolve_repository_root(explicit_root)
        report["repository_root"] = str(repository_root)
        run_dir = common.prepare_run(CASE_DIR, "run-train", repository_root)
        report["run_directory"] = str(run_dir)

        process = common.run_stream(
            common.hotpp_argv("train", "-i", "input.yaml", "-o", "model"), run_dir
        )
        if process.returncode != 0:
            raise AssertionError("`hotpp train` exited with code %d" % process.returncode)

        model_path = common.require_file(run_dir / "model" / "best.pt", 1000)
        checkpoint_path = common.require_file(run_dir / "model" / "best.ckpt", 1000)
        metadata_path = common.require_file(run_dir / "metadata.yaml", 10)

        import torch

        model = torch.load(str(model_path), map_location="cpu", weights_only=False)
        cutoff = float(model.cutoff)
        if abs(cutoff - 5.0) > 1e-6:
            raise AssertionError(
                "loaded model reports cutoff %.6f but input.yaml configures 5.0" % cutoff
            )
        elements = sorted(int(z) for z in model.all_elements.cpu().tolist())
        if elements != [1, 6, 7, 8]:
            raise AssertionError("unexpected trained elements %r (expected H,C,N,O)" % elements)
        metadata = common.load_yaml(metadata_path)
        for key in ("cutoff", "elements", "ground_energy", "std", "mean", "nNeighbor"):
            if key not in metadata:
                raise AssertionError("metadata.yaml is missing key %r" % key)
        report["model"] = {
            "path": str(model_path),
            "cutoff": cutoff,
            "elements": elements,
        }
        report["checkpoint"] = str(checkpoint_path)
        report["checks"] = [
            "environment and CUDA device available",
            "`hotpp train` exit code 0",
            "model/best.pt exists and loads as an eager HotPP model",
            "model/best.ckpt exists",
            "metadata.yaml exists and carries the training statistics",
        ]
    except common.Blocked as error:
        report["error"] = str(error)
        print("[blocked] " + str(error), flush=True)
        return common.finish("blocked", report)
    except Exception as error:  # noqa: BLE001 - report the real failure
        report["error"] = "%s: %s" % (type(error).__name__, error)
        print("[failed] " + report["error"], flush=True)
        return common.finish("failed", report)
    return common.finish("passed", report)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
