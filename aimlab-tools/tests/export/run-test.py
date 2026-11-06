#!/usr/bin/env python
"""Minimal integration case for the declared function `hotpp.export`.

The declared export program (`{python} -m hotpp.entrypoints.main freeze
<model-file> -s <symbols> -o infer.pt --double -d cuda`, the same argv the
Studio hotpp.export adapter prepares, with the symbol array expanded into
separate tokens) needs a complete eager model. This repository does not track
such a model artifact, so the case first runs the same one-epoch minimal
training as the hotpp.train case and treats the produced model/best.pt purely
as a prerequisite. The assertions apply to the freeze command only, plus the
prerequisite exit status.

This proves user-environment availability and computation runnability only; it
is not a correctness, accuracy or convergence test.

Usage:
    python run-test.py [--repo-root <path to the hotpp checkout>]

Run it from a fresh working directory: the case creates ./run-export/ there.
Exit codes: 0 = passed, 1 = failed, 2 = blocked (environment/capability missing).
The last stdout line is `HOTPP_AIMLAB_TEST_RESULT {...}` for result recording.
"""

import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parent))
import hotpp_test_common as common  # noqa: E402

# Chemical symbols of the tracked charged-dimer subset (C, H, N, O). The LAMMPS
# consumer order is a test choice; it is not a scientific recommendation.
SYMBOLS = ["C", "N", "O", "H"]


def main(argv):
    explicit_root = None
    if argv:
        if len(argv) != 2 or argv[0] != "--repo-root":
            print("usage: run-test.py [--repo-root <path to the hotpp checkout>]")
            return 1
        explicit_root = argv[1]
    report = {"case": "hotpp.export.basic"}
    try:
        report["environment"] = common.check_environment(require_cuda=True)
        repository_root = common.resolve_repository_root(explicit_root)
        report["repository_root"] = str(repository_root)
        run_dir = common.prepare_run(CASE_DIR, "run-export", repository_root)
        report["run_directory"] = str(run_dir)

        setup = common.run_stream(
            common.hotpp_argv("train", "-i", "input.yaml", "-o", "model"), run_dir
        )
        if setup.returncode != 0:
            raise AssertionError(
                "prerequisite `hotpp train` exited with code %d" % setup.returncode
            )
        model_path = common.require_file(run_dir / "model" / "best.pt", 1000)
        report["prerequisite_model"] = str(model_path)

        export = common.run_stream(
            common.hotpp_argv(
                "freeze",
                "model/best.pt",
                "-s",
                *SYMBOLS,
                "-o",
                "infer.pt",
                "--double",
                "-d",
                "cuda",
            ),
            run_dir,
        )
        if export.returncode != 0:
            raise AssertionError("`hotpp freeze` exited with code %d" % export.returncode)

        ase_path = common.require_file(run_dir / "ase-infer.pt", 1000)
        lammps_path = common.require_file(run_dir / "lammps-infer.pt", 1000)

        import torch

        ase_module = torch.jit.load(str(ase_path), map_location="cpu")
        lammps_module = torch.jit.load(str(lammps_path), map_location="cpu")
        ase_parameters = list(ase_module.parameters())
        lammps_parameters = list(lammps_module.parameters())
        if not ase_parameters or not lammps_parameters:
            raise AssertionError("a TorchScript export has no parameters")
        if ase_parameters[0].dtype != torch.float64:
            raise AssertionError(
                "ase-infer.pt is not float64 although --double was requested: %s"
                % ase_parameters[0].dtype
            )
        report["outputs"] = {
            "ase-infer.pt": str(ase_path),
            "lammps-infer.pt": str(lammps_path),
            "symbols": SYMBOLS,
        }
        report["checks"] = [
            "environment and CUDA device available",
            "prerequisite `hotpp train` exit code 0 and model/best.pt present",
            "`hotpp freeze` exit code 0",
            "ase-infer.pt and lammps-infer.pt exist",
            "both artifacts load with torch.jit.load on CPU",
            "ase-infer.pt carries float64 parameters as requested by --double",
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
