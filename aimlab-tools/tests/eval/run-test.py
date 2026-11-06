#!/usr/bin/env python
"""Minimal integration case for the declared function `hotpp.eval`.

The declared evaluation program (`{python} -m hotpp.entrypoints.main eval -m
<model-file> -d <dataset-file> --device cuda --datatype ase`, the same argv the
Studio hotpp.eval adapter prepares) needs a complete eager model. This
repository does not track such a model artifact, so the case first runs the
same one-epoch minimal training as the hotpp.train case and treats the produced
model/best.pt purely as a prerequisite. The assertions apply to the eval
command only, plus the prerequisite exit status.

This proves user-environment availability and computation runnability only; it
is not a correctness, accuracy or convergence test.

Usage:
    python run-test.py [--repo-root <path to the hotpp checkout>]

Run it from a fresh working directory: the case creates ./run-eval/ there.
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
    report = {"case": "hotpp.eval.basic"}
    try:
        report["environment"] = common.check_environment(require_cuda=True)
        repository_root = common.resolve_repository_root(explicit_root)
        report["repository_root"] = str(repository_root)
        run_dir = common.prepare_run(CASE_DIR, "run-eval", repository_root)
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

        evaluation = common.run_stream(
            common.hotpp_argv(
                "eval",
                "-m",
                "model/best.pt",
                "-d",
                "data/test-id0.xyz",
                "--device",
                "cuda",
                "--datatype",
                "ase",
                "--num_workers",
                "0",
            ),
            run_dir,
        )
        if evaluation.returncode != 0:
            raise AssertionError("`hotpp eval` exited with code %d" % evaluation.returncode)

        output_energy = common.require_file(run_dir / "output_energy.npy", 16)
        output_forces = common.require_file(run_dir / "output_forces.npy", 64)
        target_energy = common.require_file(run_dir / "target_energy.npy", 16)
        target_forces = common.require_file(run_dir / "target_forces.npy", 64)
        n_atoms_path = common.require_file(run_dir / "n_atoms.npy", 8)

        expected_counts = common.test_atom_counts(run_dir)
        n_atoms = common.load_numpy(n_atoms_path)
        if [int(value) for value in n_atoms.tolist()] != expected_counts:
            raise AssertionError(
                "n_atoms.npy %r does not match the tracked test structures %r"
                % (n_atoms.tolist(), expected_counts)
            )
        energy = common.load_numpy(output_energy)
        forces = common.load_numpy(output_forces)
        if int(energy.size) != len(expected_counts):
            raise AssertionError(
                "output_energy.npy has %d entries, expected one per structure (%d)"
                % (int(energy.size), len(expected_counts))
            )
        if int(forces.shape[0]) != sum(expected_counts):
            raise AssertionError(
                "output_forces.npy has %d rows, expected one per atom (%d)"
                % (int(forces.shape[0]), sum(expected_counts))
            )
        common.load_numpy(target_energy)
        common.load_numpy(target_forces)
        report["structures"] = len(expected_counts)
        report["outputs"] = {
            "output_energy.npy": list(energy.shape),
            "output_forces.npy": list(forces.shape),
            "n_atoms.npy": [int(value) for value in n_atoms.tolist()],
        }
        report["checks"] = [
            "environment and CUDA device available",
            "prerequisite `hotpp train` exit code 0 and model/best.pt present",
            "`hotpp eval` exit code 0",
            "output_energy.npy / output_forces.npy / n_atoms.npy exist and parse",
            "prediction array shapes match the tracked three-structure test subset",
            "target_energy.npy / target_forces.npy exist and parse",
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
