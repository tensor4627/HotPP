#!/usr/bin/env python3
"""Bounded real ASE/LAMMPS consumption of one trusted HotPP TorchScript file.

No installation, model conversion, backend fallback or source edits. The
parent validates paths/hash before scientific imports and owns one POSIX
process group. Run from a selected Linux/WSL target; --help is stdlib-only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


class Blocked(RuntimeError):
    pass


def bounded_integer(minimum, maximum):
    def convert(text):
        value = int(text)
        if not minimum <= value <= maximum:
            raise argparse.ArgumentTypeError("expected %d..%d" % (minimum, maximum))
        return value
    return convert


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--consumer", required=True, choices=("ase", "lammps"))
    result.add_argument("--model", required=True)
    result.add_argument("--model-sha256", required=True)
    result.add_argument("--structure")
    result.add_argument("--precision", required=True, choices=("float32", "float64"))
    result.add_argument("--device", required=True, choices=("cpu", "cuda"))
    result.add_argument("--steps", type=bounded_integer(1, 5), default=2, metavar="1..5")
    result.add_argument("--timeout", type=bounded_integer(1, 300), default=90, metavar="1..300")
    result.add_argument("--lammps")
    result.add_argument("--lammps-sha256")
    result.add_argument("--out", required=True)
    result.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return result


def sha256(file):
    value = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def identity(root):
    call = subprocess.run(["git", "-c", "safe.directory=" + str(root), "-C", str(root),
                           "rev-parse", "HEAD"], text=True, capture_output=True, timeout=10,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if call.returncode:
        raise Blocked("cannot identify selected HotPP checkout: " + call.stderr.strip())
    state = subprocess.run(["git", "-c", "safe.directory=" + str(root), "-C", str(root),
                            "status", "--porcelain=v1", "--untracked-files=no"],
                           text=True, capture_output=True, timeout=10,
                           env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if state.returncode or state.stdout.strip():
        raise Blocked("selected HotPP checkout has tracked changes or cannot be checked")
    return {"root": str(root), "commit": call.stdout.strip()}


def require_native_device(log, selected):
    actual = "cuda" if "The simulations are performed on the GPU" in log else "cpu"
    if actual != selected:
        raise ValueError("native loader chose %s while %s was explicitly selected; no fallback" %
                         (actual, selected))
    return actual


def cleanup_owned_group(process):
    cleanup = []
    # Keep leader unreaped through TERM grace. An exited leader must not let a
    # surviving native grandchild escape KILL or permit pid/pgid reuse.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
            cleanup.append({"signal": sig.name, "result": "sent"})
        except ProcessLookupError:
            cleanup.append({"signal": sig.name, "result": "group_absent"})
        except OSError as error:
            cleanup.append({"signal": sig.name, "result": "uncertain", "error": str(error)})
        if sig == signal.SIGTERM:
            time.sleep(0.5)
    try:
        process.wait(timeout=5)
        cleanup.append({"worker_reaped": True})
    except subprocess.TimeoutExpired:
        cleanup.append({"worker_reaped": False, "result": "uncertain"})
    return cleanup


def finish(status, report, out=None):
    report = {"tool": "hotpp", "scope": "real_md_consumer", "status": status, **report}
    if out is not None:
        (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("HOTPP_AIMLAB_TEST_RESULT " + json.dumps(report, sort_keys=True), flush=True)
    return {"passed": 0, "failed": 1, "blocked": 2}[status]


def validate(args):
    root = Path(__file__).resolve().parents[3]
    model = Path(args.model).expanduser().resolve()
    structure = (Path(args.structure).expanduser().resolve() if args.structure else
                 root / "example_lr/charged-dimer/data/test-id0.xyz")
    if not model.is_file() or not structure.is_file():
        raise Blocked("model and matching structure must already exist")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.model_sha256):
        raise ValueError("--model-sha256 must be an explicit 64-digit SHA256")
    actual = sha256(model)
    if actual != args.model_sha256.lower():
        raise ValueError("selected model SHA256 mismatch")
    if args.consumer == "lammps" and (not args.lammps or not Path(args.lammps).is_file()):
        raise Blocked("select an existing LAMMPS executable containing pair_style miao")
    if args.consumer == "lammps":
        if not args.lammps_sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", args.lammps_sha256):
            raise Blocked("LAMMPS needs the explicitly registered executable SHA256")
        if sha256(args.lammps) != args.lammps_sha256.lower():
            raise ValueError("selected LAMMPS executable SHA256 mismatch")
    out = Path(args.out).expanduser().resolve()
    if out == root or root in out.parents:
        raise ValueError("--out must be outside the source checkout")
    return root, model, structure, out, actual


def execute(args, root, model, structure, out, actual):
    import numpy as np
    import torch
    import ase
    from ase.io import read, write

    if args.device == "cuda" and not torch.cuda.is_available():
        raise Blocked("selected CUDA device unavailable; no CPU fallback")
    module = torch.jit.load(str(model), map_location=args.device).eval()
    parameters = list(module.parameters())
    expected = getattr(torch, args.precision)
    if not parameters or any(value.dtype != expected for value in parameters if value.is_floating_point()):
        raise ValueError("archive floating parameter dtype differs from explicit --precision")
    cutoff = float(module.cutoff.detach().cpu())
    atoms = read(str(structure), index=0)
    if len(atoms) == 0 or not np.isfinite(atoms.positions).all() or atoms.get_volume() <= 0:
        raise ValueError("expected a finite nonempty structure and positive cell volume")
    observations = []
    report = {"consumer": args.consumer, "model_sha256": actual,
              "structure_sha256": sha256(structure), "precision": args.precision,
              "device": args.device, "steps": args.steps, "cutoff": cutoff,
              "source": identity(root), "python": sys.version.split()[0],
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "ase": ase.__version__}
    if args.consumer == "ase":
        from ase import units
        from ase.md.verlet import VelocityVerlet

        filename = root / "interface/ase/hotase.py"
        spec = importlib.util.spec_from_file_location("hotpp_delivered_ase_interface", filename)
        interface = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(interface)
        # double=True is allowed only after proving the archive is already FP64.
        atoms.calc = interface.MiaoCalculator(model_file=str(model), device=args.device,
                                              double=args.precision == "float64")
        atoms.set_velocities(np.zeros((len(atoms), 3)))
        dynamics = VelocityVerlet(atoms, timestep=0.001 * units.fs)

        def sample():
            energy = float(atoms.get_potential_energy())
            forces = np.asarray(atoms.get_forces())
            if not math.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                raise ValueError("real calculator returned invalid E/F")
            if not np.isfinite(atoms.positions).all():
                raise ValueError("nonfinite MD coordinates")
            observations.append({"step": dynamics.nsteps, "energy_eV": energy,
                                 "force_shape": list(forces.shape), "max_abs_force": float(np.abs(forces).max())})
            write(str(out / "trajectory.extxyz"), atoms, append=True, format="extxyz")

        sample()
        for _ in range(args.steps):
            dynamics.run(1)
            sample()
        if dynamics.nsteps != args.steps:
            raise ValueError("ASE did not complete requested steps")
        report["interface_sha256"] = sha256(filename)
    else:
        binary = Path(args.lammps).resolve()
        binary_hash = sha256(binary)
        if binary_hash != args.lammps_sha256.lower():
            raise ValueError("selected LAMMPS executable changed before execution")
        symbols = ["C", "N", "O", "H"]
        if set(atoms.get_chemical_symbols()) - set(symbols):
            raise ValueError("LAMMPS fixture requires export symbols C N O H")
        atoms.wrap()
        write(str(out / "input.data"), atoms, format="lammps-data", atom_style="atomic",
              specorder=symbols, masses=True)
        # Copy exact selected bytes into owned run dir; no conversion after hash.
        (out / "model.pt").write_bytes(model.read_bytes())
        precision = "float" if args.precision == "float32" else "double"
        commands = ["units metal", "boundary p p p", "atom_style atomic", "read_data input.data",
                    "neighbor 1.0 bin", "neigh_modify every 1 delay 0 check yes",
                    "pair_style miao model.pt %s %s" % (cutoff, precision), "pair_coeff * *",
                    "velocity all set 0 0 0", "fix integration all nve", "timestep 0.000001",
                    "thermo 1", "thermo_style custom step pe ke etotal temp vol",
                    "run %d" % args.steps,
                    "write_dump all custom final.dump id type x y z fx fy fz modify sort id"]
        (out / "in.lammps").write_text("\n".join(commands) + "\n", encoding="utf-8")
        # This direct single-process binary remains in the parent's owned group.
        with (out / "lammps.log").open("w", encoding="utf-8") as stream:
            call = subprocess.run([str(binary), "-in", "in.lammps", "-log", "none"],
                                  cwd=out, stdout=stream, stderr=subprocess.STDOUT)
        log = (out / "lammps.log").read_text(encoding="utf-8", errors="replace")
        if call.returncode:
            raise ValueError("real LAMMPS exited %d" % call.returncode)
        report["native_device"] = require_native_device(log, args.device)
        rows = []
        for line in log.splitlines():
            fields = line.split()
            if len(fields) == 6 and re.fullmatch(r"\d+", fields[0]):
                try:
                    row = [float(value) for value in fields]
                except ValueError:
                    continue
                if not all(math.isfinite(value) for value in row):
                    raise ValueError("nonfinite native thermo output")
                rows.append(row)
        if not rows or int(rows[-1][0]) != args.steps:
            raise ValueError("native thermo did not reach requested final step")
        dump = (out / "final.dump").read_text(encoding="utf-8").splitlines()
        header = next(i for i, line in enumerate(dump) if line.startswith("ITEM: ATOMS"))
        data = np.asarray([[float(value) for value in line.split()] for line in dump[header + 1:] if line.strip()])
        if data.shape != (len(atoms), 8) or not np.isfinite(data).all():
            raise ValueError("native final dump has invalid atom/force output")
        observations = [{"step": int(row[0]), "thermo": row[1:]} for row in rows]
        if sha256(binary) != binary_hash:
            raise ValueError("selected LAMMPS executable changed during execution")
        report["lammps_executable_sha256"] = binary_hash
    (out / "observations.json").write_text(json.dumps(observations, indent=2) + "\n", encoding="utf-8")
    if sha256(model) != actual:
        raise ValueError("source artifact changed during execution")
    if identity(root) != report["source"]:
        raise ValueError("selected HotPP source changed during execution")
    return report


def main():
    args = parser().parse_args()
    out = None
    try:
        root, model, structure, output, actual = validate(args)
        if args.worker:
            out = output
            return finish("passed", execute(args, root, model, structure, out, actual), out)
        if output.exists():
            raise ValueError("--out already exists; no overwrite")
        if os.name != "posix":
            raise Blocked("bounded joint MD execution requires Linux/WSL POSIX process groups")
        output.mkdir(parents=True)
        out = output
        with (out / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                result = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                cleanup = cleanup_owned_group(process)
                return finish("failed", {"error": "joint consumer exceeded %d seconds" % args.timeout,
                                         "cleanup": cleanup,
                                         "cleanup_status": "uncertain" if any(x.get("result") == "uncertain" for x in cleanup) else "group_killed_or_absent"}, out)
        receipt = out / "receipt.json"
        if not receipt.is_file():
            raise ValueError("consumer exited %d without a receipt" % result)
        observed = json.loads(receipt.read_text(encoding="utf-8"))
        expected_exit = {"passed": 0, "failed": 1, "blocked": 2}.get(observed.get("status"))
        if result != expected_exit:
            raise ValueError("consumer receipt and real exit disagree")
        print("HOTPP_AIMLAB_TEST_RESULT " + json.dumps(observed, sort_keys=True))
        return result
    except (Blocked, ModuleNotFoundError) as error:
        return finish("blocked", {"error": str(error)}, out)
    except Exception as error:
        return finish("failed", {"error": type(error).__name__ + ": " + str(error)}, out)


if __name__ == "__main__":
    sys.exit(main())
