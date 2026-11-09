"""Shared helpers for the HotPP AimLab minimal integration cases.

These cases only prove that the declared HotPP computations run in the user's
installed environment: installation and dependencies, the real CLI entrypoint,
the configured CUDA device and the promised output artifacts.

They do not test code correctness, numerical accuracy, convergence or scientific
validity. Those checks belong to the HotPP repository's own release tests/CI.

Every case is a thin wrapper that imports this module, because the three cases
share the same environment probe and the same isolated-work-directory setup.
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

TOOL_ID = "hotpp"
ENTRY_MODULE = "hotpp.entrypoints.main"
# Tracked data resources of this repository. The two files hold complete
# extxyz frames with energy and forces labels (23 atoms, C/H/N/O):
#   example_lr/charged-dimer/data/train-id0.xyz  10 structures
#   example_lr/charged-dimer/data/test-id0.xyz    3 structures
TRAIN_RESOURCE = "example_lr/charged-dimer/data/train-id0.xyz"
TEST_RESOURCE = "example_lr/charged-dimer/data/test-id0.xyz"
REQUIRED_MODULES = ("numpy", "ase", "yaml", "torch", "pytorch_lightning", "hotpp")
MODULE_DISTRIBUTIONS = {"yaml": "PyYAML", "pytorch_lightning": "pytorch-lightning"}
EXIT_CODES = {"passed": 0, "failed": 1, "blocked": 2}


class Blocked(RuntimeError):
    """A capability required by the declared environment is missing."""


def _module_version(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as error:  # noqa: BLE001 - report the real import failure
        raise Blocked("cannot import required module %r: %s" % (name, error))
    version = getattr(module, "__version__", None)
    if version is None:
        try:
            from importlib import metadata

            version = metadata.version(MODULE_DISTRIBUTIONS.get(name, name))
        except Exception:  # noqa: BLE001 - version metadata is informational
            version = "unknown"
    return str(version)


def resolve_repository_root(cli_value: str | None = None) -> Path:
    """Locate the HotPP repository for both supported layouts.

    Repository checkout:  <repo>/aimlab-tools/tests/<case>/run-test.py
    Delivered package:    <package>/hotpp-tests/<case>/run-test.py
                          <package>/hotpp/  (the original repository snapshot)
    """
    if cli_value:
        root = Path(cli_value).expanduser().resolve()
        if (root / "hotpp" / "entrypoints" / "main.py").is_file():
            return root
        raise RuntimeError("--repo-root is not the HotPP repository: " + str(root))
    here = Path(__file__).resolve()
    for parent in here.parents:
        if parent.name == "aimlab-tools":
            return parent.parent
    package_root = here.parents[1]
    candidate = package_root / TOOL_ID
    if (candidate / "hotpp" / "entrypoints" / "main.py").is_file():
        return candidate
    raise RuntimeError(
        "cannot locate the HotPP repository from %s; pass --repo-root <path to a hotpp checkout>"
        % here
    )


def run_capture(args, cwd) -> "subprocess.CompletedProcess[str]":
    printable = " ".join(str(argument) for argument in args)
    print("  $ " + printable, flush=True)
    return subprocess.run(
        [str(argument) for argument in args],
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def run_stream(args, cwd) -> "subprocess.CompletedProcess[str]":
    printable = " ".join(str(argument) for argument in args)
    print("  $ " + printable, flush=True)
    return subprocess.run([str(argument) for argument in args], cwd=str(cwd))


def hotpp_argv(*arguments) -> list[str]:
    """The declared program invocation: `{python} -m hotpp.entrypoints.main ...`."""
    return [sys.executable, "-m", ENTRY_MODULE, *arguments]


def check_environment(require_cuda: bool = True) -> dict:
    """Verify installation, dependencies, GPU availability and CLI entrypoint."""
    if sys.version_info < (3, 8):
        raise Blocked(
            "Python %s is older than the setup.py python_requires >=3.8"
            % sys.version.split()[0]
        )
    report = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "modules": {},
    }
    for name in REQUIRED_MODULES:
        report["modules"][name] = _module_version(name)

    import torch

    device_count = int(torch.cuda.device_count())
    cuda = {
        "available": bool(torch.cuda.is_available()),
        "device_count": device_count,
        "devices": [torch.cuda.get_device_name(index) for index in range(device_count)],
        "torch_cuda_version": getattr(torch.version, "cuda", None),
    }
    report["cuda"] = cuda
    if require_cuda and not cuda["available"]:
        raise Blocked(
            "torch.cuda.is_available() is False. The declared environment is a CUDA "
            "GPU, and the Studio hotpp.eval/hotpp.export adapters fix --device cuda."
        )

    version = run_capture([sys.executable, "-m", ENTRY_MODULE, "-v"], Path.cwd())
    output = (version.stdout or "").strip()
    if version.returncode != 0 or not output:
        raise RuntimeError(
            "`python -m %s -v` exited with code %s: %s"
            % (ENTRY_MODULE, version.returncode, output[-2000:])
        )
    report["entry_version"] = output.splitlines()[-1].strip()
    console_script = shutil.which(TOOL_ID)
    report["console_script"] = console_script or (
        "not found; the declared commands use `{python} -m hotpp.entrypoints.main`, "
        "which argparse maps to the same `hotpp` console script"
    )
    return report


def prepare_run(case_dir, run_name: str, repository_root) -> Path:
    """Create a fresh isolated run directory below the current working directory.

    The directory name is fixed so the promised outputs stay predictable. Any
    previous directory with that name is refused; tracked resources are only
    ever copied, never modified. Preserve prior evidence and select a new root.
    """
    case_dir = Path(case_dir).resolve()
    run_root = Path.cwd().resolve() / run_name
    if run_root.exists():
        raise Blocked("run directory already exists; preserve evidence and select a fresh working directory: " + str(run_root))
    run_root.mkdir(parents=True)
    shutil.copyfile(case_dir / "input.yaml", run_root / "input.yaml")
    data_dir = run_root / "data"
    data_dir.mkdir()
    for copied_name, relative in (
        ("train-id0.xyz", TRAIN_RESOURCE),
        ("test-id0.xyz", TEST_RESOURCE),
    ):
        source = Path(repository_root) / relative
        if not source.is_file():
            raise RuntimeError("missing tracked data resource: " + relative)
        shutil.copyfile(source, data_dir / copied_name)
    print("[prepare] isolated run directory: " + str(run_root), flush=True)
    return run_root


def require_file(path, minimum_bytes: int = 1) -> Path:
    path = Path(path)
    if not path.is_file():
        raise AssertionError("missing expected output: " + str(path))
    size = path.stat().st_size
    if size < minimum_bytes:
        raise AssertionError("output is too small (%d bytes): %s" % (size, path))
    print("[check] %s (%d bytes)" % (path, size), flush=True)
    return path


def load_yaml(path) -> dict:
    import yaml

    with open(str(path), "r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise AssertionError("expected a YAML mapping in " + str(path))
    return value


def load_numpy(path):
    import numpy

    array = numpy.load(str(path), allow_pickle=True)
    if array.size == 0:
        raise AssertionError("expected a non-empty NumPy array in " + str(path))
    return array


def test_atom_counts(run_root) -> list[int]:
    """Atom counts per structure of the tracked test subset (ASE is a hard dependency)."""
    from ase.io import read

    frames = read(str(Path(run_root) / "data" / "test-id0.xyz"), index=":")
    if not frames:
        raise AssertionError("tracked test data has no structures")
    return [len(frame) for frame in frames]


def finish(status: str, report: dict) -> int:
    """Print the machine-readable result line and return the wrapper exit code."""
    payload = {
        "tool": TOOL_ID,
        "declaration": "aimlab-tools",
        "status": status,
        **report,
    }
    print(flush=True)
    print("HOTPP_AIMLAB_TEST_RESULT " + json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
    return EXIT_CODES[status]
