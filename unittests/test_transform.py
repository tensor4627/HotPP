import sys
from pathlib import Path

import torch
from ase import Atoms
from ase.io import write

from hotpp.entrypoints import transform
from hotpp.entrypoints.main import parse_args


def _write_ase_traj(path: Path, energy: float = -10.0) -> Path:
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    atoms.info["energy"] = energy
    atoms.info["forces"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    write(path, atoms)
    return path


def test_transform_cli_accepts_ground_energy_and_output(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hotpp",
            "transform",
            "--ground-energy",
            "-4.25",
            "-o",
            "converted.pt",
            "source.traj",
        ],
    )

    args = parse_args()

    assert args.ground_energy == -4.25
    assert args.output == "converted.pt"


def test_transform_cli_ground_energy_and_output_default_to_none(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["hotpp", "transform", "source.traj"])

    args = parse_args()

    assert args.ground_energy is None
    assert args.output is None


def test_transform_uses_explicit_output_and_records_ground_energy(tmp_path):
    source = _write_ase_traj(tmp_path / "source.traj")
    output = tmp_path / "converted.pt"

    transform.main(
        cutoff=2.0,
        datapath=str(source),
        datatype="ase",
        properties=["energy", "forces"],
        ground_energy=-4.0,
        output=str(output),
        batchsize=1,
        num_workers=0,
    )

    assert output.exists()
    _, _, metadata = torch.load(output)
    assert metadata == {"cutoff": 2.0, "n_data": 1, "ground_energy": -4.0}
