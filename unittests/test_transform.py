import sys
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.db import connect
from ase.io import write

from hotpp.data import PtData, get_dataset
from hotpp.entrypoints import transform
from hotpp.entrypoints.main import parse_args


def _write_ase_traj(path: Path, energy: float = -10.0) -> Path:
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    atoms.info["energy"] = energy
    atoms.info["forces"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    write(path, atoms)
    return path


def _write_dpmd_system(root: Path, energy: float = -54543.3127) -> Path:
    root.mkdir(parents=True)
    (root / "type_map.raw").write_text("Fe\n")
    (root / "type.raw").write_text("0\n0\n")
    set_dir = root / "set.000"
    set_dir.mkdir()

    np.save(set_dir / "box.npy", np.tile(np.eye(3) * 10.0, (2, 1, 1)))
    np.save(
        set_dir / "coord.npy",
        np.tile([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]], (2, 1)),
    )
    np.save(set_dir / "energy.npy", np.full((2, 1), energy, dtype=np.float64))
    np.save(set_dir / "force.npy", np.full((2, 6), 1.25))
    np.save(set_dir / "virial.npy", np.full((2, 9), 2.5))
    spin = np.zeros((2, 6))
    spin[:, 2::3] = 2.0
    np.save(set_dir / "spin.npy", spin)
    np.save(set_dir / "force_mag.npy", np.full((2, 6), 3.75))
    return root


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


def test_ase_ground_energy_is_shifted_before_float32_without_mutating_atoms():
    source_energy = -54543.3127
    ground_energy = -27272.625
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    atoms.info["energy"] = source_energy

    dataset = get_dataset(
        cutoff=2.0,
        datatype="ase",
        datapath=[atoms],
        properties=["energy"],
        ground_energy=ground_energy,
    )

    expected = source_energy - len(atoms) * ground_energy
    torch.testing.assert_close(
        dataset[0]["energy_t"], torch.tensor([expected]), rtol=0.0, atol=1e-5
    )
    assert atoms.info["energy"] == source_energy


def test_ase_db_ground_energy_uses_the_same_per_atom_formula(tmp_path):
    database = tmp_path / "atoms.db"
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    with connect(database) as connection:
        connection.write(atoms, data={"energy": -10.0})

    dataset = get_dataset(
        cutoff=2.0,
        datatype="ase-db",
        datapath=str(database),
        properties=["energy"],
        ground_energy=-4.0,
    )

    torch.testing.assert_close(dataset[0]["energy_t"], torch.tensor([-2.0]))


def test_rmd17_ground_energy_uses_the_same_per_atom_formula(tmp_path):
    source = tmp_path / "rmd17.npz"
    np.savez(
        source,
        nuclear_charges=np.array([1, 1]),
        energies=np.array([-10.0]),
        forces=np.zeros((1, 2, 3)),
        coords=np.array([[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]]),
    )

    dataset = get_dataset(
        cutoff=2.0,
        datatype="rmd17",
        datapath=str(source),
        properties=["energy", "forces"],
        ground_energy=-4.0,
    )

    torch.testing.assert_close(dataset[0]["energy_t"], torch.tensor([-2.0]))


def test_dpmd_ground_energy_preserves_other_tensors_and_source_file(tmp_path):
    source_energy = -54543.3127
    ground_energy = -27272.625
    system = _write_dpmd_system(tmp_path / "system", energy=source_energy)
    original_energy = np.load(system / "set.000" / "energy.npy").copy()
    common = {
        "cutoff": 3.0,
        "datatype": "dpmd",
        "datapath": str(system),
        "properties": ["energy", "forces", "virial", "magnetic_forces"],
        "spin": True,
    }
    original = get_dataset(**common)
    shifted = get_dataset(**common, ground_energy=ground_energy)

    expected = source_energy - 2 * ground_energy
    torch.testing.assert_close(
        shifted[0]["energy_t"], torch.tensor([expected]), rtol=0.0, atol=1e-5
    )
    for key in original[0]:
        if key != "energy_t":
            torch.testing.assert_close(shifted[0][key], original[0][key])
    np.testing.assert_array_equal(
        np.load(system / "set.000" / "energy.npy"), original_energy
    )


def test_pt_to_pt_ground_energy_preserves_dtype_and_does_not_mutate_source(
    tmp_path,
):
    source = tmp_path / "source.pt"
    output = tmp_path / "shifted.pt"
    collect_data = {
        "energy_t": torch.tensor([-10.0], dtype=torch.float64),
        "n_atoms": torch.tensor([2], dtype=torch.long),
    }
    collated_number = {
        "energy_t": torch.tensor([0, 1], dtype=torch.long),
        "n_atoms": torch.tensor([0, 1], dtype=torch.long),
    }
    torch.save(
        (collect_data, collated_number, {"cutoff": 2.0, "n_data": 1}), source
    )
    source_dataset = PtData(str(source))
    source_energy = source_dataset.collect_data["energy_t"].clone()

    transform.main(
        cutoff=2.0,
        datapath=str(source),
        datatype="pt",
        properties=["energy"],
        ground_energy=-4.0,
        output=str(output),
        batchsize=1,
        num_workers=0,
    )

    shifted_dataset = PtData(str(output))
    assert shifted_dataset[0]["energy_t"].dtype == torch.float64
    torch.testing.assert_close(
        shifted_dataset[0]["energy_t"], torch.tensor([-2.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        source_dataset.collect_data["energy_t"], source_energy
    )


def test_transform_without_ground_energy_preserves_tensors_and_default_output(
    tmp_path,
):
    system = _write_dpmd_system(tmp_path / "system", energy=-10.0)
    properties = ["energy", "forces", "virial", "magnetic_forces"]
    original = get_dataset(
        cutoff=3.0,
        datatype="dpmd",
        datapath=str(system),
        properties=properties,
        spin=True,
    )
    expected_output = Path(f"{system}-{'-'.join(properties)}-3.0.pt")

    transform.main(
        cutoff=3.0,
        datapath=str(system),
        datatype="dpmd",
        properties=properties,
        spin=True,
        batchsize=1,
        num_workers=0,
    )

    assert expected_output.exists()
    converted = PtData(str(expected_output))
    for key in original[0]:
        torch.testing.assert_close(converted[0][key], original[0][key])
    assert converted.meta_data["ground_energy"] is None


def test_pt_metadata_does_not_trigger_an_implicit_second_shift(tmp_path):
    source = tmp_path / "already-shifted.pt"
    output = tmp_path / "copied.pt"
    torch.save(
        (
            {
                "energy_t": torch.tensor([-2.0]),
                "n_atoms": torch.tensor([2]),
            },
            {
                "energy_t": torch.tensor([0, 1]),
                "n_atoms": torch.tensor([0, 1]),
            },
            {"cutoff": 2.0, "n_data": 1, "ground_energy": -4.0},
        ),
        source,
    )

    transform.main(
        cutoff=2.0,
        datapath=str(source),
        datatype="pt",
        properties=["energy"],
        output=str(output),
        batchsize=1,
        num_workers=0,
    )

    copied = PtData(str(output))
    torch.testing.assert_close(copied[0]["energy_t"], torch.tensor([-2.0]))
    assert copied.meta_data["ground_energy"] is None
