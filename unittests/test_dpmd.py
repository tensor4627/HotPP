from pathlib import Path

import numpy as np
import pytest

from hotpp.data.dpmd import DeePMDData, expand_path, read_dpdata
from hotpp.data.parser import DeePMDParser


def _write_dpmd_system(
    root,
    set_markers=(("set.000", 0.0),),
    nframes=2,
    natoms=2,
    include_spin=False,
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "type_map.raw").write_text("Fe\n")
    (root / "type.raw").write_text("0\n" * natoms)

    box = np.tile(np.eye(3) * 10.0, (nframes, 1, 1)).reshape(nframes, 9)
    base_coord = np.zeros((natoms, 3))
    base_coord[:, 0] = np.arange(natoms) * 2.0
    coord = np.tile(base_coord.reshape(1, -1), (nframes, 1))

    for set_name, marker in set_markers:
        set_dir = root / set_name
        set_dir.mkdir()
        np.save(set_dir / "box.npy", box)
        np.save(set_dir / "coord.npy", coord)
        np.save(set_dir / "energy.npy", np.full((nframes, 1), marker))
        np.save(set_dir / "force.npy", np.full((nframes, natoms * 3), marker + 1.0))
        np.save(set_dir / "virial.npy", np.full((nframes, 9), marker + 2.0))
        np.save(
            set_dir / "polarizability.npy",
            np.full((nframes, 9), marker + 3.0),
        )
        if include_spin:
            spin = np.zeros((nframes, natoms, 3))
            spin[..., 2] = 2.0
            np.save(set_dir / "spin.npy", spin.reshape(nframes, -1))
            np.save(
                set_dir / "force_mag.npy",
                np.full((nframes, natoms * 3), marker + 4.0),
            )
    return root


def test_expand_path_accepts_string_and_sorts_matches(tmp_path):
    second = _write_dpmd_system(tmp_path / "system.010")
    first = _write_dpmd_system(tmp_path / "system.002")
    assert expand_path(str(tmp_path / "system.*")) == [str(first), str(second)]


def test_read_dpdata_maps_standard_file_names_and_sorts_sets(tmp_path):
    system = _write_dpmd_system(
        tmp_path / "system",
        set_markers=(("set.010", 10.0), ("set.002", 2.0)),
    )
    frames = read_dpdata(
        str(system),
        properties=["energy", "forces", "virial", "polarizability"],
    )

    assert [float(frame.info["energy"][0]) for frame in frames] == [
        2.0,
        2.0,
        10.0,
        10.0,
    ]
    assert frames[0].info["forces"].shape == (2, 3)
    assert frames[0].info["virial"].shape == (3, 3)
    assert frames[0].info["polarizability"].shape == (3, 3)


def test_deepmd_data_accepts_a_string_datapath(tmp_path):
    system = _write_dpmd_system(tmp_path / "system")
    dataset = DeePMDData(
        datapath=str(system),
        properties=["energy", "forces", "virial"],
        cutoff=3.0,
    )
    assert len(dataset) == 2


def test_spin_and_magnetic_force_are_exposed_to_hotpp(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=True)
    dataset = DeePMDData(
        datapath=system,
        properties=["energy", "forces", "virial", "magnetic_forces"],
        spin=True,
        cutoff=3.0,
    )

    data = dataset[0]
    assert data["spin"].shape == (2, 3)
    assert data["magnetic_forces_t"].shape == (2, 3)
    np.testing.assert_allclose(data["spin"].numpy()[:, 2], 2.0)
    np.testing.assert_allclose(data["magnetic_forces_t"].numpy(), 4.0)


def test_spin_input_is_loaded_without_being_a_target_property(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=True)
    frames = read_dpdata(system, properties=["energy"], spin=True)
    assert frames[0].info["spin"].shape == (2, 3)
    assert "magnetic_forces" not in frames[0].info


def test_missing_spin_file_names_the_required_file(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=False)
    with pytest.raises(FileNotFoundError, match=r"spin\.npy"):
        read_dpdata(system, properties=["energy"], spin=True)


def test_missing_magnetic_force_file_names_the_required_file(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=False)
    with pytest.raises(FileNotFoundError, match=r"force_mag\.npy"):
        read_dpdata(system, properties=["magnetic_forces"])


def test_unsupported_property_is_rejected_before_loading_sets(tmp_path):
    system = _write_dpmd_system(tmp_path / "system")
    with pytest.raises(ValueError, match=r"Unsupported DeePMD properties.*stress"):
        read_dpdata(system, properties=["stress"])


def test_frame_count_mismatch_identifies_the_bad_file(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=True)
    np.save(system / "set.000" / "force_mag.npy", np.zeros((1, 6)))
    with pytest.raises(ValueError, match=r"force_mag\.npy.*expected 2, got 1"):
        read_dpdata(system, properties=["magnetic_forces"])


def _parser_config(root, **data_overrides):
    data = {"type": "dpmd", "path": str(root)}
    data.update(data_overrides)
    return {
        "cutoff": 3.0,
        "Data": data,
        "Model": {"Spin": True},
        "Train": {"targetProp": ["energy", "magnetic_forces"]},
    }


def test_extend_appends_frames_loaded_from_datapath(tmp_path):
    first = _write_dpmd_system(tmp_path / "first", include_spin=True)
    second = _write_dpmd_system(tmp_path / "second", include_spin=True)
    dataset = DeePMDData(
        datapath=first,
        properties=["energy", "magnetic_forces"],
        spin=True,
        cutoff=3.0,
    )

    dataset.extend(datapath=str(second))
    assert len(dataset) == 4
    assert dataset[2]["spin"].shape == (2, 3)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("one", ["one"]), (["one", "two"], ["one", "two"])],
)
def test_deepmd_parser_accepts_string_or_list_name(tmp_path, name, expected):
    parser = DeePMDParser(_parser_config(tmp_path, name=name))
    assert parser.get_datapath() == [str(tmp_path / item) for item in expected]


def test_deepmd_parser_shifts_energy_by_per_atom_reference(tmp_path):
    system = _write_dpmd_system(
        tmp_path / "system",
        set_markers=(("set.000", -10.0),),
        natoms=2,
        include_spin=True,
    )
    parser = DeePMDParser(
        _parser_config(
            tmp_path,
            name=system.name,
            energyReference=-4.0,
        )
    )

    dataset = parser.get_dataset()

    # E' = E - N_atoms * E_ref = -10 - 2 * (-4) = -2 eV。
    np.testing.assert_allclose(dataset[0]["energy_t"].numpy(), [-2.0])
    # reader 的平移不能修改原始 DeePMD 文件。
    np.testing.assert_allclose(
        np.load(system / "set.000" / "energy.npy"),
        np.full((2, 1), -10.0),
    )


def test_deepmd_parser_can_start_empty_for_train_test_sets(tmp_path):
    train = _write_dpmd_system(tmp_path / "train", include_spin=True)
    test = _write_dpmd_system(tmp_path / "test", include_spin=True)
    parser = DeePMDParser(
        _parser_config(tmp_path, trainSet=[train.name], testSet=[test.name])
    )

    dataset = parser.get_dataset()
    train_dataset, test_dataset = parser.split_by_set(dataset)

    assert len(train_dataset) == 2
    assert len(test_dataset) == 2
    assert train_dataset.indices == [0, 1]
    assert test_dataset.indices == [2, 3]


def test_deepmd_parser_allows_an_explicitly_empty_train_set(tmp_path):
    test = _write_dpmd_system(tmp_path / "test", include_spin=True)
    parser = DeePMDParser(
        _parser_config(tmp_path, trainSet=[], testSet=[test.name])
    )
    train_dataset, test_dataset = parser.split_by_set(parser.get_dataset())
    assert len(train_dataset) == 0
    assert len(test_dataset) == 2


FE_DEEPSPIN_LCAO_FE32 = (
    Path(__file__).resolve().parents[1]
    / "test"
    / "spin"
    / "Fe-DeepSpin"
    / "lcao-datasets"
    / "Fe32"
)


@pytest.mark.skipif(
    not FE_DEEPSPIN_LCAO_FE32.exists(),
    reason="local Fe DeePSPIN dataset is not installed",
)
def test_real_fe_deepspin_frame_can_be_loaded():
    dataset = DeePMDData(
        datapath=FE_DEEPSPIN_LCAO_FE32,
        properties=["energy", "forces", "virial", "magnetic_forces"],
        spin=True,
        cutoff=5.0,
    )

    assert len(dataset) == 99
    data = dataset[0]
    assert data["atomic_number"].shape == (32,)
    assert data["spin"].shape == (32, 3)
    assert data["forces_t"].shape == (32, 3)
    assert data["magnetic_forces_t"].shape == (32, 3)
    assert data["virial_t"].shape == (1, 3, 3)
    assert np.isfinite(data["spin"].numpy()).all()
    assert np.isfinite(data["magnetic_forces_t"].numpy()).all()
