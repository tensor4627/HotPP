import glob
import os
from typing import List, Optional

import numpy as np
from ase import Atoms

from .utils import AtomsDataset, register_dataset


_PROPERTY_SPECS = {
    "energy": ("energy.npy", lambda natoms: (1,)),
    "forces": ("force.npy", lambda natoms: (natoms, 3)),
    "virial": ("virial.npy", lambda natoms: (3, 3)),
    "polarizability": ("polarizability.npy", lambda natoms: (3, 3)),
    "magnetic_forces": ("force_mag.npy", lambda natoms: (natoms, 3)),
}


def _path_list(paths):
    if paths is None:
        return []
    if isinstance(paths, (str, os.PathLike)):
        return [os.fspath(paths)]
    return [os.fspath(path) for path in paths]


def expand_path(path_list):
    matches = set()
    for pattern in _path_list(path_list):
        matches.update(glob.glob(pattern))
    return sorted(matches)


def _load_array(set_dir, filename, nframes=None):
    array_path = os.path.join(set_dir, filename)
    if not os.path.isfile(array_path):
        raise FileNotFoundError(f"Required DeePMD file not found: {array_path}")
    array = np.load(array_path)
    if nframes is not None and len(array) != nframes:
        raise ValueError(
            f"Frame count mismatch for {array_path}: "
            f"expected {nframes}, got {len(array)}"
        )
    return array


def _reshape_frame(array, frame_index, shape, property_name, set_dir):
    value = np.asarray(array[frame_index])
    expected_size = int(np.prod(shape))
    if value.size != expected_size:
        raise ValueError(
            f"Invalid shape for {property_name} in {set_dir}, frame {frame_index}: "
            f"expected {shape} ({expected_size} values), got {value.shape}"
        )
    return value.reshape(shape)


def read_dpdata(
    path: str,
    properties: Optional[List[str]] = None,
    spin: bool = False,
    energy_reference: Optional[float] = None,
):
    if properties is None:
        properties = ["energy", "forces"]
    unsupported = sorted(set(properties) - set(_PROPERTY_SPECS))
    if unsupported:
        raise ValueError(f"Unsupported DeePMD properties: {unsupported}")

    with open(os.path.join(path, "type_map.raw")) as type_map_file:
        type_map_list = type_map_file.read().split()
    with open(os.path.join(path, "type.raw")) as type_file:
        type_list = type_file.read().split()
    symbols = [type_map_list[int(type_index)] for type_index in type_list]

    frames = []
    for set_dir in sorted(glob.glob(os.path.join(path, "set.*"))):
        box = _load_array(set_dir, "box.npy")
        coord = _load_array(set_dir, "coord.npy", len(box))
        property_arrays = {
            prop: _load_array(set_dir, _PROPERTY_SPECS[prop][0], len(box))
            for prop in properties
        }
        spin_array = _load_array(set_dir, "spin.npy", len(box)) if spin else None
        real_type_path = os.path.join(set_dir, "real_atom_types.npy")
        real_type_list = (
            _load_array(set_dir, "real_atom_types.npy", len(box))
            if os.path.exists(real_type_path)
            else None
        )

        for frame_index in range(len(box)):
            if real_type_list is None:
                real_symbols = symbols
            else:
                real_symbols = [
                    type_map_list[int(type_index)]
                    for type_index in real_type_list[frame_index]
                ]
            natoms = len(real_symbols)
            atoms = Atoms(
                pbc=True,
                symbols=real_symbols,
                positions=_reshape_frame(
                    coord,
                    frame_index,
                    (natoms, 3),
                    "coordinates",
                    set_dir,
                ),
                cell=_reshape_frame(box, frame_index, (3, 3), "box", set_dir),
            )
            info = {
                prop: _reshape_frame(
                    array,
                    frame_index,
                    _PROPERTY_SPECS[prop][1](natoms),
                    prop,
                    set_dir,
                )
                for prop, array in property_arrays.items()
            }
            if energy_reference is not None and "energy" in info:
                info["energy"] = info["energy"] - natoms * energy_reference
            if spin_array is not None:
                info["spin"] = _reshape_frame(
                    spin_array,
                    frame_index,
                    (natoms, 3),
                    "spin",
                    set_dir,
                )
            atoms.info = info
            frames.append(atoms)
    return frames


@register_dataset("dpmd")
class DeePMDData(AtomsDataset):

    def __init__(
        self,
        datapath=None,
        indices: Optional[List[int]] = None,
        properties: Optional[List[str]] = None,
        spin: bool = False,
        energy_reference: Optional[float] = None,
        ground_energy: Optional[float] = None,
        cutoff: float = 4.0,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(
            indices=indices, cutoff=cutoff, ground_energy=ground_energy
        )
        self.properties = (
            ["energy", "forces"] if properties is None else list(properties)
        )
        self.spin = spin
        self.energy_reference = energy_reference
        frames = []
        for path in expand_path(datapath):
            frames.extend(
                read_dpdata(
                    path,
                    properties=self.properties,
                    spin=self.spin,
                    energy_reference=self.energy_reference,
                )
            )
        self.frames = frames

    def __len__(self):
        if self.indices is None:
            return len(self.frames)
        return len(self.indices)

    def __getitem__(self, idx):
        if self.indices is not None:
            idx = self.indices[idx]
        return self.atoms_to_data(
            self.frames[idx],
            properties=self.properties,
            cutoff=self.cutoff,
            spin=self.spin,
            ground_energy=self.ground_energy,
        )

    def extend(
        self, frames: Optional[List[Atoms]] = None, datapath=None
    ):
        if frames is not None:
            self.frames.extend(frames)
        if datapath is not None:
            loaded_frames = []
            for path in expand_path(datapath):
                loaded_frames.extend(
                    read_dpdata(
                        path,
                        properties=self.properties,
                        spin=self.spin,
                        energy_reference=self.energy_reference,
                    )
                )
            self.frames.extend(loaded_frames)
