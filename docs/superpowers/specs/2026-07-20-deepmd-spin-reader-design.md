# DeePMD Spin Reader Design

## Goal

Extend HotPP's DeePMD reader so the published Fe DeePSPIN datasets can be
consumed in place, without rewriting them as ASE trajectories. The first
training target is a close reproduction of the paper's energy, atomic-force,
virial, and magnetic-force accuracy.

## Chosen approach

Add a small property-to-file mapping inside the existing DeePMD reader. This
keeps one dataset implementation for ordinary and spin-labelled DeePMD data
and preserves the existing `Data.type: dpmd` configuration surface.

Rejected alternatives:

- Converting all frames to ASE trajectories duplicates the data and adds a
  conversion artifact to the reproduction workflow.
- Adding a separate `DeepSpinData` class would duplicate most of
  `DeePMDData` and create two subtly different DeePMD code paths.

## Data contract

The reader accepts HotPP property names while loading the corresponding
DeePMD files:

| HotPP field | DeePMD file | Per-frame shape |
| --- | --- | --- |
| `energy` | `energy.npy` | `(1,)` |
| `forces` | `force.npy` | `(natoms, 3)` |
| `virial` | `virial.npy` | `(3, 3)` |
| `polarizability` | `polarizability.npy` | `(3, 3)` |
| `magnetic_forces` | `force_mag.npy` | `(natoms, 3)` |
| spin input | `spin.npy` | `(natoms, 3)` |

`spin.npy` is loaded when `spin=True`, independently of the supervised target
properties. `force_mag.npy` is exposed as `atoms.info["magnetic_forces"]`.
The reader does not synthesize `spin_torques`: HotPP's `spin_torques` is the
derivative with respect to spin direction, while DeePMD `force_mag` is the
derivative with respect to the full spin vector.

All sets and expanded input paths are sorted to make frame order and
index-based splits reproducible.

## Validation and errors

For every `set.*` directory, the reader validates that:

- required files exist;
- every loaded array has the same number of frames as `box.npy`;
- coordinates, vector labels, and spin labels contain the expected number of
  values for the frame's atom count;
- tensor labels contain nine values per frame.

Errors identify the property, file, and set that violated the contract. A
requested but unsupported property raises `ValueError` instead of silently
creating zero-weight targets.

## Parser and extension fixes

The same change fixes three existing defects that block normal DeePMD usage:

1. `DeePMDParser.get_datapath()` references an undefined local variable
   `name` when `Data.name` is present.
2. A configuration using only `trainSet` and `testSet` cannot construct the
   initially empty dataset because `get_datapath()` currently raises.
3. `DeePMDData.extend(datapath=...)` loads frames into a local list but never
   appends them to `self.frames`.

`DeePMDData.datapath` and `Data.name` will accept either a string or a list.
When `Data.name` is absent,
`get_datapath()` returns an empty list so `split_by_set()` can populate the
dataset. Split indices are computed from lengths before and after each append,
without indexing `train_idx[-1]`. An explicitly empty train or test list
therefore produces a zero-length subset rather than an indexing exception.

## Compatibility

Existing ordinary DeePMD datasets retain their current HotPP-facing property
names. No raw dataset file is modified. Existing support for
`real_atom_types.npy` is preserved but not broadened in this change.

## Tests

Unit tests will create tiny temporary DeePMD systems and cover:

1. ordinary energy/force/virial loading;
2. `spin.npy` input and `force_mag.npy -> magnetic_forces` mapping;
3. expected tensor shapes returned by `DeePMDData.__getitem__`;
4. deterministic `set.*` ordering;
5. informative errors for missing files, unsupported properties, and frame
   count mismatches;
6. `extend(datapath=...)` actually appending frames;
7. parser support for string/list `Data.name` and train/test-only configs;
8. a smoke read of one published Fe DeePSPIN frame when the local test data is
   available.

## Out of scope

- Transforming `force_mag` into direction-only spin torque.
- Choosing the final paper-reproduction train/validation/test split or model
  hyperparameters.
- Rewriting the source datasets.
- Generalizing `real_atom_types.npy` handling for padded, mixed-composition
  spin systems.
