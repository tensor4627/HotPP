# HotPP training experiments

The controlled model is ordinary MiaoNet with one layer, 16 channels, and the
DPA4C-style readout. PME is the primary long-range optimization target. The
original PME mesh policy, order 7 interpolation, charges, dipoles, self terms,
and energy/force/virial training objective are retained.

Run the scripts from the repository root in the tested WSL Python environment
(PyTorch 2.11.0+cu128, CUDA-capable RTX 4090). Set `PYTHONPATH` to the repository.
The local environment wrapper used for the raw results is
`../inference_20260904/run_wsl.sh`; it uses existing sibling-project environments
and sets CPU math-library threads to one. It does not install dependencies.

`input.yaml` and `metadata.yaml` fix the architecture and normalization.
`HOTPP_TRAIN_DATA` may point to the preprocessed GaN dataset directory;
the recorded default is the sibling PyDyn benchmark's `data/` directory.
`prepare_data.py` adds audited cells recovered from the original DeePMD source
without rewriting the source PT datasets. The generated datasets, checkpoints,
compiler caches and process logs remain local artifacts, not repository inputs.
The production CLI additionally needs its normal TensorBoard logger dependency.
The CLI check used experiment-local TensorBoardX 2.6.5; this was installed after
the timing comparisons and is not needed by their disabled loggers.

Useful commands (GPU commands must run serially after an idle check):

```bash
python -m pytest unittests/test_training_acceleration.py -q
python benchmarks/training_fast_20260911/pme_mesh_audit.py
python benchmarks/training_fast_20260911/run_experiment.py --name pme_screen -- \
  python benchmarks/training_fast_20260911/screen.py --method pme --batch 4 \
  --repeat 99 --checkpoint PATH_TO_SAME_PME_CHECKPOINT \
  --modes eager lr_layout lr_compile eager
python benchmarks/training_fast_20260911/run_experiment.py --name pme_fit -- \
  python benchmarks/training_fast_20260911/train_compare.py --label NEW_RUN_NAME \
  --method pme --epochs 5 --mode compile --long-range --optimizer fused --pin
python benchmarks/training_fast_20260911/summarize.py
```

For a baseline use `--mode none --optimizer auto` without `--long-range` or
`--pin`, retaining `--method pme`. For the uncompiled layout use `--mode layout
--long-range --optimizer fused --pin`. Use new labels to preserve prior runs.
For a cold compile comparison set fresh `TORCHINDUCTOR_CACHE_DIR` and
`TRITON_CACHE_DIR` after invoking the local wrapper, which supplies its defaults.

The final production-entry-point check is `cli_smoke_pme_r2/verified.json`:
158 updates, validation at steps 79/158, ordinary MiaoNet checkpoint with 75
keys, and a TensorBoard event file. Run `cli_smoke.py --method pme --label NEW_NAME`
through the idle-gated launcher to repeat it. The first two attempts failed on
missing TensorBoardX/protobuf; the final run used the experiment-local install.

The final PME implementation is in `hotpp/training_pme.py`. The earlier grouped
implementation is retained in `source_snapshots/`; the metric and split
prototypes are `pme_metric_candidate.py` and `pme_split_candidate.py`.
The selected implementation is now used directly by `screen.py` and the CLI.
PME screens r1/r2/r3/r4-r5/r6 respectively record the dense layout, invalid
bias reduction, corrected grouped compile, metric trial, and split compile.
Do not use the fast timing in the invalid r2 row as a valid speedup.

Full-fit records:

| Directory | Route | Budget |
|---|---|---|
| `train_pme_eager5` | Original PME | 790 updates |
| `train_pme_layout5` | Batched PME layout, eager | 790 updates |
| `train_pme_compile5` | Earlier grouped compile | 790 updates |
| `train_pme_split5` | Selected split compile | 790 updates |
| `train_eager50` / `train_compile50` | Short-range matched pair | 7,900 updates each |

The recorded fit configuration contains the model construction inputs. For
long range, `train_compare.py` explicitly selects the recovered-cell PT files
in this directory instead of the original cell-less paths in older manifests.

The screen compares predictions, loss and every trained parameter gradient with
an independent ordinary FP64 model before timing complete optimizer updates.
Inspect `gradient_gate` and per-row `error`; process exit code zero alone does
not establish numerical or performance success. New actual batch shapes are
also timed. `train_compare.py` uses the real Lightning training step, original
warmup, clipping, optimizer, validation and checkpoint ownership.

Every full fit writes its exact configuration, initial-weight and source hashes,
per-epoch training/validation times and RMSE, selected checkpoint, and compiler
counters. The final comparison and limitations are in
[`docs/TRAINING_ACCELERATION_CN.md`](../../docs/TRAINING_ACCELERATION_CN.md).
