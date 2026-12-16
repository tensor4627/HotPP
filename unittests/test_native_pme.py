"""Native PME and center-element tables, with independent CPU FP64 oracles."""
import copy
import os

import pytest
import torch
from ase import Atoms

from hotpp.entrypoints.train import get_model
from hotpp.inference import PreparedInference
from hotpp.native_cuda import NativeInference
from hotpp.native_cuda._binding import Weights
from hotpp.native_cuda.archive import export_weights
from hotpp.utils import EnvPara
from unittests.test_inference import batch, configuration, environment, fresh
from unittests.test_native_cuda import _PROPS, _check, _device, _oracle

_GPU = pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")


def _model(width=32, layers=3, targets=("charge", "dipole"), typed=False, grid=(20, 21, 23)):
    cfg = configuration(layers=layers)
    cfg["Model"].update(nEmbedding=width, nHidden=width, longRange={
        "method": "pme" if targets else "", "targetProp": list(targets)})
    cfg["Model"]["RadialLayer"]["nHidden"] = [width, width]
    EnvPara.ELEMENT_MODE = "node_i" if typed else "none"
    model = get_model(cfg, [7, 31], .5, [-2., -3.], 3., 4.)
    model.register_buffer("cutoff", torch.tensor(5.))
    model.register_buffer("all_elements", torch.tensor([7, 31]))
    model = model.float().eval().requires_grad_(False)
    main = model.models["main"]
    if targets:
        main.lr_model.explicit_grid_size = grid
        for name in ("charge", "dipole_pme"):
            if name in main.target_way:
                last = main.readout_layer.layer_dict[name].layer2
                (last.weights if typed else last.linear.weight).mul_(5.)
    return model


def _frame(step=0, side=8., n=7):
    positions = [[.1, .2, -.4], [1.7, .3, .2], [.1, 2., .4], [.8, .2, 2.4],
                 [4.8, .4, .2], [2.8, 3.6, 1.3], [2., 1.2, 2.2]]
    a = Atoms(numbers=[7, 31, 31, 7, 7, 31, 7][:n], positions=positions[:n],
              cell=[[side, .2, 0], [.4, 7.8, 0], [.2, -.3, 8.1]], pbc=True)
    a.positions[0] += [.09*step, -.03*step, 0.]
    if step:
        a = a[::-1]
    data = batch(a)
    data["cell"] = torch.tensor(a.cell.array[None], dtype=torch.float64)
    if step:
        data["scaling"][0, 0, 1] = .017
        for key in ("idx_i", "idx_j", "offset"):
            data[key] = data[key].flip(0)
    return data


@pytest.mark.parametrize("typed,targets", [(False, ("charge",)), (True, ()), (True, ("dipole",))])
def test_extended_weights_preserve_model_and_refuse_lossy_archive(typed, targets, tmp_path):
    m = _model(typed=typed, targets=targets)
    snapshot = {k: v.clone() for k, v in m.state_dict().items()}
    weights = Weights(m, False)
    assert bool(weights.extra.types) == typed
    assert bool(weights.pme) == bool(targets)
    with pytest.raises(ValueError, match="v1"):
        export_weights(weights, tmp_path / "invalid.hpn")
    assert not list(tmp_path.iterdir())
    assert m.state_dict().keys() == snapshot.keys()
    for key, value in snapshot.items():
        torch.testing.assert_close(m.state_dict()[key], value, rtol=0, atol=0)


def test_solver_contract_and_invalid_geometry():
    model = _model(grid=None)
    pme = Weights(model, False).pme
    with pytest.raises(ValueError, match="nonsingular"):
        pme.mesh(torch.zeros(1, 3, 3), None)
    with pytest.raises(ValueError, match="finite"):
        pme.mesh(torch.full((1, 3, 3), float("nan")), None)
    pme.kwargs["explicit_grid_size"] = (8, 9, 2**32+8)
    with pytest.raises(ValueError, match="indexing limit"):
        pme.mesh(torch.eye(3)[None], None)
    model.models["main"].lr_model.interpolation_order = 5
    with pytest.raises(ValueError, match="seventh-order"):
        Weights(model, False)
    with pytest.raises(ValueError, match="inline"):
        Weights(_model(typed=True), False, radial_table=False)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_mesh_rounding_near_npt_boundaries(dtype):
    from hotpp.model.pme import compute_mesh_size

    pme = Weights(_model(grid=None), False).pme
    for strategy in ("smooth", "ceil", "power2"):
        pme.kwargs["strategy"] = strategy
        for k in (8, 59, 64, 125, 270, 512):
            for eps in (-1e-5, -1e-8, -1e-15, 0., 1e-15, 1e-8, 1e-5):
                a = pme.spacing * (k - 1) * (1 + eps) / 2
                cell = torch.tensor([[[a, 0, 0], [.1, a, -.07], [0, .34, 1.03*a]]], dtype=dtype)
                scaling = torch.eye(3, dtype=torch.float32)[None]
                scaling[0, 1, 2] = -.018
                expected = compute_mesh_size((cell @ scaling.to(dtype))[0], pme.spacing, **pme.kwargs)
                assert pme.mesh(cell, scaling) == tuple(expected.tolist())


def test_sparse_only_grid_indexing_guard():
    pme = Weights(_model(grid=None), False).pme
    cell = torch.eye(3, dtype=torch.float64)[None] * (1438.75 * pme.spacing / 2)
    assert pme.mesh(cell, None) == (1440,)*3
    with pytest.raises(ValueError, match="indexing limit"):
        pme.mesh(2*cell, None)
    pme.kwargs["explicit_grid_size"] = (1440,)*3
    with pytest.raises(ValueError, match="dense CUDA indexing limit"):
        pme.mesh(cell, None)


@_GPU
def test_large_sparse_grid_is_sized_before_allocation():
    # The padded dense real grid would exceed the signed indexing limit.
    # A one-byte cap must fail at the planner, before any grid allocation.
    model = _model(width=64, layers=5, grid=None)
    model.models["main"].lr_model.grid_space.fill_(.25)
    frame = _frame()
    frame["cell"] = torch.eye(3, dtype=torch.float64)[None] * 179.85
    rt = NativeInference(model.cuda(), properties=_PROPS, compensated=True, workspace_limit_bytes=1)
    with pytest.raises(RuntimeError, match="needs at least .*available budget 1 bytes"):
        rt(_device(frame))
    assert rt.workspace_bytes == 0 and rt.captures == 0 and rt.pme_info is None


@_GPU
@pytest.mark.parametrize("width,layers,targets,typed,table", [
    (32, 2, ("charge",), False, False),
    (64, 5, ("dipole",), False, "inline"),
    (32, 5, ("charge", "dipole"), False, "inline"),
    (64, 3, ("charge", "dipole"), False, False),
    (32, 5, (), True, "inline"),
    (32, 2, ("charge",), True, "inline"),
    (64, 5, ("charge", "dipole"), True, "inline"),
])
def test_moving_multipoles_and_element_tables(width, layers, targets, typed, table):
    model = _model(width, layers, targets, typed)
    oracle = copy.deepcopy(model).double()
    rt = PreparedInference(model.cuda(), properties=_PROPS, backend="native_cuda",
                           radial_table=table, compensated=bool(table))
    for step in (0, 1, 2, 0):
        data = _frame(step)
        result = rt(_device(data))
        _check(result, _oracle(oracle, data), data)
    assert rt.captures == 1
    assert rt.native.mesh_shape == ((20, 21, 23) if targets else None)
    other = rt.fresh_native()
    assert other.native._weights is rt.native._weights
    assert other.native.workspace_bytes == 0
    _check(other(_device(data)), _oracle(oracle, data), data)


@_GPU
@pytest.mark.parametrize("props", [("energy",), ("forces",), ("stress",), ("virial",), _PROPS])
def test_pme_property_subsets_and_partial_tiles(props):
    model = _model(32, 3)
    oracle = copy.deepcopy(model).double()
    rt = NativeInference(model.cuda(), properties=props, compensated=True)
    for n in (1, 3, 4, 7):
        data = _frame(n=n)
        ref = _oracle(oracle, data)
        _check(rt(_device(data)), {k: ref[k] for k in props}, data)


@_GPU
def test_pme_live_cell_across_mesh_changes():
    model = _model(grid=None)
    oracle = copy.deepcopy(model).double()
    rt = NativeInference(model.cuda(), properties=_PROPS, compensated=True)
    frames = [_frame(0, 10.), _frame(1, 8.), _frame(2, 8.001)]
    # Prepare the largest first so the two smaller grids can reuse its arena.
    results = [_oracle(oracle, data) for data in frames]
    for i in (0, 1, 2, 0, 1, 2):
        _check(rt(_device(frames[i])), results[i], frames[i])
        if not i:
            largest = rt.workspace_bytes
        assert rt.workspace_bytes == largest
    assert rt.captures == 2
    # A singular cell cannot poison the last usable plan.
    bad = fresh(frames[0])
    bad["cell"].zero_()
    with pytest.raises(ValueError, match="nonsingular"):
        rt(_device(bad))
    _check(rt(_device(frames[0])), results[0], frames[0])


@_GPU
@pytest.mark.parametrize("width,side,nz,compensated", [
    (32, 33.5, 243, False), (32, 37., 270, True), (64, 33.5, 243, True),
])
def test_banded_fft_matches_full_3d(width, side, nz, compensated):
    # Automatic meshes can stream kz bands. Explicit meshes use full 3-D
    # transforms, providing a check independent of the band/offset logic.
    model = _model(width=width, layers=5, grid=None).cuda()
    lr = model.models["main"].lr_model
    lr.grid_space.fill_(.28)
    lr.alpha.fill_(.64)
    atoms = Atoms(numbers=[7, 31, 7, 31], positions=[[.1, 0., .2], [2., 1., .1],
                  [1., 2., .5], [2., .1, -1.]], pbc=True,
                  cell=[[37., .1, 0.], [.3, 37., .2], [0., .1, side]])
    frame = batch(atoms)
    frame["cell"] = torch.tensor(atoms.cell.array[None], dtype=torch.float64)
    frame["scaling"][0, 0, 1] = .004
    data = _device(frame)
    auto = NativeInference(model, properties=_PROPS, compensated=compensated)
    outputs = auto(data)
    assert auto.mesh_shape == (270, 270, nz)
    info = auto.pme_info
    assert info["sparse_columns"] > 0 and info["active_planes"] < nz//2 + 1
    assert (info["max_exponent"] < 110) == auto.compensated
    lr.explicit_grid_size = auto.mesh_shape
    full = NativeInference(model, properties=_PROPS, compensated=compensated)
    expected = full(data)
    assert full.pme_info["sparse_columns"] == 0
    assert full.pme_info["max_exponent"] == 110
    ref = {key: expected[key + "_p"].detach().double().cpu() for key in _PROPS}
    _check(outputs, ref, frame)
    del full
    lr.explicit_grid_size = None
    single = NativeInference(model, properties=("energy",), compensated=compensated)
    _check(single(data), {"energy": ref["energy"]}, frame)


@_GPU
@pytest.mark.parametrize("shape", [(64, 75, 81), (125, 64, 72), (75, 81, 1458),
                                  (1350, 64, 75), (64, 1600, 75), (73, 74, 81), (64, 75, 67)])
def test_anisotropic_automatic_pme_and_fallbacks(shape):
    m = _model(width=32, layers=5, grid=None).cuda()
    lr = m.models["main"].lr_model
    lr.grid_space.fill_(.28)
    lr.mesh_strategy = "ceil"
    atoms = Atoms(numbers=[7, 31, 7, 31], pbc=True,
                  positions=[[.1, 0., .2], [2., 1., .1], [1., 2., .5], [2., .1, -1.]],
                  cell=[(n-1.25)*.14 for n in shape])
    frame = batch(atoms)
    frame["cell"] = torch.tensor(atoms.cell.array[None], dtype=torch.float64)
    frame["scaling"][0, 0, 1] = .002
    data = _device(frame)
    rt = NativeInference(m, properties=_PROPS, compensated=True)
    lr.explicit_grid_size = shape
    full = NativeInference(m, properties=_PROPS, compensated=True)
    for j in (0, 1):
        # Move across many mesh columns, including a periodic face.
        data["coordinate"][:, 1] -= j*.83
        expected = full(data)
        ref = {k: expected[k + "_p"].detach().double().cpu() for k in _PROPS}
        _check(rt(data), ref, frame)
        assert rt.mesh_shape == shape
        assert bool(rt.pme_info["sparse_columns"]) == (shape[-1] != 67)


@_GPU
def test_pme_eight_neighboring_npt_meshes_share_one_arena():
    m = _model(width=32, layers=5, grid=None)
    m.models["main"].lr_model.grid_space.fill_(.28)
    oracle = copy.deepcopy(m).double()
    rt = NativeInference(m.cuda(), properties=_PROPS, compensated=True)
    assert rt.pme_info is None
    frames = []
    for mask in reversed(range(8)):
        axes = [8.82 + (.02 if mask & (1 << j) else -.02) for j in range(3)]
        atoms = Atoms(numbers=[7, 31, 7], positions=[[.1, -.3, .04*mask], [2., .1, -.2],
                      [1., 2., .5]], cell=axes, pbc=True)
        data = batch(atoms)
        data["cell"] = torch.tensor(atoms.cell.array[None], dtype=torch.float64)
        data["scaling"][0, 1, 2] = .0003 * mask
        frames.append((data, _oracle(oracle, data)))
    shapes = set()
    for index, (data, ref) in enumerate(frames * 2):
        _check(rt(_device(data)), ref, data)
        shapes.add(rt.mesh_shape)
        if index == 0:
            workspace = rt.workspace_bytes
        assert rt.workspace_bytes == workspace and rt.pme_info["sparse_columns"]
        assert rt.pme_info["cached_meshes"] == len(shapes)
    assert len(shapes) == rt.captures == 8


@_GPU
@pytest.mark.parametrize("typed", [False, True])
def test_pme_replay_under_budget(typed):
    m = _model(64, 5, typed=typed)
    oracle = copy.deepcopy(m).double()
    m.cuda()
    options = dict(properties=_PROPS, capacity_multiple=64)
    full = NativeInference(m, **options)
    data = _frame()
    full(_device(data))
    frames = [_frame(1), _frame(0)]
    refs = [_oracle(oracle, frame) for frame in frames]
    # Recovering just the projected inputs and replaying the prefix use
    # different circular slots. Both must preserve the reciprocal virial.
    for reduction in (20, 55, 80):
        cap = full.workspace_bytes - reduction*7*64*4
        limited = NativeInference(m, workspace_limit_bytes=cap, **options)
        for i in (0, 1, 0):
            _check(limited(_device(frames[i])), refs[i], frames[i])
        assert limited.workspace_bytes <= cap < limited.full_workspace_bytes
        if reduction == 20:
            assert limited.recomputed_inputs == 2
        else:
            assert not limited.recomputed_inputs and limited.retained_layers > 0


@_GPU
@pytest.mark.parametrize("width", (32, 64))
@pytest.mark.parametrize("automatic", (False, True))
def test_quadrupole_force_and_virial_finite_differences(width, automatic):
    """Isolate the extra multipole term from the short-range derivative."""
    from hotpp.layer.readout import ReadoutMLP

    model = _model(width=width)
    main = model.models["main"]
    if automatic:
        main.lr_model.explicit_grid_size = None
        main.lr_model.grid_space.fill_(.25)
    # Construct the shape of an existing rank-2 checkpoint directly.
    main.en_equivalent_blocks[-1] = copy.deepcopy(main.en_equivalent_blocks[-2])
    main.target_way["quadrupole"] = 2
    head = ReadoutMLP(width, 2).requires_grad_(False).eval()
    head.layer2.linear.weight.mul_(250.)
    main.readout_layer.layer_dict["quadrupole"] = head
    with_q = NativeInference(model.cuda(), properties=_PROPS, compensated=True)
    head.layer2.linear.weight.zero_()
    no_q = NativeInference(model, properties=_PROPS, compensated=True)
    data = _device(_frame())

    def effect(d):
        a, b = with_q(d), no_q(d)
        return {k: a[k].double() - b[k].double() for k in a}

    target = effect(data)
    assert bool(with_q.pme_info["sparse_columns"]) == automatic
    assert target["energy_p"].abs().item() > 1.e-5
    eps = .003
    for key, prop in (("coordinate", "forces_p"), ("scaling", "virial_p")):
        p = int(target[prop].abs().argmax())
        analytic = float(target[prop].flatten()[p])
        assert abs(analytic) > 1.e-4
        changed = fresh(data)
        changed[key].view(-1)[p] += eps
        plus = effect(changed)["energy_p"].item()
        changed[key].view(-1)[p] -= 2*eps
        minus = effect(changed)["energy_p"].item()
        assert abs(analytic - (minus-plus)/(2*eps)) < 1.e-4


@_GPU
def test_native_pme_ase_and_solver_options():
    model = _model(width=32, layers=4, grid=(16, 19, 20))
    solver = model.models["main"].lr_model
    solver.self_interaction = False
    solver.influence_power = .75
    solver.influence_max = None
    atoms = Atoms(numbers=[31, 7, 7, 31],
                  positions=[[.3, .2, -.1], [1.6, .3, .2], [.1, 1.7, .4], [.3, .2, 1.9]],
                  cell=[[6.123456789, 0, 0], [.4, 6.4, 0], [.2, -.3, 6.8]], pbc=True)
    frame = batch(atoms)
    frame["cell"] = torch.tensor(atoms.cell.array[None], dtype=torch.float64)
    expected = _oracle(copy.deepcopy(model).double(), frame)
    engine = PreparedInference(model.cuda(), properties=_PROPS, backend="native_cuda",
                               radial_table="inline", compensated=True)
    _check(engine.predict_atoms(atoms), expected, frame)
    torch.testing.assert_close(engine.native.inputs["cell"].cpu(), frame["cell"], atol=0, rtol=0)


@_GPU
def test_benchmark_handles_element_pme_without_flash():
    from tools.benchmark_native import compare

    model = _model(width=32, layers=3, typed=True)
    report = compare(model, _frame(), ["native_compensated"], 2, .001, stress=True)
    assert report["baseline"] == "native_compensated" and report["static_cell"]
    result = report["routes"]["native_compensated"]
    assert result["mesh_shape"] == (20, 21, 23)
    assert result["external_workspace"] > 0
