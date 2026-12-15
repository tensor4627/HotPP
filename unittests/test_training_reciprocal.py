"""Numerical contracts for Flash reciprocal-space training."""
import copy
import itertools
import os

import pytest
import torch

from hotpp.model.ewald import Ewald
from hotpp.model.pme import InterpolationMethod
from hotpp.training_long_range import BatchedLongRange, _assign_grid
from unittests.test_long_range import configuration, environment
from unittests.test_training_pme_element import _batch

cuda = pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA test")


@pytest.mark.parametrize("method", ["", "pme", "ewald"])
def test_bucket_sampler_preserves_random_tail_and_coverage(method):
    from hotpp.data.parser import _BucketSampler
    from torch.utils.data import RandomSampler
    samples = [dict(coordinate=torch.empty(3 + i % 2, 3), idx_i=torch.empty(i),
                    cell=(torch.eye(3) * (6 + i % 3))[None]) for i in range(23)]
    sampler = _BucketSampler(samples, 4, 3, method)
    torch.manual_seed(61)
    random_ids = list(RandomSampler(samples))
    torch.manual_seed(61)
    ids = list(sampler)
    assert len(ids) == len(samples) and sorted(ids) == list(range(len(samples)))
    assert ids[-3:] == random_ids[-3:]
    for offset in range(0, len(ids) - 3, 4):
        keys = [sampler._key(i) for i in ids[offset:offset+4]]
        assert keys == sorted(keys)
    assert list(sampler) != ids


def test_ewald_grid_tracks_integer_bounds_and_atom_slots():
    part = BatchedLongRange(Ewald(dl=1.), flash=True)
    data = _batch(["energy"], False)
    data["cell"] *= 1.03
    part.prepare(data)
    waves, slots, _ = part.plan[1]
    for row, cell in zip(waves, data["cell"]):
        grid = part.source._integer_wave_grid(cell, "cpu")
        first = grid.gather(1, (grid != 0).long().argmax(1)[:, None])
        ref = grid[first[:, 0] > 0]
        torch.testing.assert_close(row[:len(ref)], ref.to(row))
        assert not row[len(ref):].count_nonzero()
    data["cell"][0, 0, 1] += .04
    part.prepare(data)
    assert part.plan[1][0] is waves
    data["n_atoms"] = data["n_atoms"].flip(0)
    part.prepare(data)
    assert not torch.equal(slots, part.plan[1][1])
    data["cell"][1, 0, 0] += 1.1
    part.prepare(data)
    assert part.plan[1][0].shape[1] > waves.shape[1]


@cuda
@pytest.mark.parametrize("targets", [
    t for n in (1, 2, 3) for t in itertools.combinations("cdq", n)
])
def test_seventh_order_grid_double_backward(targets):
    from hotpp.training_stencil import spread, spline_coefficients

    # Include negative images, repeated periodic slots and half-grid offsets.
    shape = (5, 8, 11)
    n = 12
    idx = torch.randint(-18, 22, (n, 3), device="cuda")
    batch = torch.arange(n, device="cuda") % 2
    x = torch.randn(n, 13, device="cuda", dtype=torch.float32)
    x[:, :3].uniform_(-.5, .5)
    x[0, :3] = x.new_tensor([-.5, 0., .5])
    tangent = torch.randn_like(x)
    field = torch.randn((2, *shape), device="cuda")

    def evaluate(v, fused):
        v.requires_grad_()
        offsets = v[:, :3]
        q = v[:, 3] if "c" in targets else None
        dip = v[:, 4:7] if "d" in targets else None
        quad = None
        if "q" in targets:
            quad = v[:, [7, 10, 11, 10, 8, 12, 11, 12, 9]].reshape(-1, 3, 3)
        if fused:
            rho = spread(offsets, idx, batch, spline_coefficients(v.device),
                         (2, *shape), q, dip, quad)
        else:
            interp = InterpolationMethod("PME", 7)
            grid = v.new_ones(3)
            interp.newer(grid)
            shifts = torch.cartesian_prod(*[torch.arange(7, device=v.device)] * 3).T
            inv = torch.eye(3, device=v.device, dtype=v.dtype).expand(n, 3, 3)
            rho = _assign_grid(offsets, idx, offsets, batch, q, dip, quad, inv,
                               grid, shifts, shape, interp, 2)
        energy = (rho * field + .5 * rho.square()).sum()
        g, = torch.autograd.grad(energy, v, create_graph=True)
        hv, = torch.autograd.grad((g * tangent).sum(), v)
        return rho, g, hv

    for got, ref in zip(evaluate(x.clone(), True), evaluate(x.double(), False)):
        torch.testing.assert_close(got.double(), ref, atol=7e-6, rtol=3e-5)


@cuda
@pytest.mark.parametrize("method", ["", "pme", "ewald"])
def test_live_validation_and_host_routing(method):
    from hotpp.model.model_interface import LitAtomicModule
    from unittests.test_training_flash import _make
    from unittests.test_cdq_training import make_cdq

    props = ["energy", "forces", "virial"]
    config = configuration(method, ["charge", "dipole", "quadrupole"] if method else [])
    config["Train"].update(targetProp=props, weight=[1., 1., 1.], acceleration=dict(
        mode="flash", longRange=bool(method), cudaGraph=True, validation=True))
    model = (make_cdq(method) if method else _make(False)).float().cuda()
    module = LitAtomicModule(model, config)
    module.log = lambda *args, **kwargs: None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    for i in range(4):
        raw = _batch(props, i % 2)
        raw = {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}
        raw["scaling"][1, 0, 1] = 0.
        raw["cell"] *= 1.035
        raw["coordinate"][0, 0] += .021 * i
        module.train()
        train = module.transfer_batch_to_device(raw, torch.device("cuda"), 0)
        if method:
            assert module._batch_geometry is not None
        opt.zero_grad(set_to_none=True)
        cost = module.training_step(train, i)
        cost.backward()
        opt.step()
        snapshot = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        module.eval()
        val = module.transfer_batch_to_device(raw, torch.device("cuda"), 0)
        if i == 2:
            # A transfer hook can alter the cell after the CPU snapshot.
            val["cell"][1, 0, 0] += 1.4
        if i == 3:
            val["scaling"][1, 0, 1] = .02
        ref = copy.deepcopy(model).double()
        truth = {k: v.double() if v.is_floating_point() else v.clone() for k, v in val.items()}
        ref(truth, props, False)
        module.validation_step(val, i)
        for prop in props:
            got = val[prop + "_p"]
            assert not got.requires_grad
            torch.testing.assert_close(got.double(), truth[prop + "_p"], atol=3e-5, rtol=2e-4)
        torch.testing.assert_close([p.grad for p in model.parameters() if p.grad is not None],
                                   snapshot, atol=0, rtol=0)
    rt = module._training_runtime
    assert rt.graph.replays == 3
    assert rt.validation_graph.replays >= 2
    assert rt.graph is not rt.validation_graph


def test_pme_routes_follow_group_members_and_spacing():
    from hotpp.model.pme import DifferentiablePME
    source = DifferentiablePME(grid_space=.7, alpha=[.6], interpolation_order=7)
    part = BatchedLongRange(source, flash=False)
    batch = _batch(["energy"], False)
    part.prepare(batch)
    original = part.plan[1]
    assert len(original) == 2
    batch["cell"][1, 0, 1] += .001
    part.prepare(batch)
    assert part.plan[1] is original
    batch["cell"] = batch["cell"][[1, 0, 2]]
    part.prepare(batch)
    groups = part.plan[1]
    assert groups is not original
    assert groups[0][1].tolist() == [0]
    assert groups[1][1].tolist() == [1, 2]
    source.grid_space.fill_(.8)
    part.prepare(batch)
    assert part.plan[1][0][0].shape != groups[0][0].shape


@cuda
@pytest.mark.parametrize("width,shared", [(32, False), (64, True)])
def test_batched_radial_uses_current_trainable_frequencies(width, shared):
    from hotpp.entrypoints.train import get_model
    from hotpp.loss import Loss
    from hotpp.training import TrainingRuntime
    from hotpp.utils import EnvPara

    EnvPara.SHARE_RADIAL_PARA = shared
    cfg = configuration()
    cfg["Model"].update(nLayer=5, nHidden=width, nEmbedding=width, eleMode="none")
    cfg["Model"]["RadialLayer"]["nHidden"] = [width] * 3
    model = get_model(cfg, [7, 31], .2, [-2., -3.], 1.7, 4.).float().cuda()
    props = ["energy", "forces", "virial"]
    loss = Loss({p: 1. for p in props})
    rt = TrainingRuntime(model, props, loss, mode="flash", cuda_graph=True)
    assert rt.model.models["main"].radial_indices == tuple(range(5))
    for i in range(3):
        with torch.no_grad():
            first = model.models["main"].en_equivalent_blocks[0].node_block
            first.graph_conv.radial_fn.radial_fn.freqs.add_(.015)
        model.zero_grad(set_to_none=True)
        b = _batch(props, i % 2)
        data = {k: (v.float() if v.is_floating_point() else v).cuda() for k, v in b.items()}
        truth = {k: v.double() if v.is_floating_point() else v.clone() for k, v in data.items()}
        ref = copy.deepcopy(model).double()
        ref(truth, props, True)
        loss.get_loss(truth).backward()
        actual, _ = rt(data)
        actual.backward()
        for prop in props:
            key = prop + "_p"
            torch.testing.assert_close(rt.last_predictions[key].double(), truth[key],
                                       atol=3e-5, rtol=2e-4)
        for name, param in model.named_parameters():
            expected = ref.get_parameter(name).grad
            if expected is None:
                assert param.grad is None
            else:
                torch.testing.assert_close(param.grad.double(), expected, atol=3e-5, rtol=2e-4)
    assert rt.graph.replays == 2
