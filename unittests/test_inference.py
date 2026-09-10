"""Portable numerical contracts for optional MiaoNet readouts and inference.

CPU: python -m pytest unittests/test_inference.py
CUDA (idle device): HOTPP_TEST_CUDA=1 python -m pytest unittests/test_inference.py
"""
import copy
import io
import os

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

from hotpp.entrypoints.train import DefaultPara, get_model
from hotpp.inference import PreparedInference, _StaticEnergyModel, _make_inference_variant, _flatten_linears, _fuse_radial_factors
from hotpp.layer.readout import DPA4CInvariantReadout, TensorInvariantReadout
from hotpp.utils import EnvPara


@pytest.fixture(autouse=True)
def environment():
    names = dict(ELEMENTS=[7, 31], ELEMENT_MODE="none", CONV_MODE="node_j",
                 EDGE_UPDATE_MODE="no_update", SHARE_RADIAL_PARA=False,
                 FLOAT_PRECISION=torch.float32)
    previous = {name:getattr(EnvPara, name) for name in names}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(913)
    for name, value in names.items():
        setattr(EnvPara, name, value)
    yield
    for name, value in previous.items():
        setattr(EnvPara, name, value)
    torch.set_num_threads(threads)


def configuration(mode="none", layers=1):
    p = copy.deepcopy(DefaultPara)
    p.update(device="cpu", cutoff=5.)
    p["Model"].update(nEmbedding=16, nHidden=16, nLayer=layers,
                      maxRWay=2, maxOutWay=2, tensorReadout=mode)
    p["Model"]["RadialLayer"]["nHidden"] = [16, 16]
    p["Train"]["targetProp"] = ["energy", "forces", "virial"]
    return p


def build(mode="none", layers=1):
    model = get_model(configuration(mode, layers), [7,31], 0., [-6.7,-1.9], 1., 5.)
    model.register_buffer("cutoff", torch.tensor(5.))
    model.register_buffer("all_elements", torch.tensor([7,31]))
    return model.double()


def atoms():
    return Atoms(numbers=[31,7,7,31], positions=[[0,0,0],[1.6,.3,.2],[.1,1.7,.4],[.3,.2,1.9]],
                 cell=[12,12,12], pbc=True)


def batch(structure=None, device="cpu", dtype=torch.float64):
    structure = atoms() if structure is None else structure
    i,j,s = neighbor_list("ijS", structure, 5., self_interaction=False)
    integer = lambda x:torch.tensor(x, dtype=torch.int64, device=device)
    floating = lambda x:torch.tensor(x, dtype=dtype, device=device)
    return dict(atomic_number=integer(structure.numbers), idx_i=integer(i), idx_j=integer(j),
                coordinate=floating(structure.positions), offset=floating(s @ structure.cell.array),
                n_atoms=integer([len(structure)]), batch=integer(np.zeros(len(structure), dtype=int)),
                scaling=floating(np.eye(3)[None]), volume=floating([structure.get_volume()]))


def fresh(data):
    return {k:v.detach().clone() for k,v in data.items()}


def assert_outputs(actual, expected, atol=2e-10):
    for key in expected:
        if key.endswith("_p"):
            torch.testing.assert_close(actual[key], expected[key], atol=atol, rtol=atol)


def test_default_state_and_old_import_path():
    p = configuration()
    torch.manual_seed(81)
    a = get_model(p, [7,31], 0., [-6.7,-1.9], 1., 5.)
    del p["Model"]["tensorReadout"]
    torch.manual_seed(81)
    b = get_model(p, [7,31], 0., [-6.7,-1.9], 1., 5.)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v, b.state_dict()[k]) for k,v in a.state_dict().items())
    from hotpp.layer.tensor_readout import TensorInvariantReadout as relocated
    assert relocated is TensorInvariantReadout


@pytest.mark.parametrize("mode", ["quadratic", "cubic", "dpa4c"])
def test_readout_O3_training_and_serialization(mode):
    model = build(mode)
    data = batch()
    props = ["energy", "forces", "virial"]
    ref = model(fresh(data), props, create_graph=False)
    for sign in (1, -1):
        rotation, _ = torch.linalg.qr(torch.randn(3,3, dtype=torch.float64))
        rotation *= sign
        moved = fresh(data)
        moved["coordinate"] = moved["coordinate"] @ rotation.T
        moved["offset"] = moved["offset"] @ rotation.T
        pred = model(moved, props, create_graph=False)
        torch.testing.assert_close(pred["energy_p"], ref["energy_p"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(pred["forces_p"], ref["forces_p"] @ rotation.T, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(pred["virial_p"], rotation @ ref["virial_p"] @ rotation.T, atol=1e-10, rtol=1e-10)
    assert_outputs(torch.jit.script(model)(fresh(data), props, False), ref)
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    assert_outputs(torch.load(buffer, weights_only=False)(fresh(data), props, False), ref)
    train = model(fresh(data), props, create_graph=True)
    sum(train[p+"_p"].square().mean() for p in props).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.models["main"].readout_layer.parameters())
    eps = 1e-5
    for tensor, index, prop in (("coordinate", (1,0), "forces"), ("scaling", (0,0,1), "virial")):
        plus, minus = fresh(data), fresh(data)
        plus[tensor][index] += eps
        minus[tensor][index] -= eps
        fd = -(model(plus, props, False)["energy_p"]-model(minus, props, False)["energy_p"])/(2*eps)
        torch.testing.assert_close(fd.squeeze(), ref[prop+"_p"][index], atol=2e-8, rtol=2e-8)


def dpa4c_reference(head, tensors):
    """Full-matrix formula, independent of packed STF/unrolled production math."""
    v = head.vector_projection(tensors[1])
    q = tensors[2]
    trace = q.diagonal(dim1=-2, dim2=-1).sum(-1)
    stf = (q+q.transpose(-1,-2))/2 - trace[...,None,None]*torch.eye(3, dtype=q.dtype)/3
    q = head.tensor_projection(stf)
    vg = v @ v.transpose(-1,-2)
    qg = torch.einsum("naij,nbij->nab", q, q)
    vp, qp = head.vector_probe(v), head.tensor_probe(q)
    qv = torch.einsum("nbij,naj->nbai", qp, vp)
    c112 = torch.einsum("nai,nbci->nbac", vp, qv)
    c112 = c112[:,:,head.probe_row,head.probe_col]*head.probe_scale*(-1/5**.5)
    c222 = torch.stack([torch.einsum("nij,njk,nki->n", qp[:,a], qp[:,b], qp[:,c])
                       for a,b,c in zip(head.triple_a,head.triple_b,head.triple_c)], dim=1)*head.triple_scale
    return torch.cat([tensors[0], trace/3**.5, vg[:,head.v_row,head.v_col]*head.v_scale,
                      qg[:,head.q_row,head.q_col]*head.q_scale, c112.flatten(1), c222,
                      qv.square().sum(-1).flatten(1)], dim=1)


@pytest.mark.parametrize("width", [1,5,16,32])
def test_dpa4c_values_gradients_hessian(width):
    head = DPA4CInvariantReadout(width).double()
    tensors = {r:torch.randn((3,width)+(3,)*r, dtype=torch.float64, requires_grad=True) for r in (0,1,2)}
    a, b = head.features(tensors), dpa4c_reference(head, tensors)
    assert a.shape == (3,head.feature_dim)
    torch.testing.assert_close(a,b,atol=2e-10,rtol=2e-10)
    cotangent = torch.randn_like(a)
    gradients = [torch.autograd.grad((out*cotangent).sum(), list(tensors.values()), create_graph=True) for out in (a,b)]
    for g,h in zip(*gradients):
        torch.testing.assert_close(g,h,atol=2e-10,rtol=2e-10)
        assert g.abs().max() > 1e-8
    direction = [torch.randn_like(tensors[r]) for r in (1,2)]
    hvps = [torch.autograd.grad(sum((g*d).sum() for g,d in zip(gs[1:], direction)),
                               [tensors[1],tensors[2]], retain_graph=True) for gs in gradients]
    for g,h in zip(*hvps):
        torch.testing.assert_close(g,h,atol=2e-10,rtol=2e-10)


@pytest.mark.parametrize("mode,layers", [("none",2),("quadratic",1),("cubic",1),("dpa4c",1)])
def test_algebraic_rewrite_preserves_model(mode, layers):
    original = build(mode,layers).eval()
    saved = {k:v.clone() for k,v in original.state_dict().items()}
    flags = {k:p.requires_grad for k,p in original.named_parameters()}
    data = batch()
    data["scaling"][0,0,0] = 1.03
    data["scaling"][0,1,2] = .02
    props = ["energy", "forces", "virial", "stress"]
    ref = original(fresh(data), props, False)
    for folded in (False, True):
        rewritten = _make_inference_variant(original)
        if folded:
            _fuse_radial_factors(rewritten)
        rewritten = _StaticEnergyModel(_flatten_linears(rewritten))
        assert_outputs(rewritten(fresh(data), props, False), ref)
    assert all(torch.equal(v, original.state_dict()[k]) for k,v in saved.items())
    assert flags == {k:p.requires_grad for k,p in original.named_parameters()}


@pytest.mark.parametrize("field,value", [("net","miaomiao"),("maxOutWay",1),("maxRWay",1),("tensorReadout","invalid")])
def test_invalid_readout_config(field, value):
    p = configuration("dpa4c")
    p["Model"][field] = value
    with pytest.raises(ValueError):
        get_model(p,[7,31],0.,[-6.7,-1.9],1.,5.)


cuda = pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="explicit idle CUDA opt-in required")


@cuda
@pytest.mark.parametrize("staged,compiled", [(False,False),(False,True),(True,True)])
def test_cuda_replay_capacity_and_geometry(staged, compiled):
    torch.set_float32_matmul_precision("highest")
    model = build("dpa4c").float().cuda().eval().requires_grad_(False)
    ref64 = copy.deepcopy(model).double()
    props = ["energy","forces","virial","stress"]
    runtime = PreparedInference(model, properties=props, compile_model=compiled,
                                capacity_multiple=16, staged_inputs=staged,
                                static_input_keys=("scaling",) if staged else ())
    data = batch(device="cuda",dtype=torch.float32)
    data["scaling"][0,0,0] = 1.03
    data["scaling"][0,0,1] = .02
    def check(b):
        d = {k:v.double() if v.is_floating_point() else v for k,v in fresh(b).items()}
        expected = ref64(d,props,False)
        result = runtime(b)
        for p in props:
            n = b['coordinate'].shape[0] if p in ('energy','virial') else 1
            error = (result[p+'_p'].double()-expected[p+'_p']).abs().max()/n
            assert error < (1e-4 if p == 'energy' else 1e-3), (p,error)
        return result
    output = check(data)
    retained = output['forces_p'].clone()
    captured = runtime.captures
    moved = fresh(data)
    moved['coordinate'][1,0] += .01
    if staged:
        moved['coordinate'] = moved['coordinate'].double()
        moved['idx_i'] = moved['idx_i'].int()
        moved['idx_j'] = moved['idx_j'].int()
    changed = check(moved)
    assert runtime.captures == captured
    assert output['forces_p'].data_ptr() == changed['forces_p'].data_ptr()
    assert not torch.equal(retained,changed['forces_p'])
    # Shrink/grow inside capacity, then overflow. Directed edges are kept paired.
    shorter = fresh(data)
    mask = (shorter['idx_i'] == 0) | (shorter['idx_j'] == 0)
    for key in ('idx_i','idx_j','offset'):
        shorter[key] = shorter[key][mask]
    check(shorter)
    check(data)
    assert runtime.captures == captured
    larger = fresh(data)
    for key in ('idx_i','idx_j','offset'):
        larger[key] = torch.cat([larger[key]]*2)
    check(larger)
    assert runtime.captures == captured+1
    # An actual larger atom count needs another capture; static keys refresh too.
    check(batch(atoms().repeat((2,1,1)),device='cuda',dtype=torch.float32))
    assert runtime.captures == captured+2
