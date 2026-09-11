"""Training gradients, frozen parameters and checkpoint ownership contracts."""
import copy
import io
import os

import pytest
import torch

from hotpp.loss import MissingValueLoss
from hotpp.model.model_interface import LitAtomicModule
from hotpp.training import TrainingRuntime, TrainingPredictions, training_layout
from unittests.test_inference import environment, build, batch, fresh, configuration


def labelled_inputs(device="cpu", dtype=torch.float64):
    data = batch(device=device, dtype=dtype)
    data["energy_t"] = torch.tensor([-12.], device=device, dtype=dtype)
    data["forces_t"] = torch.arange(12, device=device, dtype=dtype).reshape(4, 3) * .017
    data["virial_t"] = torch.eye(3, device=device, dtype=dtype)[None] * .2
    data["stress_t"] = -data["virial_t"] / data["volume"][:, None, None]
    for name in ("energy", "forces", "virial", "stress"):
        data[name+"_weight"] = torch.ones_like(data[name+"_t"])
    data["virial_weight"][0, 0, 1] = 0
    return data


@pytest.mark.parametrize("properties", [("energy",), ("forces",), ("virial",), ("energy", "forces", "virial", "stress")])
@pytest.mark.parametrize("mode", ["layout", "functional"])
def test_training_parameter_gradients_and_ownership(properties, mode):
    model = build("dpa4c")
    reference = copy.deepcopy(model)
    data = labelled_inputs()
    loss_fn = MissingValueLoss({prop:1. for prop in properties})
    expected_data = fresh(data)
    reference(expected_data, list(properties), True)
    expected = loss_fn.get_loss(expected_data)
    expected.backward()
    runtime = TrainingRuntime(model, properties, loss_fn, mode=mode)
    actual, _ = runtime(data)
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
    owned = dict(model.named_parameters())
    for name, parameter in runtime.model.named_parameters():
        assert parameter is owned[name]
    for (name, actual_param), (ref_name, reference_param) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == ref_name
        assert actual_param.requires_grad == reference_param.requires_grad
        if reference_param.grad is None:
            assert actual_param.grad is None
        else:
            torch.testing.assert_close(actual_param.grad, reference_param.grad, atol=2e-10, rtol=2e-10)
    assert not data["coordinate"].requires_grad
    assert "rij" not in data


@pytest.mark.parametrize('method', ['short', 'pme'])
def test_lightning_runtime_does_not_change_checkpoint_keys_and_resume(method):
    config = configuration("dpa4c")
    config["Train"].update(weight=[.5, 1., .2], allowMissing=True)
    config["Train"]["acceleration"]["mode"] = "functional"
    def make_model():
        if method == 'short':
            return build('dpa4c')
        from unittests.test_long_range_inference import build as build_long_range
        return build_long_range('pme')
    config['Train']['acceleration']['longRange'] = method == 'pme'
    module = LitAtomicModule(make_model(), config)
    module.log = lambda *args, **kwargs: None
    keys = tuple(module.state_dict())
    optimizer = module.get_optimizer()
    data = labelled_inputs()
    if method == 'pme':
        data['cell'] = torch.eye(3, dtype=data['coordinate'].dtype)[None] * 7.
    loss = module.training_step(data, 0)
    loss.backward()
    optimizer.step()
    assert tuple(module.state_dict()) == keys
    assert all("runtime" not in key for key in keys)
    module.on_fit_start()
    assert not hasattr(module, "_training_runtime")
    storage = io.BytesIO()
    torch.save(dict(model=module.state_dict(), optimizer=optimizer.state_dict()), storage)
    storage.seek(0)
    checkpoint = torch.load(storage, weights_only=True)
    restored = LitAtomicModule(make_model(), copy.deepcopy(config))
    restored.log = lambda *args, **kwargs: None
    restored.load_state_dict(checkpoint["model"], strict=True)
    resumed_optimizer = restored.get_optimizer()
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    for candidate, opt in ((module, optimizer), (restored, resumed_optimizer)):
        opt.zero_grad(set_to_none=True)
        candidate.training_step(data, 1).backward()
        opt.step()
    for name, value in module.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], atol=2e-10, rtol=2e-10)


def test_functional_nonidentity_strain_matches_physical_force_and_parameter_gradients():
    model = build("dpa4c")
    reference = copy.deepcopy(model)
    data = labelled_inputs()
    data["scaling"][0] = torch.tensor([[1.03, .02, 0.], [0., .98, .01], [.01, 0., 1.02]], dtype=torch.float64)
    loss_fn = MissingValueLoss(dict(energy=.5, forces=1., virial=.2))
    truth = fresh(data)
    reference(truth, list(loss_fn.weight), True)
    expected = loss_fn.get_loss(truth)
    expected.backward()
    runtime = TrainingRuntime(model, list(loss_fn.weight), loss_fn, mode="functional")
    actual, _ = runtime(data)
    actual.backward()
    for prop in loss_fn.weight:
        torch.testing.assert_close(runtime.last_predictions[prop+"_p"], truth[prop+"_p"], atol=2e-10, rtol=2e-10)
    for (_, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters()):
        if ref_param.grad is not None:
            torch.testing.assert_close(param.grad, ref_param.grad, atol=2e-10, rtol=2e-10)


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in idle GPU training compilation")
def test_cuda_compiled_force_loss_gradients_and_changing_coordinates():
    model = build("dpa4c").float().cuda()
    loss_fn = MissingValueLoss(dict(energy=.5, forces=1., virial=.2))
    runtime = TrainingRuntime(model, list(loss_fn.weight), loss_fn, mode="compile")
    data = labelled_inputs("cuda", torch.float32)
    for displacement in (0., .013):
        data["coordinate"][0, 0] += displacement
        reference = copy.deepcopy(model).double()
        truth = {key:value.double() if value.is_floating_point() else value.clone() for key,value in data.items()}
        reference(truth, list(loss_fn.weight), True)
        expected = loss_fn.get_loss(truth)
        expected.backward()
        model.zero_grad(set_to_none=True)
        actual, _ = runtime(data)
        actual.backward()
        torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)
        for (_, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters()):
            if ref_param.grad is not None:
                torch.testing.assert_close(param.grad.double(), ref_param.grad, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("method", ["ewald", "pme"])
@pytest.mark.parametrize("targets", [("charge",), ("dipole",), ("charge", "dipole")])
@pytest.mark.parametrize("mode", ["layout", "functional"])
def test_batched_long_range_training_gradients(method, targets, mode, dynamic_mesh=False):
    from ase import Atoms
    from hotpp.data.utils import AtomsDataset, atoms_collate_fn
    from unittests.test_long_range_inference import build as build_long_range
    model = build_long_range(method, targets)
    model.models['main'].mean.fill_(.37)
    model.models["main"].lr_model.self_interaction = True
    if dynamic_mesh:
        model.models["main"].lr_model.explicit_grid_size = None
        model.models["main"].lr_model.grid_space.fill_(.7)
    structures = [
        Atoms(numbers=[31,7,7,31],positions=[[.3,.2,.1],[1.6,.3,.2],[.1,1.7,.4],[.3,.2,1.9]],cell=[[6.1,0,0],[.4,6.4,0],[.2,-.3,6.8]],pbc=True),
        Atoms(numbers=[7,31,7],positions=[[.1,.4,.3],[1.8,.2,.3],[.2,1.4,.3]],cell=[[7.1,0,0],[.7,6.2,0],[.2,-.4,5.8]],pbc=True),
        Atoms(numbers=[31,7],positions=[[.4,.3,.2],[1.9,.4,.3]],cell=[[6.1,0,0],[.4,6.4,0],[.2,-.3,6.8]],pbc=True),
    ]
    properties = ["energy","forces","virial","stress"]
    data = atoms_collate_fn([AtomsDataset.atoms_to_data(atoms,3.6,properties) for atoms in structures])
    data = {key:value.double() if value.is_floating_point() else value for key,value in data.items()}
    for prop in properties:
        data[prop+"_weight"].fill_(1)
        data[prop+"_t"].fill_(.13)
    data['virial_weight'][1].zero_()
    data['forces_weight'][0, 1] = 0
    loss_fn = MissingValueLoss({prop:1. for prop in properties})
    runtime = TrainingRuntime(model, properties, loss_fn, mode=mode, long_range=True)
    for changed in (False, True):
        if changed:
            data["coordinate"][0,0] += .02
            data["cell"][[0, 2]] *= 1.01
            data["scaling"][0,0,1] = .015
        reference = copy.deepcopy(model)
        reference.zero_grad(set_to_none=True)
        truth = fresh(data)
        reference(truth,properties,True)
        expected = loss_fn.get_loss(truth)
        expected.backward()
        model.zero_grad(set_to_none=True)
        actual,_ = runtime(data)
        actual.backward()
        if dynamic_mesh:
            assert len(runtime.long_range[0].plan[1]) == 2
        torch.testing.assert_close(actual,expected,atol=2e-9,rtol=2e-9)
        for prop in properties:
            torch.testing.assert_close(runtime.last_predictions[prop+'_p'], truth[prop+'_p'], atol=2e-9, rtol=2e-9)
        for (name,param),(_,ref_param) in zip(model.named_parameters(),reference.named_parameters()):
            if ref_param.grad is not None:
                torch.testing.assert_close(param.grad,ref_param.grad,atol=2e-8,rtol=2e-8)


def test_pme_distinct_mesh_groups_and_changed_cells():
    test_batched_long_range_training_gradients("pme", ("charge", "dipole"), "functional", dynamic_mesh=True)
