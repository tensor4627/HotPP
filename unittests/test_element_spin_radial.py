import torch

from hotpp.entrypoints.train import get_spin_radial
from hotpp.layer.radial import (
    ElementLinearSpinChebyshevPoly,
    ElementSpinChebyshevPoly,
    LinearSpinChebyshevPoly,
    SpinChebyshevPoly,
)


def test_element_spin_chebyshev_uses_element_specific_ranges():
    spin = torch.tensor([1.0, 1.0])
    batch_data = {"atomic_number": torch.tensor([1, 2])}

    radial = ElementSpinChebyshevPoly({1: 1.0, 2: 2.0}, n_max=5)
    out = radial(spin, batch_data)

    expected_1 = SpinChebyshevPoly(spin_max=1.0, n_max=5)(spin[:1])
    expected_2 = SpinChebyshevPoly(spin_max=2.0, n_max=5)(spin[1:])
    expected = torch.cat([expected_1, expected_2], dim=0)

    assert torch.allclose(out, expected)
    assert not torch.allclose(out[0], out[1])


def test_element_spin_chebyshev_accepts_element_ordered_list():
    spin = torch.tensor([1.0, 1.0])
    batch_data = {"atomic_number": torch.tensor([1, 2])}

    radial = ElementSpinChebyshevPoly([1.0, 2.0], elements=[1, 2], n_max=5)
    out = radial(spin, batch_data)

    expected = ElementSpinChebyshevPoly({1: 1.0, 2: 2.0}, n_max=5)(
        spin, batch_data
    )
    assert torch.allclose(out, expected)


def test_get_spin_radial_uses_element_layer_when_min_spin_is_element_specific():
    radial = get_spin_radial(
        {"maxSpin": 4.0, "minSpin": {26: 0.001, 13: 0.01}},
        elements=[26, 13],
    )

    assert isinstance(radial, ElementSpinChebyshevPoly)
    spin = torch.tensor([0.1, 0.1])
    batch_data = {"atomic_number": torch.tensor([26, 13])}
    out = radial(spin, batch_data)
    assert torch.isfinite(out).all()


def test_linear_spin_chebyshev_has_nonzero_small_spin_gradient():
    spin = torch.tensor([5.0e-4], requires_grad=True)
    radial = LinearSpinChebyshevPoly(spin_max=0.5, spin_min=0.0, n_max=5)

    out = radial(spin)
    out[:, 0].sum().backward()

    assert torch.isfinite(out).all()
    assert spin.grad.abs().item() > 0.0


def test_element_linear_spin_chebyshev_uses_element_specific_ranges():
    spin = torch.tensor([0.1, 0.1])
    batch_data = {"atomic_number": torch.tensor([13, 26])}

    radial = ElementLinearSpinChebyshevPoly({13: 0.5, 26: 4.0}, n_max=5)
    out = radial(spin, batch_data)

    expected_13 = LinearSpinChebyshevPoly(spin_max=0.5, n_max=5)(spin[:1])
    expected_26 = LinearSpinChebyshevPoly(spin_max=4.0, n_max=5)(spin[1:])
    expected = torch.cat([expected_13, expected_26], dim=0)

    assert torch.allclose(out, expected)
    assert not torch.allclose(out[0], out[1])


def test_get_spin_radial_can_build_linear_element_layer():
    radial = get_spin_radial(
        {
            "maxSpin": {26: 4.0, 13: 0.5},
            "minSpin": {26: 0.001, 13: 0.0},
            "SpinRadialLayer": {"type": "linearChebyshev"},
        },
        elements=[26, 13],
    )

    assert isinstance(radial, ElementLinearSpinChebyshevPoly)
