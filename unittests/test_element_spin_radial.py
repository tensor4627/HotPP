import torch

from hotpp.layer.radial import ElementSpinChebyshevPoly, SpinChebyshevPoly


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
