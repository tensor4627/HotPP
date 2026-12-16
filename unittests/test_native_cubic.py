"""A centered table is an optional runtime layout, never a checkpoint format."""
import torch

from hotpp.native_cuda._binding import Weights
from hotpp.native_cuda.archive import export_weights
from hotpp.native_cuda.cubic import CheckedCubics, _decode
from unittests.test_inference import environment
from unittests.test_native_workspace import _model


class _Library:
    hotpp_prepare_float4 = True

    @staticmethod
    def hotpp_accepts_float4(_):
        return True

    @staticmethod
    def hotpp_centered_table_version():
        return 1


def test_checked_layout_preserves_archive(tmp_path):
    w = Weights(_model(32, 3), True, check_tables=True)
    before = export_weights(w, tmp_path / "before.hpn")
    w.prepare_layout(_Library)
    assert w.table_layout == 2
    w.prepare_layout(_Library)
    assert before == export_weights(w, tmp_path / "after.hpn")


def test_failed_check_keeps_standard_layout():
    w = Weights(_model(32, 3), True, check_tables=True)
    assert w._checks.tables
    w._checks.tables = None
    w.prepare_layout(_Library)
    assert w.table_layout == 1


def test_packed_coefficients_and_element_slabs():
    width = 32
    channels = 3*2*width
    # Two knots and one unused d=0 slot per type, with both signs, zeroes
    # and an exactly representable nonzero coefficient of each degree.
    raw = torch.randn(3, 4, 3, 2*width)
    raw[:, 1] *= .0001
    raw[:, 2] *= .000003
    raw[:, 3] *= 1.e-8
    raw[:, :, :, 0] = 0
    scale = 128
    a, b, c, d = raw[:-1].double().flatten(2).unbind(1)
    seen = []

    def oracle(x):
        t = (x*scale - torch.arange(len(x)))[:, None]
        seen.append(float(t[0]))
        return a+t*(b+t*(c+t*d)), scale*(b+t*(2*c+3*t*d))

    checks = CheckedCubics(width)
    checks(raw, scale, oracle)
    assert seen == [i/8 for i in range(9)]
    packed, = checks.tables
    assert packed.shape == (6, 9*width)
    for species in (0, 1):
        rows = packed[3*species:3*species+2]
        x, y = rows[:, :4*width].reshape(2, width, 4), rows[:, 4*width:8*width].reshape(2, width, 4)
        terms = ((x[..., 0], x[..., 1], y[..., 2]),
                 (x[..., 2], x[..., 3], y[..., 3]),
                 (y[..., 0], y[..., 1], rows[:, 8*width:]))
        for rank, (value, slope, pair) in enumerate(terms):
            i = rank*2*width+species*width
            ref = slice(i, i+width)
            v, g, z, w = _decode(value.view(torch.float32), slope.view(torch.float32), pair)
            torch.testing.assert_close(v.double(), (a+.5*(b+.5*(c+.5*d)))[:, ref], rtol=1e-6, atol=2e-7)
            torch.testing.assert_close(g.double()*scale, scale*(b+c+.75*d)[:, ref], rtol=1e-6, atol=2e-7)
            torch.testing.assert_close(z.double(), (c+1.5*d)[:, ref], rtol=0, atol=1e-9)
            torch.testing.assert_close(w.double(), d[:, ref], rtol=0, atol=1e-9)

    # Reject the entire candidate, including previously accepted layers.
    checks(raw, scale, lambda x: (torch.zeros(len(x), channels), torch.ones(len(x), channels)))
    assert checks.tables is None
