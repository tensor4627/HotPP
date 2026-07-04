import torch

from hotpp.entrypoints.train import get_model
from hotpp.layer.radial import LinearSpinChebyshevPoly
from hotpp.model.spinmiao import SpinConvLayer, SpinSelfHead
from hotpp.utils import EnvPara


def test_spin_conv_can_include_constant_pair_spin_basis():
    EnvPara.ELEMENTS = [26, 13]
    EnvPara.ELEMENT_MODE = "node_i"

    radial = LinearSpinChebyshevPoly(spin_max=1.0, n_max=5)
    spin_radial = LinearSpinChebyshevPoly(spin_max=1.0, n_max=5)

    without_p0 = SpinConvLayer(
        radial_fn=radial,
        spin_radial_fn=spin_radial,
        input_dim=4,
        output_dim=5,
        include_p0=False,
    )
    with_p0 = SpinConvLayer(
        radial_fn=radial,
        spin_radial_fn=spin_radial,
        input_dim=4,
        output_dim=5,
        include_p0=True,
    )

    assert without_p0.n_spin_basis == 3
    assert with_p0.n_spin_basis == 4
    assert with_p0.rbf_mixing_list[0].linear.weights.shape[-1] == 20


def test_spin_self_head_zero_init_outputs_zero():
    EnvPara.ELEMENTS = [26, 13]
    EnvPara.ELEMENT_MODE = "node_i"

    head = SpinSelfHead(
        spin_dim=3,
        node_dim=4,
        hidden_dims=[6],
        use_node_info=True,
        activate_fn="silu",
        zero_init=True,
    )
    batch_data = {"atomic_number": torch.tensor([26, 13])}
    spin_features = torch.randn(2, 3)
    node_info = torch.randn(2, 4)

    out = head(spin_features, node_info, batch_data)

    assert torch.allclose(out, torch.zeros_like(out))


def test_spinmiao_model_reads_spin_extension_config():
    EnvPara.ELEMENT_MODE = "node_i"
    EnvPara.CONV_MODE = "node_j"
    EnvPara.EDGE_UPDATE_MODE = "no_update"

    p_dict = {
        "cutoff": 5.0,
        "device": "cpu",
        "maxSpin": {26: 4.0, 13: 0.3},
        "minSpin": {26: 0.001, 13: 0.0},
        "SpinRadialLayer": {"type": "linearChebyshev"},
        "Train": {"targetProp": ["energy"]},
        "Model": {
            "net": "spinmiao",
            "Spin": True,
            "soc": False,
            "bilinear": False,
            "nEmbedding": 8,
            "nLayer": 1,
            "nSpinLayer": 1,
            "nHidden": 8,
            "maxRWay": 1,
            "maxMWay": 2,
            "maxOutWay": 1,
            "maxNBody": 2,
            "activateFn": "silu",
            "targetWay": {0: "site_energy"},
            "CutoffLayer": {"type": "poly", "p": 5},
            "RadialLayer": {
                "type": "besselMLP",
                "nBasis": 4,
                "nHidden": [8],
                "activateFn": "silu",
            },
            "Repulsion": 0,
            "SpinPairBasis": {"includeP0": True},
            "SpinSelfHead": {
                "enable": True,
                "useNodeInfo": True,
                "nHidden": [6],
                "zeroInit": True,
            },
        },
    }

    model = get_model(
        p_dict,
        elements=[26, 13],
        mean=0.0,
        ground_energy=[0.0, 0.0],
        std=1.0,
        n_neighbor=1.0,
    )

    main = model.models["main"]

    assert main.en_equivalent_spin_blocks[0].graph_conv.include_p0 is True
    assert main.en_equivalent_spin_blocks[0].graph_conv.n_spin_basis == 4
    assert main.spin_self_head is not None
