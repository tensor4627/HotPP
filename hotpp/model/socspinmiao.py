import site
from typing import Callable, List, Dict, Optional, Literal, Tuple
import torch
from torch import nn

from hotpp.layer.radial import ChebyshevPoly
from .base import AtomicModule
from ..layer import EmbeddingLayer, RadialLayer, ReadoutLayer
from ..layer.utils import ElementLinear
from ..layer.equivalent import TensorProductLayer
from ..utils import (
    find_distances,
    _scatter_add,
    res_add,
    find_spin,
    find_moment,
    find_spin_moment,
    expand_to,
    _aggregate_new,
    EnvPara,
)
from .miao import MiaoBlock


# ====================================================================================
# 先将就下，以后再改

from ..layer.equivalent import TensorLinear
from ..layer.activate import TensorActivateDict

PARITY_TENSOR = Dict[int, Dict[str, torch.Tensor]]


def parity_product(p1: str, p2: str) -> str:
    PARITY_TO_LABEL = {-3: "oo", -1: "oe", 1: "eo", 3: "ee"}
    LABEL_TO_PARITY = {"oo": (-1, -1), "oe": (-1, 1), "eo": (1, -1), "ee": (1, 1)}
    p1 = LABEL_TO_PARITY[p1]
    p2 = LABEL_TO_PARITY[p2]
    return PARITY_TO_LABEL[(p1[0] * p2[0] * 2 + p1[1] * p2[1])]


class SelfInteractionSpinLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        max_way: int,
        output_dim: int = 10,
        bias: bool = True,
    ) -> None:
        super().__init__()
        # only the way 0 can have bias
        self.linear_list = nn.ModuleList(
            [
                nn.Linear(input_dim, output_dim, bias=(way == 0 and bias))
                for way in range(max_way + 1)
            ]
        )
        self.linear_o_scalar = nn.Linear(input_dim, output_dim, bias=False)

    def forward(
        self,
        input_tensors: PARITY_TENSOR,
    ) -> PARITY_TENSOR:
        output_tensors = torch.jit.annotate(PARITY_TENSOR, {})
        for way, linear in enumerate(self.linear_list):
            if way in input_tensors:
                if way not in output_tensors:
                    output_tensors[way] = torch.jit.annotate(
                        Dict[str, torch.Tensor], {}
                    )
                for parity in input_tensors[way]:
                    if way == 0 and parity != "ee":
                        output_tensors[way][parity] = self.linear_o_scalar(
                            input_tensors[way][parity]
                        )
                    else:
                        # swap channel axis and the last dim axis
                        input_tensor = torch.transpose(
                            input_tensors[way][parity], 1, -1
                        )
                        output_tensor = linear(input_tensor)
                        output_tensors[way][parity] = torch.transpose(
                            output_tensor, 1, -1
                        )
        return output_tensors


class TensorProductSpinLayer(nn.Module):

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        max_x_way: int = 2,
        max_y_way: int = 2,
        max_z_way: int = 2,
    ) -> None:
        super().__init__()
        self.combinations = []
        self.linear_list = nn.ModuleList()
        for x_way in range(max_x_way + 1):
            for y_way in range(max_y_way + 1):
                for z_way in range(
                    abs(y_way - x_way), min(max_z_way, x_way + y_way) + 1, 2
                ):
                    self.combinations.append((x_way, y_way, z_way))
                    self.linear_list.append(
                        TensorLinear(input_dim, output_dim, bias=False)
                    )

    def forward(
        self,
        x: PARITY_TENSOR,
        y: PARITY_TENSOR,
    ) -> PARITY_TENSOR:
        output_tensors = torch.jit.annotate(PARITY_TENSOR, {})
        for i, linear in enumerate(self.linear_list):
            (x_way, y_way, z_way) = self.combinations[i]
            if z_way not in output_tensors:
                output_tensors[z_way] = torch.jit.annotate(Dict[str, torch.Tensor], {})
            if x_way in x and y_way in y:
                for p1 in x[x_way]:
                    for p2 in y[y_way]:
                        output_tensor = linear(
                            _aggregate_new(
                                x[x_way][p1], y[y_way][p2], x_way, y_way, z_way
                            )
                        )
                        p3 = parity_product(p1, p2)
                        # print(f"{x_way}{p1} x {y_way}{p2} -> {z_way}{p3}")
                        if p3 not in output_tensors[z_way]:
                            output_tensors[z_way][p3] = output_tensor
                        else:
                            output_tensors[z_way][p3] += output_tensor
        return output_tensors


class NonLinearSpinLayer(nn.Module):
    def __init__(
        self,
        max_way: int,
        input_dim: int,
        activate_fn: str = "jilu",
    ) -> None:
        super().__init__()
        self.activate_list = nn.ModuleList(
            [TensorActivateDict[activate_fn](input_dim) for _ in range(max_way + 1)]
        )

    def forward(
        self,
        input_tensors: PARITY_TENSOR,
    ) -> PARITY_TENSOR:
        output_tensors = torch.jit.annotate(PARITY_TENSOR, {})
        for way, activate in enumerate(self.activate_list):
            if way in input_tensors:
                if way not in output_tensors:
                    output_tensors[way] = torch.jit.annotate(
                        Dict[str, torch.Tensor], {}
                    )
                for parity in input_tensors[way]:
                    if way == 0 and parity != "ee":
                        # for the scalar part, we use sigmoid activation
                        output_tensors[way][parity] = (
                            torch.sigmoid(input_tensors[way][parity]) - 0.5
                        )
                    else:
                        output_tensors[way][parity] = activate(
                            input_tensors[way][parity]
                        )
        return output_tensors


def spin_res_add(t1: PARITY_TENSOR, t2: PARITY_TENSOR) -> PARITY_TENSOR:
    for k in t2:
        if k in t1:
            for p in t2[k]:
                if p in t1[k]:
                    t1[k][p] = t1[k][p] + t2[k][p]
                else:
                    t1[k][p] = t2[k][p]
        else:
            t1[k] = t2[k]
    return t1


class SOCSpinConvLayer(nn.Module):
    def __init__(
        self,
        radial_fn: RadialLayer,
        spin_radial_fn: RadialLayer,
        input_dim: int,
        output_dim: int,
        max_in_way: int = 2,
        max_r_way: int = 2,
        max_m_way: int = 2,
        max_out_way: int = 2,
    ) -> None:
        super().__init__()
        self.radial_fn = radial_fn
        self.spin_radial_fn = spin_radial_fn
        self.rbf_mixing_list = nn.ModuleList(
            [
                ElementLinear(
                    EnvPara.ELEMENTS, radial_fn.n_channel, output_dim, bias=False
                )
                for r_way in range(max_r_way + 1)
            ]
        )
        self.spin_rbf_mixing_list = nn.ModuleList(
            [
                ElementLinear(
                    EnvPara.ELEMENTS, spin_radial_fn.n_channel, output_dim, bias=False
                )
                for m_way in range(max_m_way + 1)
            ]
        )
        self.U = SelfInteractionSpinLayer(
            input_dim=input_dim, max_way=max_in_way, output_dim=output_dim
        )
        self.spin_spin_product = TensorProductLayer(
            input_dim=output_dim,
            output_dim=output_dim,
            max_x_way=max_m_way,
            max_y_way=max_m_way,
            max_z_way=max_m_way,
        )
        # self.node_r_product = TensorProductSpinLayer(
        #     input_dim=output_dim,
        #     output_dim=output_dim,
        #     max_x_way=max_in_way,
        #     max_y_way=max_r_way,
        #     max_z_way=max_out_way,
        # )
        # self.noder_spin_product = TensorProductSpinLayer(
        #     input_dim=output_dim,
        #     output_dim=output_dim,
        #     max_x_way=max_out_way,
        #     max_y_way=max_m_way,
        #     max_z_way=max_out_way,
        # )
        self.r_spin_product = TensorProductSpinLayer(
            input_dim=output_dim,
            output_dim=output_dim,
            max_x_way=max_r_way,
            max_y_way=max_m_way,
            max_z_way=max_out_way,
        )
        self.node_rspin_product = TensorProductSpinLayer(
            input_dim=output_dim,
            output_dim=output_dim,
            max_x_way=max_in_way,
            max_y_way=max_out_way,
            max_z_way=max_out_way,
        )
        self.max_in_way = max_in_way

    def forward(
        self,
        node_info: PARITY_TENSOR,
        edge_info: PARITY_TENSOR,
        batch_data: Dict[str, torch.Tensor],
    ):
        idx_i = batch_data["idx_i"]
        idx_j = batch_data["idx_j"]
        _, dij, _ = find_distances(batch_data)
        rbf_ij = self.radial_fn(dij)
        mi, _, _ = find_spin(batch_data)
        spin_rbf_i = self.spin_radial_fn(mi, batch_data)

        spin_i = torch.jit.annotate(Dict[int, torch.Tensor], {})
        spin_j = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for m_way, spin_rbf_mixing in enumerate(self.spin_rbf_mixing_list):
            spin_m = find_spin_moment(batch_data, m_way).unsqueeze(1) * expand_to(
                spin_rbf_mixing(spin_rbf_i, batch_data), n_dim=m_way + 2
            )
            spin_i[m_way] = spin_m[idx_i]
            spin_j[m_way] = spin_m[idx_j]
        spin_ = self.spin_spin_product(spin_i, spin_j)
        PARITY_TO_LABEL = ["oo", "oe", "eo", "ee"]
        spin = torch.jit.annotate(PARITY_TENSOR, {})
        for l in spin_:
            spin[l] = {PARITY_TO_LABEL[3 - (l % 2)]: spin_[l]}
        # spin[1]["ee"] = torch.cross(spin_i[1], spin_j[1], dim=-1)
        node = torch.jit.annotate(PARITY_TENSOR, {})
        for in_way in range(self.max_in_way + 1):
            if in_way not in node:
                node[in_way] = torch.jit.annotate(Dict[str, torch.Tensor], {})
            for parity in node_info[in_way]:
                node[in_way][parity] = node_info[in_way][parity][idx_j]
        node = self.U(node)

        r_ = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for r_way, rbf_mixing in enumerate(self.rbf_mixing_list):
            r_[r_way] = find_moment(batch_data, r_way).unsqueeze(1) * expand_to(
                rbf_mixing(rbf_ij, batch_data), n_dim=r_way + 2
            )
        r = torch.jit.annotate(PARITY_TENSOR, {})
        for l in r_:
            r[l] = {PARITY_TO_LABEL[3 - (l % 2) * 2]: r_[l]}
        # noder = self.node_r_product(node, r)
        # return self.noder_spin_product(noder, spin)
        r_spin = self.r_spin_product(r, spin)
        return self.node_rspin_product(node, r_spin)


class SOCSpinMiaoBlock(nn.Module):
    def __init__(
        self,
        radial_fn: RadialLayer,
        spin_radial_fn: RadialLayer,
        max_r_way: int,
        max_in_way: int,
        max_out_way: int,
        input_dim: int,
        output_dim: int,
        norm_factor: float = 1.0,
        activate_fn: str = "silu",
        max_m_way: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.graph_conv = SOCSpinConvLayer(
            radial_fn=radial_fn,
            spin_radial_fn=spin_radial_fn,
            input_dim=input_dim,
            output_dim=output_dim,
            max_in_way=max_in_way,
            max_out_way=max_out_way,
            max_r_way=max_r_way,
            max_m_way=max_m_way,
        )
        self.self_interact = SelfInteractionSpinLayer(
            input_dim=input_dim, max_way=max_out_way, output_dim=output_dim
        )
        self.non_linear = NonLinearSpinLayer(
            activate_fn=activate_fn, max_way=max_out_way, input_dim=output_dim
        )
        self.register_buffer("norm_factor", torch.tensor(norm_factor))

    def forward(
        self,
        node_info: PARITY_TENSOR,
        edge_info: PARITY_TENSOR,
        batch_data: Dict[str, torch.Tensor],
    ) -> Tuple[PARITY_TENSOR, PARITY_TENSOR]:
        if len(batch_data["idx_i"]) > 0:
            message = self.graph_conv(
                node_info=node_info, edge_info=edge_info, batch_data=batch_data
            )
            res_info = torch.jit.annotate(PARITY_TENSOR, {})
            idx_i = batch_data["idx_i"]
            n_atoms = batch_data["atomic_number"].shape[0]
            for way in message.keys():
                if way not in res_info:
                    res_info[way] = torch.jit.annotate(Dict[str, torch.Tensor], {})
                for parity in message[way]:
                    res_info[way][parity] = (
                        _scatter_add(message[way][parity], idx_i, dim_size=n_atoms)
                        / self.norm_factor
                    )

            res_info = self.non_linear(self.self_interact(res_info))

            return spin_res_add(node_info, res_info), edge_info
        else:
            return node_info, edge_info


class SOCSpinMiaoNet(AtomicModule):

    def __init__(
        self,
        embedding_layer: EmbeddingLayer,
        radial_fn: RadialLayer,
        spin_radial_fn: RadialLayer,
        n_layers: int,
        n_spin_layers: int,
        max_r_way: List[int],
        max_m_way: List[int],
        max_out_way: List[int],
        output_dim: List[int],
        activate_fn: str = "silu",
        target_way: Dict[str, int] = {"site_energy": 0},
        mean: float = 0.0,
        std: float = 1.0,
        norm_factor: float = 1.0,
    ):
        super().__init__()

        self.register_buffer("mean", torch.tensor(mean).float())
        self.register_buffer("std", torch.tensor(std).float())
        self.embedding_layer = embedding_layer
        self.radial_fn = radial_fn
        self.target_way = target_way

        max_in_way = [0] + max_out_way[1:]
        hidden_nodes = [embedding_layer.n_channel] + output_dim
        self.en_equivalent_blocks = nn.ModuleList(
            [
                MiaoBlock(
                    activate_fn=activate_fn,
                    radial_fn=radial_fn.replicate(),
                    # Use factory method, so the radial_fn in each layer are different
                    max_r_way=max_r_way[i],
                    max_in_way=max_in_way[i],
                    max_out_way=max_out_way[i],
                    input_dim=hidden_nodes[i],
                    output_dim=hidden_nodes[i + 1],
                    norm_factor=norm_factor,
                )
                for i in range(n_layers)
            ]
        )

        self.en_equivalent_spin_blocks = nn.ModuleList(
            [
                SOCSpinMiaoBlock(
                    activate_fn=activate_fn,
                    radial_fn=radial_fn.replicate(),
                    spin_radial_fn=spin_radial_fn.replicate(),
                    # Use factory method, so the radial_fn in each layer are different
                    max_r_way=max_r_way[i + n_layers],
                    max_m_way=max_m_way[i],
                    max_in_way=max_in_way[i + n_layers],
                    max_out_way=max_out_way[i + n_layers],
                    input_dim=hidden_nodes[i + n_layers],
                    output_dim=hidden_nodes[i + n_layers + 1],
                    norm_factor=norm_factor,
                )
                for i in range(n_spin_layers)
            ]
        )
        self.readout_layer_ee = ReadoutLayer(
            n_dim=hidden_nodes[-1],
            target_way=target_way,
            activate_fn=activate_fn,
        )
        self.readout_layer_oe = ReadoutLayer(
            n_dim=hidden_nodes[-1],
            target_way=target_way,
            activate_fn=activate_fn,
        )
        self.spin_init = nn.ModuleList(
            [
                spin_radial_fn,
                nn.Linear(
                    spin_radial_fn.n_channel, hidden_nodes[n_layers], bias=False
                ),
            ]
        )

    def calculate(
        self,
        batch_data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        node_info_, edge_info_ = self.get_init_info(batch_data)

        mi, _, _ = find_spin(batch_data)
        node_info_[0] = node_info_[0] + self.spin_init[1](
            self.spin_init[0](mi, batch_data)
        )

        PARITY_TO_LABEL = ["oo", "oe", "eo", "ee"]
        node_info = torch.jit.annotate(PARITY_TENSOR, {})
        edge_info = torch.jit.annotate(PARITY_TENSOR, {})
        for l in node_info_:
            node_info[l] = {PARITY_TO_LABEL[3 - (l % 2) * 2]: node_info_[l]}

        for l in edge_info:
            edge_info[l] = {PARITY_TO_LABEL[3 - (l % 2) * 2]: edge_info_[l]}

        for en_equivalent in self.en_equivalent_spin_blocks:
            node_info, edge_info = en_equivalent(node_info, edge_info, batch_data)

        out_ee = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for l in node_info:
            if "ee" in node_info[l]:
                out_ee[l] = node_info[l]["ee"]
        output_tensors_ee = self.readout_layer_ee(out_ee, batch_data)

        # out_oe = torch.jit.annotate(Dict[int, torch.Tensor], {})
        # for l in node_info:
        #    if "oe" in node_info[l]:
        #        out_oe[l] = node_info[l]["oe"]
        # output_tensors_oe = self.readout_layer_oe(out_oe, batch_data)

        output_tensors = torch.jit.annotate(Dict[str, torch.Tensor], {})
        for key in output_tensors_ee:
            #    if key in output_tensors_oe:
            #        output_tensors[key] = output_tensors_ee[key] + output_tensors_oe[key]
            output_tensors[key] = output_tensors_ee[key]

        if "site_energy" in output_tensors:
            output_tensors["site_energy"] = (
                output_tensors["site_energy"] * self.std + self.mean
            )
        if "direct_forces" in output_tensors:
            output_tensors["direct_forces"] = output_tensors["direct_forces"] * self.std
        return output_tensors

    def get_init_info(
        self,
        batch_data: Dict[str, torch.Tensor],
    ):
        emb = self.embedding_layer(batch_data=batch_data)
        node_info = {0: emb}
        _, dij, _ = find_distances(batch_data)
        rbf = self.radial_fn(dij)
        edge_info = {0: rbf}

        for en_equivalent in self.en_equivalent_blocks:
            node_info, edge_info = en_equivalent(node_info, edge_info, batch_data)
        return node_info, edge_info
