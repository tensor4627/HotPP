# TODO
# resnet
# Now segment_coo have some bug in getting second-order derivative
# https://github.com/rusty1s/pytorch_scatter/issues/299
# from torch_scatter import segment_coo
# Different channel for different order?
# parameterdict cannot be scripted
# https://github.com/pytorch/pytorch/issues/128496
# parameters of Allegro ?


import torch
from torch import nn
from typing import Dict, Callable, Literal, Union, Optional, List, Tuple
from .base import RadialLayer, CutoffLayer
from .utils import ElementTypeLinear, ElementLinear, MLP, ElementMLP
from .activate import TensorActivateDict
from ..utils import (
    find_distances,
    find_moment,
    _scatter_add,
    _aggregate,
    expand_to,
    TensorAggregateOP,
    _aggregate_new,
    EnvPara,
)


# input_tensors be like:
#   0: [n_atoms, n_channel]
#   1: [n_atoms, n_channel, n_dim]
#   2: [n_atoms, n_channel, n_dim, n_dim]
#   .....
# coordinate: [n_atoms, n_dim]

__all__ = [
    "TensorLinear",
    "SelfInteractionLayer",
    "NonLinearLayer",
    "MultiBodyLayer",
]


class TensorLinear(nn.Module):
    """
    Linear layer for tensors with shape [n_batch, n_channel, n_dim, n_dim, ...]
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)

    def forward(
        self,
        input_tensor: torch.Tensor,  # [n_batch, n_channel, n_dim, n_dim, ...]
    ):
        input_tensor = torch.transpose(input_tensor, 1, -1)
        output_tensor = self.linear(input_tensor)
        output_tensor = torch.transpose(output_tensor, 1, -1)
        return output_tensor


class ElementTensorLinear(ElementTypeLinear):
    """
    Linear layer for tensors with shape [n_atoms/n_edges, n_channel, n_dim, n_dim, ...]
    """

    def forward(
        self,
        input_features: torch.Tensor,
        batch_data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        idx = self.get_indices(input_features, batch_data)
        output_features = torch.einsum(
            "bij,bi...->bj...", self.weights[idx], input_features
        )
        if self.bias is not None:
            return output_features + expand_to(
                self.bias[idx], n_dim=len(output_features.shape)
            )
        return output_features


class SelfInteractionLayer(nn.Module):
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

    def forward(
        self,
        input_tensors: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        output_tensors = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for way, linear in enumerate(self.linear_list):
            if way in input_tensors:
                # swap channel axis and the last dim axis
                input_tensor = torch.transpose(input_tensors[way], 1, -1)
                output_tensor = linear(input_tensor)
                output_tensors[way] = torch.transpose(output_tensor, 1, -1)
        return output_tensors


# TODO: cat different way together and use Linear layer to got factor of every channel
class NonLinearLayer(nn.Module):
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
        input_tensors: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        output_tensors = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for way, activate in enumerate(self.activate_list):
            if way in input_tensors:
                output_tensors[way] = activate(input_tensors[way])
        return output_tensors


# TODO: test two methods:
# for different path to the same l (l1, l2 -> l and l3, l4 -> l), use coefficient or a large linear layer
# number parameters: n_path vs. n_path * n_channel * n_channel
class TensorProductLayer(nn.Module):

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
        x: Dict[int, torch.Tensor],
        y: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        output_tensors = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for i, linear in enumerate(self.linear_list):
            (x_way, y_way, z_way) = self.combinations[i]
            if x_way in x and y_way in y:
                output_tensor = linear(
                    _aggregate_new(x[x_way], y[y_way], x_way, y_way, z_way)
                )
                if z_way not in output_tensors:
                    output_tensors[z_way] = output_tensor
                else:
                    output_tensors[z_way] += output_tensor
        return output_tensors


# TODO
# Test allowing higher order such as (2, 2) -> 4, (4, 2) -> 2 ?
class MultiBodyLayer(nn.Module):
    """
    Node operation:
    mix h_i^l for different l
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        max_n_body: int = 3,
        max_way: int = 2,
    ) -> None:
        super().__init__()
        self.max_n_body = max_n_body
        self.max_way = max_way
        n_body_tensors = [[1] * (max_way + 1)]
        for n in range(max_n_body - 1):
            self.combinations = []
            n_body_tensors.append([0] * (max_way + 1))
            for way1 in range(max_way + 1):
                for way2 in range(way1, max_way + 1):
                    for way3 in range(
                        abs(way2 - way1), min(max_way, way1 + way2) + 1, 2
                    ):
                        n_body_tensors[n + 1][way3] += n_body_tensors[n][way1]
                        self.combinations.append((way1, way2, way3))

        self.linear_list = nn.ModuleList(
            [
                TensorLinear(
                    input_dim
                    * sum([n_body_tensors[n][way] for n in range(max_n_body)]),
                    output_dim,
                    bias=(way == 0),
                )
                for way in range(max_way + 1)
            ]
        )

    def forward(
        self,
        input_tensors: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        output_tensors = {}
        n_body_tensors = {0: {way: [input_tensors[way]] for way in input_tensors}}
        for n in range(self.max_n_body - 1):
            n_body_tensors[n + 1] = {way: [] for way in range(self.max_way + 1)}
            for way1, way2, way3 in self.combinations:
                for tensor in n_body_tensors[n][way1]:
                    n_body_tensors[n + 1][way3].append(
                        _aggregate_new(tensor, input_tensors[way2], way1, way2, way3)
                        # TensorAggregateOP.oplist[(way1, way2, way3)](tensor,
                        #                                              input_tensors[way2],
                        #                                              way1,
                        #                                              way2,
                        #                                              way3)
                    )
        for way, linear in enumerate(self.linear_list):
            tensor = torch.cat(
                [t for n in range(self.max_n_body) for t in n_body_tensors[n][way]],
                dim=1,
            )  # nb, nc*n, nd, nd, ...
            output_tensors[way] = linear(tensor)
        return output_tensors


class GraphConvLayer(nn.Module):
    def __init__(
        self,
        radial_fn: RadialLayer,
        cutoff_fn: CutoffLayer,
        input_dim: int,
        output_dim: int,
        max_in_way: int = 2,
        max_r_way: int = 2,
        max_out_way: int = 2,
    ) -> None:
        """Graph convolution layer

        Args:
            radial_fn (RadialLayer): rdf
            input_dim (int): number of input channel
            output_dim (int): number of output channel
            max_in_way (int, optional): max order of input tensors. Defaults to 2.
            max_r_way (int, optional): max order of filter tensors. Defaults to 2.
            max_out_way (int, optional): max order of output tensors. Defaults to 2.
            mode ('node_j' or 'node_edge', optional):
                'node_j' use node_info['idx_j'] only.
                'node_edge' use node_info['idx_i'] | node_info['idx_j'] | edge_info.
                Defaults to 'node_j'.
        """
        super().__init__()
        self.conv_mode = EnvPara.CONV_MODE
        self.radial_fn = radial_fn
        self.cutoff_fn = cutoff_fn
        rbf_mixing_list = []
        for r_way in range(max_r_way + 1):
            rbf_mixing_list.append(
                ElementLinear(
                    EnvPara.ELEMENTS, radial_fn.n_channel, output_dim, bias=False
                )
            )

        self.rbf_mixing_list = nn.ModuleList(rbf_mixing_list)

        if self.conv_mode == "node_j":
            self.U = SelfInteractionLayer(
                input_dim=input_dim,
                max_way=max_in_way,
                output_dim=output_dim,
            )
        elif self.conv_mode == "node_edge":
            self.U = SelfInteractionLayer(
                input_dim=input_dim * 3,
                max_way=max_in_way,
                output_dim=output_dim,
            )
        self.tensor_product = TensorProductLayer(
            input_dim=output_dim,
            output_dim=output_dim,
            max_x_way=max_in_way,
            max_y_way=max_r_way,
            max_z_way=max_out_way,
        )
        self.max_in_way = max_in_way
        self.max_r_way = max_r_way

    def forward(
        self,
        node_info: Dict[int, torch.Tensor],
        edge_info: Dict[int, torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
    ):
        idx_i = batch_data["idx_i"]
        idx_j = batch_data["idx_j"]
        _, dij, _ = find_distances(batch_data)
        rbf_ij = self.radial_fn(dij)
        cut_ij = self.cutoff_fn(dij)
        x = torch.jit.annotate(Dict[int, torch.Tensor], {})
        y = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for in_way in range(self.max_in_way + 1):
            if self.conv_mode == "node_j":
                x[in_way] = node_info[in_way][idx_j]
            elif self.conv_mode == "node_edge":
                x[in_way] = torch.cat(
                    [
                        node_info[in_way][idx_i],
                        node_info[in_way][idx_j],
                        edge_info[in_way] * expand_to(cut_ij, in_way + 2),
                    ],
                    dim=1,
                )
        x = self.U(x)

        for r_way, rbf_mixing in enumerate(self.rbf_mixing_list):
            fn = rbf_mixing(rbf_ij, batch_data)
            y[r_way] = find_moment(batch_data, r_way).unsqueeze(1) * expand_to(
                fn, n_dim=r_way + 2
            )

        return self.tensor_product(x, y)


class AllegroGraphConvLayer(nn.Module):
    """
    Replace f(r_ij) by f(e^0_ij) similar to Allegro
    Musaelian, A. et al.
    Learning local equivariant representations for large-scale atomistic dynamics.
    Nat Commun 14, 579 (2023).
    """

    def __init__(
        self,
        cutoff_fn: CutoffLayer,
        input_dim: int,
        output_dim: int,
        max_in_way: int = 2,
        max_r_way: int = 2,
        max_out_way: int = 2,
    ) -> None:
        """Graph convolution layer

        Args:
            radial_fn (RadialLayer): rdf
            input_dim (int): number of input channel
            output_dim (int): number of output channel
            max_in_way (int, optional): max order of input tensors. Defaults to 2.
            max_r_way (int, optional): max order of filter tensors. Defaults to 2.
            max_out_way (int, optional): max order of output tensors. Defaults to 2.
            mode ('node_j' or 'node_edge', optional):
                'node_j' use node_info['idx_j'] only.
                'node_edge' use node_info['idx_i'] | node_info['idx_j'] | edge_info.
                Defaults to 'node_j'.
        """
        super().__init__()
        self.cutoff_fn = cutoff_fn
        self.conv_mode = EnvPara.CONV_MODE
        edge_scalar_mixing_list = []
        for r_way in range(max_r_way + 1):
            n_hidden = [input_dim, 64, output_dim]
            edge_scalar_mixing_list.append(ElementMLP(EnvPara.ELEMENTS, n_hidden))
        self.edge_scalar_mixing_list = nn.ModuleList(edge_scalar_mixing_list)

        self.U = SelfInteractionLayer(
            input_dim=input_dim, max_way=max_in_way, output_dim=output_dim
        )

        self.tensor_product = TensorProductLayer(
            input_dim=output_dim,
            output_dim=output_dim,
            max_x_way=max_in_way,
            max_y_way=max_r_way,
            max_z_way=max_out_way,
        )
        self.max_in_way = max_in_way
        self.max_r_way = max_r_way

    def forward(
        self,
        node_info: Dict[int, torch.Tensor],
        edge_info: Dict[int, torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
    ):
        idx_j = batch_data["idx_j"]
        if self.cutoff_fn is None:
            smooth_edge_scalar = edge_info[0]
        else:
            _, dij, _ = find_distances(batch_data)
            smooth_edge_scalar = edge_info[0] * self.cutoff_fn(dij).unsqueeze(1)
        x = torch.jit.annotate(Dict[int, torch.Tensor], {})
        y = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for in_way in range(self.max_in_way + 1):
            x[in_way] = node_info[in_way][idx_j]
        x = self.U(x)

        for r_way, edge_scalar_mixing in enumerate(self.edge_scalar_mixing_list):
            fn = edge_scalar_mixing(smooth_edge_scalar, batch_data)
            y[r_way] = find_moment(batch_data, r_way).unsqueeze(1) * expand_to(
                fn, n_dim=r_way + 2
            )

        return self.tensor_product(x, y)


class GraphNorm(nn.Module):
    """
    GraphNorm: A Principled Approach to Accelerating Graph Neural Network Training
    加了怎么还变垃圾了？
    """

    def __init__(
        self,
        max_way: int,
        n_channel: int,
        eps: float = 1e-3,
    ):
        super().__init__()
        self.eps = eps

        self.alpha = nn.Parameter(torch.empty(max_way + 1, n_channel))
        self.beta = nn.Parameter(torch.empty(n_channel))  # only way=0 can add bias
        self.gamma = nn.Parameter(torch.empty(max_way + 1, n_channel))

        self.reset_parameters()

    def reset_parameters(self):
        self.alpha.data.fill_(1.0)
        self.gamma.data.fill_(1.0)
        self.beta.data.fill_(0.0)

    def forward(
        self,
        input_tensors: Dict[int, torch.Tensor],
        batch: torch.Tensor,
        degree: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:

        output_tensors = {}
        for way in input_tensors:
            output_tensor = input_tensors[way]

            mean = _scatter_add(output_tensor, batch) / expand_to(degree, way + 2)
            output_tensor = output_tensor - mean[batch] * expand_to(
                self.alpha[way][None, :], way + 2
            )
            var = _scatter_add(output_tensor**2, batch) / expand_to(degree, way + 2)
            output_tensor = output_tensor / (var[batch] + self.eps).sqrt()

            output_tensor = output_tensor * expand_to(self.gamma[way][None, :], way + 2)
            if way == 0:
                output_tensor = output_tensor + self.beta[None, :]
            output_tensors[way] = output_tensor
        return output_tensors
