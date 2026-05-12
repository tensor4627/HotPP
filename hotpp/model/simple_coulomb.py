from typing import Dict, Optional
import torch
from torch import nn
from .miao import MiaoNet
from ..layer import EmbeddingLayer, ReadoutLayer
from ..utils import _scatter_add, find_distances
from .ewald import Ewald


class SimpleCoulomb(MiaoNet):
    """
    简单库伦能量模型（无周期体系）
    1. 预测原子电荷
    2. 直接计算每对原子的库伦相互作用: E = sum_{i<j} q_i * q_j / r_{ij}

    适用于小分子等非周期体系，用于测试和验证
    """
    def __init__(self, embedding_layer, radial_fn, n_layers, max_r_way, max_out_way, output_dim, activate_fn = "silu", target_way = ..., mean = 0, std = 1, norm_factor = 1):
        super().__init__(embedding_layer, radial_fn, n_layers, max_r_way, max_out_way, output_dim, activate_fn, target_way, mean, std, norm_factor)
        self.ewald = Ewald(
                 dl=1.0,
                 sigma=1.0,              
                 exponent=1,
                 compute_field=False,
                 remove_self_interaction=True,
            )
        
    def calculate(
        self,
        batch_data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        device = batch_data["coordinate"].device
        dtype = batch_data["coordinate"].dtype
        node_info, edge_info = self.get_init_info(batch_data)
        for en_equivalent in self.en_equivalent_blocks:
            node_info, edge_info = en_equivalent(node_info, edge_info, batch_data)
        output_tensors = self.readout_layer(node_info, batch_data)

        charge = output_tensors["site_energy"]  # [n_atoms]

        # 保存预测的电荷
        batch_data["charge_p"] = charge
        print("charge!!!", charge)
    def calculate(
        self,
        batch_data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        device = batch_data["coordinate"].device
        dtype = batch_data["coordinate"].dtype
        
        node_info, edge_info = self.get_init_info(batch_data)
        for en_equivalent in self.en_equivalent_blocks:
            node_info, edge_info = en_equivalent(node_info, edge_info, batch_data)
        output_tensors = self.readout_layer(node_info, batch_data)

        charge = output_tensors["site_energy"]  # [n_atoms]

        # 保存预测的电荷
        batch_data["charge_p"] = charge
        print("charge!!!", charge)
        # batch_data["energy_p"] = self.compute_potential_triclinic(batch_data)
        # 库伦常数: 1/(4*pi*epsilon_0) = 14.3996 eV * Angstrom / e^2
        # coulomb_const = 14.3996
        
        # n_atoms = batch_data["atomic_number"].shape[0]
        # site_energy = torch.zeros(n_atoms, dtype=dtype, device=device)
        
        # split = [0] + list(torch.cumsum(batch_data["n_atoms"], dim=0))

        # for i in range(len(split) - 1):
        #     r_raw = batch_data["coordinate"][split[i] : split[i + 1]]
        #     charge_batch = charge[split[i] : split[i + 1]]
        #     n_batch_atoms = r_raw.shape[0]
            
        #     if n_batch_atoms < 2:
        #         continue

        #     # 计算所有原子对之间的距离
        #     # coords_i: [n_batch_atoms, 1, 3], coords_j: [1, n_batch_atoms, 3]
        #     coords_i = r_raw.unsqueeze(1)  # [n_batch_atoms, 1, 3]
        #     coords_j = r_raw.unsqueeze(0)  # [1, n_batch_atoms, 3]

        #     # 距离向量 [n_batch_atoms, n_batch_atoms, 3]
        #     dist_vec = coords_i - coords_j

        #     # 距离矩阵 [n_batch_atoms, n_batch_atoms]
        #     dist_matrix = torch.norm(dist_vec, dim=-1)

        #     # 电荷外积: q_i * q_j [n_batch_atoms, n_batch_atoms]
        #     charge_i = charge_batch.unsqueeze(1)  # [n_batch_atoms, 1]
        #     charge_j = charge_batch.unsqueeze(0)  # [1, n_batch_atoms]
        #     charge_product = charge_i * charge_j  # [n_batch_atoms, n_batch_atoms]

        #     # 创建掩码排除自相互作用 (对角线) 和极小距离
        #     eye_mask = torch.eye(n_batch_atoms, dtype=torch.bool, device=device)

        #     # 避免除零：设置最小距离
        #     dist_safe = dist_matrix.clone() 
        #     dist_safe[eye_mask] = 1.0  # 对角线设为1，后续会乘以0
        #     dist_safe = torch.clamp(dist_safe, min=0.1)  # 最小距离 0.1 Angstrom

        #     # 计算每对原子的库伦能 [n_batch_atoms, n_batch_atoms]
        #     pair_energy_matrix = coulomb_const * charge_product / dist_safe
        #     pair_energy_matrix[eye_mask] = 0.0  # 自相互作用为0

        #     # 每个原子的能量 = 0.5 * sum_j E_ij (因为每对被计算了两次)
        #     batch_site_energy = 0.5 * pair_energy_matrix.sum(dim=1)

        #     # 将能量分配到原始索引
        #     indices = torch.arange(split[i], split[i + 1], device=device)
        #     site_energy[indices] = batch_site_energy
        # print("#############", output_tensors["site_energy"].shape)
        # print("#############", self.ewald.compute_potential_triclinic(batch_data).shape)
        batch_data["e_lr"] = self.ewald.compute_potential_triclinic(batch_data)
        # output_tensors["site_energy"] = self.ewald.compute_potential_triclinic(batch_data)
        return output_tensors
