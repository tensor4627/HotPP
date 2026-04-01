from typing import Dict, Optional, List
import torch
from torch import nn
from .base import AtomicModule
from ..layer import EmbeddingLayer, ReadoutLayer
from ..layer.embedding import AtomicOneHot
from ..utils import _scatter_add, EnvPara
from .pme import DifferentiablePME


class LongRangeCoulomb(AtomicModule):
    """
    长程库伦能量模型
    1. 预测原子电荷
    2. 使用PME计算长程库伦能量
    """

    def __init__(
        self,
        embedding_layer: EmbeddingLayer,
        n_layers: int,
        hidden_dim: int,
        activate_fn: str = "silu",
        # PME 参数
        grid_space: float = 0.5,
        alpha: float = 0.1,
        interpolation_order: int = 4,
        self_interaction: bool = True,
        device: str = 'cpu',
    ):
        """
        Args:
            embedding_layer: 嵌入层
            n_layers: 预测电荷的MLP层数
            hidden_dim: 隐藏层维度
            activate_fn: 激活函数
            grid_space: PME网格间距
            alpha: PME alpha参数
            interpolation_order: PME插值阶数
            self_interaction: 是否计算自相互作用修正
            device: 设备
        """
        super().__init__()
        self.embedding_layer = embedding_layer
        self.target_way = {"charge": 0}
        
        # 电荷预测网络 - 使用ReadoutLayer
        self.charge_readout = ReadoutLayer(
            n_dim=embedding_layer.n_channel,
            target_way={"charge": 0},
            activate_fn=activate_fn,
        )
        
        # PME 计算器
        self.pme = DifferentiablePME(
            grid_space=grid_space,
            alpha=alpha,
            interpolation_order=interpolation_order,
            self_interaction=self_interaction,
            device=device,
        )

    def calculate(
        self,
        batch_data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        计算长程库伦能量
        
        Args:
            batch_data: 包含 coordinate, cell, n_atoms 等的数据字典
            
        Returns:
            包含 site_energy 的字典 (单位: eV)
        """
        # 1. 获取节点特征
        node_info = {0: self.embedding_layer(batch_data)}
        
        # 2. 预测电荷
        output_tensors = self.charge_readout(node_info, batch_data)
        charge = output_tensors["charge"]  # [n_atoms]
        
        # 保存预测的电荷到 batch_data 供 PME 使用
        batch_data["charge_p"] = charge
        
        # 3. 使用 PME 计算长程库伦能量
        # PME 返回的是每个 batch 的能量，需要转换成 site_energy (每个原子的能量)
        n_atoms = batch_data["atomic_number"].shape[0]
        batch = batch_data["batch"]  # 每个原子属于哪个batch
        n_batches = batch_data.get("n_batch", torch.max(batch).item() + 1)
        
        # 计算总的长程库伦能量 (每个batch)
        total_coulomb_energy = self.pme(batch_data)  # [n_batches]
        
        # 将总能量分配到各个原子
        # 使用电荷的绝对值作为权重进行分配
        charge_abs = torch.abs(charge)
        
        # 计算每个batch的总电荷绝对值
        charge_abs_sum = _scatter_add(charge_abs, batch, dim_size=n_batches)
        
        # 分配能量到每个原子
        # site_energy = 总能量 * (|q_i| / sum(|q_j|))
        site_energy = torch.zeros_like(charge)
        for i in range(n_batches):
            mask = batch == i
            if charge_abs_sum[i] > 0:
                site_energy[mask] = total_coulomb_energy[i] * charge_abs[mask] / charge_abs_sum[i]
            else:
                # 如果电荷全为0，均匀分配
                n_atoms_in_batch = mask.sum()
                if n_atoms_in_batch > 0:
                    site_energy[mask] = total_coulomb_energy[i] / n_atoms_in_batch
        
        output_tensors["site_energy"] = site_energy
        
        return output_tensors
