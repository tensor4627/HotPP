import torch
from torch import nn
from typing import List, Dict, Optional
from ..utils import _scatter_add, expand_to, add_scaling, find_spin


class AtomicModule(nn.Module):

    def forward(
        self,
        batch_data: Dict[str, torch.Tensor],
        properties: Optional[List[str]] = None,
        create_graph: bool = True,
    ) -> Dict[str, torch.Tensor]:
        # Use properties=None instead of properties=['energy'] because
        # Mutable default parameters are not supported because
        # Python binds them to the function and they persist across function calls.
        if properties is None:
            properties = ["energy"]
        required_derivatives = torch.jit.annotate(List[str], [])
        if "forces" in properties:
            required_derivatives.append("coordinate")
            batch_data["coordinate"].requires_grad_()
        if "virial" in properties or "stress" in properties:
            required_derivatives.append("scaling")
            """
            batch_data["scaling"] = torch.eye(
                batch_data["n_dim"],
                dtype=batch_data["coordinate"].dtype,
                device=batch_data["coordinate"].device,
            ).repeat(batch_data["n_batch"], 1, 1)
            """
            batch_data["scaling"].requires_grad_()
            add_scaling(batch_data)
        if "magnetic_forces" in properties or "projected_fm" in properties:
            """
            # 不是，到底是对单位磁矩导还是对磁矩导啊
            """
            required_derivatives.append("spin")
            batch_data["spin"].requires_grad_()
            find_spin(batch_data)
        if "spin_torques" in properties:
            find_spin(batch_data)
            required_derivatives.append("si")
            batch_data["si"].requires_grad_()
        output_tensors = self.calculate(batch_data)
        #######################################
        if "descriptor" in properties:
            batch_data["descriptor"] = output_tensors["node_info"]
        if "dipole" in output_tensors:
            batch_data["dipole_p"] = _scatter_add(
                output_tensors["dipole"], batch_data["batch"]
            )
        if "polar_diag" in output_tensors:
            polar_diag = _scatter_add(output_tensors["polar_diag"], batch_data["batch"])
            polar_off_diagonal = _scatter_add(
                output_tensors["polar_off_diagonal"], batch_data["batch"]
            )
            polar = polar_off_diagonal + polar_off_diagonal.transpose(1, 2)
            polar[:, 0, 0] += polar_diag
            polar[:, 1, 1] += polar_diag
            polar[:, 2, 2] += polar_diag
            batch_data["polarizability_p"] = polar
        if "peratom_tensor_diag" in output_tensors:
            polar = output_tensors["peratom_tensor_offdiag"]
            polar[:, [0, 1, 2], [0, 1, 2]] += output_tensors["peratom_tensor_diag"][
                :, None
            ]
            batch_data["peratom_tensor_p"] = polar
        if "l3_tensor_diag" in output_tensors:
            polar_diag = _scatter_add(
                output_tensors["l3_tensor_diag"], batch_data["batch"]
            )
            polar_off_diagonal = _scatter_add(
                output_tensors["l3_tensor_offdiag"], batch_data["batch"]
            )
            polar = (
                expand_to(polar_diag, 4, -1)
                * expand_to(torch.eye(3, device=polar_diag.device), 4, 0)
                + polar_off_diagonal
            )
            polar = (
                polar
                + polar.permute(0, 1, 3, 2)
                + polar.permute(0, 2, 1, 3)
                + polar.permute(0, 2, 3, 1)
                + polar.permute(0, 3, 1, 2)
                + polar.permute(0, 3, 2, 1)
            ) / 6
            batch_data["l3_tensor_p"] = polar
        if "peratom_l3_tensor_diag" in output_tensors:
            polar_diag = output_tensors["peratom_l3_tensor_diag"]
            polar_off_diagonal = output_tensors["peratom_l3_tensor_offdiag"]
            polar = (
                expand_to(polar_diag, 4, -1)
                * expand_to(torch.eye(3, device=polar_diag.device), 4, 0)
                + polar_off_diagonal
            )
            polar = (
                polar
                + polar.permute(0, 1, 3, 2)
                + polar.permute(0, 2, 1, 3)
                + polar.permute(0, 2, 3, 1)
                + polar.permute(0, 3, 1, 2)
                + polar.permute(0, 3, 2, 1)
            ) / 6
            batch_data["peratom_l3_tensor_p"] = polar
        if "site_energy" in output_tensors:
            site_energy = output_tensors["site_energy"]
        #######################################
        # for torch.jit.script
        else:
            site_energy = batch_data["n_atoms"]
        if "direct_forces" in output_tensors:
            batch_data["direct_forces_p"] = output_tensors["direct_forces"]
        if ("site_energy" in properties) or ("energies" in properties):
            batch_data["site_energy_p"] = site_energy
        if "energy" in properties:
            if "energy_lr" in batch_data:
                # print("是人吗############", batch_data.keys())
                batch_data["energy_p"] = batch_data["energy_lr"] + _scatter_add(site_energy, batch_data["batch"])
            else:
                batch_data["energy_p"] = _scatter_add(site_energy, batch_data["batch"])
        if len(required_derivatives) > 0:
            grads = torch.autograd.grad(
                [batch_data["energy_p"].sum()],
                [batch_data[prop] for prop in required_derivatives],
                retain_graph=True,
                create_graph=create_graph,
            )
        #######################################
        # for torch.jit.script
        else:
            grads = torch.jit.annotate(List[Optional[torch.Tensor]], [])
        #######################################
        if "forces" in properties:
            #######################################
            # for torch.jit.script
            dE_dr = grads[required_derivatives.index("coordinate")]
            if dE_dr is not None:
                batch_data["forces_p"] = -dE_dr
            #######################################
        if "virial" in properties or "stress" in properties:
            #######################################
            # for torch.jit.script
            dE_dl = grads[required_derivatives.index("scaling")]
            if dE_dl is not None:
                if "virial" in properties:
                    batch_data["virial_p"] = -dE_dl
                if "stress" in properties:
                    batch_data["stress_p"] = dE_dl / batch_data["volume"][:, None, None]
            #######################################
        if "magnetic_forces" in properties or "projected_fm" in properties:
            # dE_dS = grads[required_derivatives.index("si")]
            dE_dS = grads[required_derivatives.index("spin")]
            if dE_dS is not None:
                batch_data["magnetic_forces_p"] = -dE_dS
                si = batch_data["si"].detach()
                batch_data["projected_fm_p"] = dE_dS - torch.sum(dE_dS * si, dim=1, keepdim=True) * si
        if "spin_torques" in properties:
            dE_ds = grads[required_derivatives.index("si")]
            if dE_ds is not None:
                batch_data["spin_torques_p"] = -dE_ds
        return batch_data

    def calculate(self):
        raise NotImplementedError(f"{self.__class__.__name__} must have 'calculate'!")


# Only support energy model now!
class MultiAtomicModule(AtomicModule):
    def __init__(self, models: Dict[str, AtomicModule]) -> None:
        super().__init__()
        self.target_way = None
        for name, model in models.items():
            if self.target_way is None:
                self.target_way = model.target_way
            # assert (
            #     self.target_way == model.target_way
            # ), f"{name} target way {model.target_way} is different from {self.target_way}"
        self.models = nn.ModuleDict(models)

    def calculate(
        self,
        batch_data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        output_tensors = {}
        n_atoms = len(batch_data["atomic_number"])
        n_dim = batch_data["coordinate"].shape[1]
        device = batch_data["coordinate"].device
        if "site_energy" in self.target_way:
            output_tensors["site_energy"] = torch.zeros(
                (n_atoms), dtype=batch_data["coordinate"].dtype, device=device
            )

        #######################################
        if 'charge' in self.target_way:
            output_tensors['charge'] = torch.zeros((n_atoms), dtype=batch_data['coordinate'].dtype, device=device)
        if 'dipole_pme' in self.target_way:
            output_tensors['dipole_pme'] = torch.zeros((n_atoms, n_dim), dtype=batch_data['coordinate'].dtype, device=device)
        #######################################

        if "direct_forces" in self.target_way:
            output_tensors["direct_forces"] = torch.zeros(
                (n_atoms, n_dim), dtype=batch_data["coordinate"].dtype, device=device
            )
        if "dipole" in self.target_way:
            output_tensors["dipole"] = torch.zeros(
                (n_atoms, n_dim), dtype=batch_data["coordinate"].dtype, device=device
            )
        if "polar_diag" in self.target_way:
            output_tensors["polar_diag"] = torch.zeros(
                (n_atoms), dtype=batch_data["coordinate"].dtype, device=device
            )
            output_tensors["polar_off_diagonal"] = torch.zeros(
                (n_atoms, n_dim, n_dim),
                dtype=batch_data["coordinate"].dtype,
                device=device,
            )
        if "peratom_tensor_diag" in self.target_way:
            output_tensors["peratom_tensor_diag"] = torch.zeros(
                (n_atoms), dtype=batch_data["coordinate"].dtype, device=device
            )
            output_tensors["peratom_tensor_offdiag"] = torch.zeros(
                (n_atoms, n_dim, n_dim),
                dtype=batch_data["coordinate"].dtype,
                device=device,
            )
        if "l3_tensor_diag" in self.target_way:
            output_tensors["l3_tensor_diag"] = torch.zeros(
                (n_atoms, n_dim), dtype=batch_data["coordinate"].dtype, device=device
            )
            output_tensors["l3_tensor_offdiag"] = torch.zeros(
                (n_atoms, n_dim, n_dim, n_dim),
                dtype=batch_data["coordinate"].dtype,
                device=device,
            )
        if "peratom_l3_tensor_diag" in self.target_way:
            output_tensors["peratom_l3_tensor_diag"] = torch.zeros(
                (n_atoms, n_dim), dtype=batch_data["coordinate"].dtype, device=device
            )
            output_tensors["peratom_l3_tensor_offdiag"] = torch.zeros(
                (n_atoms, n_dim, n_dim, n_dim),
                dtype=batch_data["coordinate"].dtype,
                device=device,
            )

        output_tensors["node_info"] = torch.empty(
            (n_atoms, 0),
            dtype=batch_data["coordinate"].dtype,
            device=device,
        )

        for name, model in self.models.items():
            output_tensors_ = model.calculate(batch_data)
            for target in self.target_way:
                if target in ['charge', 'dipole_pme'] and 'ground_energy' in name:
                    continue
                output_tensors[target] += output_tensors_[target]
            if "node_info" in output_tensors_:
                output_tensors["node_info"] = torch.cat(
                    [output_tensors["node_info"], output_tensors_["node_info"]], dim=1
                )
        return output_tensors
