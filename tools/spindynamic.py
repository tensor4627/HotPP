# https://www.lammps.org/workshops/Aug17/pdf/tranchida.pdf

import numpy as np
from ase import Atoms
from hotpp.data.utils import atoms_collate_fn, AtomsDataset
from typing import Dict
import types
from ase.io import read
import torch


kb = 8.617333262145e-5  # Boltzmann constant [eV/K]
hplanck = 4.13566733e-3  # [eV*ps]
hbar = hplanck / (2 * np.pi)  # [eV*ps]


class SpinDynamics:

    @staticmethod
    def fix_init_info(model, batch_data):
        with torch.no_grad():
            node_info, edge_info = model.models["main"].get_init_info(batch_data)

        def get_fixed_init_info(
            self,
            batch_data: Dict[str, torch.Tensor],
        ):
            return node_info, edge_info

        model.models["main"].get_init_info = types.MethodType(
            get_fixed_init_info, model.models["main"]
        )

    def __init__(self, model, device, log_interval=10, alpha_t=0.1, dt=0.001, T=300):
        self.model = torch.load(model, map_location=device, weights_only=False)
        self.device = device
        self.log_interval = log_interval
        self.alpha_t = alpha_t
        self.dt = dt
        self.sigma = np.sqrt(2 * alpha_t * kb * T / (dt * hbar))

    def set_atoms(self, atoms):
        self.atoms = atoms
        self.batch_data = self.get_batch_data(atoms)
        self.fixed_model = self.fix_init_info(self.model, self.batch_data)

    def get_batch_data(self, atoms):
        data = AtomsDataset.atoms_to_data(
            atoms,
            cutoff=float(self.model.cutoff),
            spin=True,
        )
        batch_data = atoms_collate_fn([data])

        for key in batch_data:
            if torch.is_tensor(batch_data[key]):
                batch_data[key] = batch_data[key].to(self.device)

        return batch_data

    def get_spin_torque(self, spins):
        self.batch_data["spins"] = torch.tensor(
            spins, device=self.device, dtype=torch.float32
        )
        spin_torques = (
            self.model(self.batch_data, ["spin_torques"], create_graph=False)[
                "spin_torques_p"
            ]
            .detach()
            .cpu()
            .numpy()
        )
        return spin_torques

    def one_step(self, dt):
        alpha_t = self.alpha_t
        spins = self.spins
        omega = self.get_spin_torque(spins) / hbar

        noise = self.sigma * np.random.randn(3)

        omega = (omega + noise - alpha_t * np.cross(omega, spins)) / (1 + alpha_t**2)
        omega_norm2 = np.sum(omega**2, axis=1, keepdims=True)
        omega_spins = np.sum(spins * omega, axis=1, keepdims=True)

        # Cayley transform
        spins = (
            spins
            + np.cross(omega, spins) * dt
            + (omega * omega_spins - 0.5 * spins * omega_norm2) * 0.5 * dt**2
        )
        spins = spins / (1 + 0.25 * omega_norm2 * dt**2)
        self.spins = spins

    def run(self, n_steps):
        for step in range(n_steps):
            self.one_step()
            if step % self.log_interval == 0:
                self.log()

    def log(self):
        print(np.mean(self.spins[:, 2]))
