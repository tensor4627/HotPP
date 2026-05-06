# https://www.lammps.org/workshops/Aug17/pdf/tranchida.pdf

import numpy as np
from ase import Atoms
from hotpp.data.utils import atoms_collate_fn, AtomsDataset
from typing import Dict
import types
from ase.io import read, write
import torch
from copy import deepcopy
from datetime import datetime
import cupy as cp
from ase.data import atomic_numbers


kb = 8.617333262145e-5  # Boltzmann constant [eV/K]
hplanck = 4.13566733e-3  # [eV*ps]
hbar = hplanck / (2 * np.pi)  # [eV*ps]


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
    model = torch.jit.script(model)
    # model = torch.jit.freeze(model)
    # model = torch.jit.optimize_for_inference(model)
    # model = torch.jit.load("old.pt").cuda()
    return model


class SpinDynamics:

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
        log_interval: int = 10,
        save_interval: int = 10,
        static_properties: list = ["energy"],
    ):
        self.model = torch.load(model, map_location=device, weights_only=False)
        self.device = device
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.static_properties = static_properties
        self.step = 0

    def set_atoms(self, atoms: Atoms):
        self.atoms = atoms
        self.batch_data = self.get_batch_data(atoms)
        self.fixed_model = fix_init_info(self.model, self.batch_data)
        self.spins = cp.array(atoms.info["spin"])
        self.results = {"energy": 0.0, "spin_torques": cp.zeros_like(self.spins)}

    def get_batch_data(self, atoms: Atoms) -> Dict[str, torch.Tensor]:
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

    def calculate(self, spins):
        self.batch_data["spin"] = torch.from_dlpack(spins).to(torch.float32)
        results = self.fixed_model(
            self.batch_data, ["energy", "spin_torques"], create_graph=False
        )
        self.results["energy"] = float(results["energy_p"].detach().cpu()[0])
        self.results["spin_torques"] = cp.from_dlpack(
            results["spin_torques_p"].detach()
        ).astype(cp.float64)

    def advance_spin_step(self, omega, dt):
        spins = self.spins
        omega_norm2 = cp.sum(omega**2, axis=1, keepdims=True)
        omega_spins = cp.sum(spins * omega, axis=1, keepdims=True)
        # Cayley transform
        spins = (
            spins
            + cp.cross(omega, spins) * dt
            + (omega * omega_spins - 0.5 * spins * omega_norm2) * 0.5 * dt**2
        )
        spins = spins / (1 + 0.25 * omega_norm2 * dt**2)
        self.spins = spins

    def one_step(self):
        self.calc_omega()
        dt = self.evaluate_dt()
        self.advance_spin_step(self.omega, dt)

    def calc_omega(self):
        raise NotImplementedError("我缺的calc_omega这一块谁给我补啊")

    def evaluate_dt(self):
        raise NotImplementedError("我缺的evaluate_dt这一块谁给我补啊")

    def converged(self):
        return False

    def run(self, n_steps: int):
        content = f"{'TIME':^9}|{'STEP':^9}"
        for prop in self.static_properties:
            content += f"|{prop:^14}"
        print(content)
        while self.step < n_steps and not self.converged():
            self.one_step()
            self.step += 1
            if self.step % self.log_interval == 0:
                self.log()
            if self.step % self.save_interval == 0:
                self.save()

    def log(self):
        content = f"{datetime.now().strftime('%H:%M:%S')} | {self.step:6d}  "
        for prop in self.static_properties:
            content += self.get_property(prop)
        print(content)

    def get_property(self, prop: str) -> str:
        if prop == "energy":
            value = self.results["energy"]
            return f"| {value:^12.6f} "
        elif "spin_norm_" in prop:
            symbol = prop.split("_")[-1]
            idx = np.where(self.atoms.get_atomic_numbers() == atomic_numbers[symbol])
            value = cp.linalg.norm(self.spins[idx], axis=1)
            return f"| {np.mean(value):^12.4f} "
        elif "spinz_" in prop:
            symbol = prop.split("_")[-1]
            idx = np.where(self.atoms.get_atomic_numbers() == atomic_numbers[symbol])
            value = self.spins[idx, 2]
            return f"| {np.mean(value):^12.4f} "
        else:
            raise ValueError(f"Unknown property: {prop}")

    def save(self):
        atoms = self.atoms.copy()
        atoms.info = {"step": self.step}
        atoms.new_array("force", self.spins.get())
        write(f"spins.extxyz", atoms, append=True, format="extxyz")


class SpinNVT(SpinDynamics):
    def __init__(
        self,
        model,
        T,
        device="cpu",
        log_interval=10,
        save_interval=10,
        dt=0.001,
        static_properties=["energy"],
        alpha_t=0.1,
    ):
        super().__init__(model, device, log_interval, save_interval, static_properties)
        self.alpha_t = 0.1
        self.dt = dt
        self.T = T
        self.sigma = np.sqrt(2 * alpha_t * kb * T / (dt * hbar))

    def calc_omega(self):
        spins = self.spins
        self.calculate(spins)
        omega = self.results["spin_torques"] / hbar
        noise = self.sigma * cp.random.randn(len(spins), 3)
        self.omega = (omega + noise - self.alpha_t * cp.cross(omega, spins)) / (
            1 + self.alpha_t**2
        )

    def evaluate_dt(self):
        return self.dt


class SpinMinimize(SpinDynamics):

    def calc_omega(self):
        spins = self.spins
        self.calculate(spins)
        omega = self.results["spin_torques"] / hbar
        self.omega = -cp.cross(omega, spins)

    def run(self, n_steps: int, fmax=1e-3):
        self.fmax = fmax
        super().run(n_steps)

    def converged(self):
        if (
            self.step > 0
            and cp.linalg.norm(self.results["spin_torques"], axis=1).max() < self.fmax
        ):
            print("Converged!")
            return True
        return False

    def evaluate_dt(self):
        max_omega = cp.max(cp.linalg.norm(self.omega, axis=1))
        return 2 * cp.pi / (10 * max_omega)


T = 0
dt = 0.001
log_interval = 100
save_interval = 5
static_properties = ["energy", "spinz_Cr", "spin_norm_Cr"]

dyn = SpinNVT(
    "best.pt",
    device="cuda",
    dt=dt,
    T=T,
    log_interval=log_interval,
    save_interval=save_interval,
    static_properties=static_properties,
)
dyn = SpinMinimize(
    "best.pt",
    device="cuda",
    log_interval=log_interval,
    save_interval=save_interval,
    static_properties=static_properties,
)
atoms = read("init-800.xyz")
print(atoms)
spin_norm = np.array(
    [3.0 if s == "Cr" else 0.001 for s in atoms.get_chemical_symbols()]
)
spins = np.random.randn(len(atoms), 3)
# spins = np.zeros((len(atoms), 3), dtype=float)
# spins[:, 2] = 1.0
# spins[0] = np.array([0.0, 1.0, 0.0])
atoms.info["spin"] = spins / np.linalg.norm(spins, axis=1)[:, None] * spin_norm[:, None]
dyn.set_atoms(atoms)
dyn.run(2000)
