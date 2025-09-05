import torch
from hotpp.model import GroundEnergy
from hotpp.model.base import MultiAtomicModule


m1 = torch.load("based.pt")
m2 = torch.load("delta.pt")

assert (
    m1.cutoff == m2.cutoff
), "Cutoff for two models must be the same (maybe can be different in future)"
assert torch.equal(
    m1.all_elements, m2.all_elements
), "Atomic numbers for two models must be the same"
atomic_numbers = m1.all_elements.tolist()
ground_energy = (
    m1.models["ground_energy"].ground_energy + m2.models["ground_energy"].ground_energy
).tolist()
g3 = GroundEnergy(atomic_numbers, ground_energy)
m3 = MultiAtomicModule(
    {"ground_energy": g3, "base": m1.models["main"], "delta": m2.models["main"]}
)
m3.register_buffer("all_elements", m1.all_elements)
m3.register_buffer("cutoff", m1.cutoff)
torch.save(m3, "merged.pt")
