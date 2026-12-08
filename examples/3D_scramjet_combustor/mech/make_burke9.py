# Prune the Burke et al. (2012) H2/O2 mechanism (Int. J. Chem. Kinet. 44, 444-474; Cantera YAML, e.g. PelePhysics'
# BurkeDryer) to the 9 species of H2-air: drops Ar, He, CO, CO2 and their collider reactions. Writes burke9.yaml.
# Ignition delays are unchanged from the full file (see ign.py).
import cantera as ct

full = ct.Solution("burke.yaml")
keep = ["H", "H2", "O", "OH", "H2O", "O2", "HO2", "H2O2", "N2"]
sp = [full.species(n) for n in keep]
import re

rx = [r for r in full.reactions() if all(s in keep for s in {**r.reactants, **r.products}) and not re.search(r"\b(AR|HE|CO|CO2)\b", r.equation)]
for r in rx:
    tb = getattr(r, "third_body", None)
    if tb is not None and tb.efficiencies:
        tb.efficiencies = {k: v for k, v in tb.efficiencies.items() if k in keep}
g = ct.Solution(thermo="ideal-gas", kinetics="gas", transport_model="mixture-averaged", species=sp, reactions=rx)
g.write_yaml("burke9.yaml")
print(len(full.reactions()), "->", len(rx), "reactions;", g.n_species, "species")
