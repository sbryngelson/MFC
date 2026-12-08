# Constant-pressure ignition delays of stoichiometric H2 in the vitiated air of case.py: Cantera's h2o2.yaml vs the full
# Burke et al. (2012) file (burke.yaml, not included) vs its 9-species pruning burke9.yaml.
import cantera as ct
import numpy as np


def tau(mech, T, p, phi=1.0):
    g = ct.Solution(mech)
    air = "O2:0.21, N2:0.69, H2O:0.10"
    g.set_equivalence_ratio(phi, "H2:1", air)
    g.TP = T, p
    r = ct.IdealGasConstPressureReactor(g, clone=False)
    net = ct.ReactorNet([r])
    t, Tl = [], []
    while net.time < 0.05:
        net.step()
        t.append(net.time)
        Tl.append(r.T)
        if r.T > T + 400:
            break
    t, Tl = np.array(t), np.array(Tl)
    if Tl[-1] < T + 400:
        return np.inf
    i = np.argmax(np.gradient(Tl, t))
    return t[i]


print(f"{'T [K]':>6} {'p [kPa]':>8} {'h2o2 [us]':>11} {'Burke [us]':>11} {'ratio':>6}")
for p in (80e3, 200e3):
    for T in (900, 950, 1000, 1100, 1200, 1400):
        a, b = tau("h2o2.yaml", T, p), tau("burke.yaml", T, p)
        b9 = tau("burke9.yaml", T, p)
        print(f"{T:6d} {p/1e3:8.0f} {a*1e6:11.1f} {b*1e6:11.1f} {a/b:6.2f} {b9*1e6:9.1f}")
