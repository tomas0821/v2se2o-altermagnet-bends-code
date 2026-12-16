"""S6d: (A) sheet/pocket shares of the diffusive conduction along [110];
(B) orbitally resolved T-junction counting bound.
(A) uses the 300 K constant-tau tensors of s3_diffusive.py at E_F. Along [110] the bulk longitudinal conductivity of a band is
(sxx + syy)/2. In a strip narrower than the spin-relaxation length each spin must carry no transverse current: its transverse
field follows from that condition and reduces the longitudinal current of each band by sxy^2 terms.
(B) wide limit from v2x2o_tb.wide_limit_counts; finite widths from the lead modes and transmissions in data/s2_corners.csv.
Run from the repository root: OMP_NUM_THREADS=1 python calc/s6d_orbital_bounds.py -> data/s6d_orbital_bounds.json
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v2x2o_tb as tb
import s3_diffusive as s3

ROOT = Path(__file__).resolve().parent.parent
E_F = -0.09
S = {}
M = tb.MODELS["cheng"]
# ---- A
A = {}
for dE in (-0.1, 0.0, 0.1):
    s = {o: s3.sigma_over_tau(p, E_F + dE, 300)[:2] for o, p in M.items()}
    tot = sum(v[0] for v in s.values()), sum(v[1] for v in s.values())
    LL = {o: (v[0] + v[1]) / 2 for o, v in s.items()}; LT = {o: (v[0] - v[1]) / 2 for o, v in s.items()}
    Et = -sum(LT.values()) / sum(LL.values())
    JL = {o: LL[o] + LT[o] * Et for o in s}
    ind = {o: LL[o] - LT[o] ** 2 / LL[o] for o in s}
    A[f"E_F{dE:+.1f}"] = {"r": round(tot[0] / tot[1], 3), "sheet share of sigma_xx": round(s["xz"][0] / tot[0], 3),
        "sheet share along [110], bulk (W >> l_s)": round(LL["xz"] / sum(LL.values()), 3),
        "sheet share along [110], no transverse spin-resolved current (l << W << l_s)": round(JL["xz"] / sum(JL.values()), 3),
        "same, also no transverse current per orbital (no interorbital scattering)": round(ind["xz"] / sum(ind.values()), 3),
        "strip/bulk longitudinal conductivity": round(sum(JL.values()) / sum(LL.values()), 3)}
S["A diffusive [110] shares"] = A
# ---- B wide limit
def bounds(Nx, Ny):
    """Nx[o], Ny[o]: spin-up counts per orbital along x, y. Returns spin-resolved b (spin-summed counts) and orbital-resolved b."""
    NX, NY = sum(Nx.values()), sum(Ny.values())
    pooled = (min(NX, 2 * NY) / 2, min(NY, 2 * NX) / 2)
    res = (sum(min(Nx[o], 2 * Ny[o]) for o in Nx) / 2, sum(min(Ny[o], 2 * Nx[o]) for o in Nx) / 2)
    return pooled, res
P = lambda b: (b[0] - b[1]) / (b[0] + b[1])
B = {}
for E in (-0.19, -0.14, -0.09, -0.04, 0.01):
    Nx = {o: tb.wide_limit_counts(p, E, "100")[1] for o, p in M.items()}
    Ny = {o: tb.wide_limit_counts(tb.swap(p), E, "100")[1] for o, p in M.items()}
    a, b = bounds(Nx, Ny)
    B[f"E={E}"] = dict(Nx={k: round(v, 4) for k, v in Nx.items()}, Ny={k: round(v, 4) for k, v in Ny.items()}, P_pooled=round(P(a), 4), P_orbital=round(P(b), 4),
                       b_up_ratio=round(b[0] / a[0], 4), b_dn_ratio=round(b[1] / a[1], 4))
S["B wide limit"] = B
# ---- B finite widths
D = defaultdict(dict)
for r in csv.DictReader(open(ROOT / "data/s2_corners.csv")):
    if r["geometry"] == "T" and r["model"] == "cheng" and float(r["xy_shift_eV"]) == 0:
        D[(int(r["W_sites"]), float(r["E_eV"]))][(r["spin"], r["orbital"])] = (int(r["N_lead0_in"]), int(r["N_lead1"]), (float(r["T_1from0"]) + float(r["T_2from0"])) / 2)
k = defaultdict(list); rows = []
for (W, E), d in sorted(D.items()):
    out = {}
    for sp in ("up", "dn"):
        o = [d[(sp, "xz")], d[(sp, "xy")]]
        T = sum(x[2] for x in o); Ns, Na = sum(x[0] for x in o), sum(x[1] for x in o)
        bp = min(Ns, 2 * Na) / 2; bo = sum(min(x[0], 2 * x[1]) for x in o) / 2
        out[sp] = (T, bp, bo, [x[2] / (min(x[0], 2 * x[1]) / 2) if min(x[0], x[1]) else np.nan for x in o])
        if W >= 20:
            k[sp, "pooled"].append((T, bp)); k[sp, "orbital"].append((T, bo))
            for i, name in enumerate(("xz", "xy")):
                k[sp, name].append((o[i][2], min(o[i][0], 2 * o[i][1]) / 2))
    rows.append((W, E, round(P([out["up"][0], out["dn"][0]]), 3), round(P([out["up"][1], out["dn"][1]]), 3), round(P([out["up"][2], out["dn"][2]]), 3)))
S["B finite W: [W, E, P Kwant, P pooled bound, P orbital bound] at E_F"] = [r for r in rows if abs(r[1] - E_F) < 1e-6]
fit = {}
for key, v in k.items():
    v = np.array(v); kap = (v[:, 0] * v[:, 1]).sum() / (v[:, 1] ** 2).sum(); good = v[:, 1] > 0
    q = v[good, 0] / v[good, 1]
    fit["/".join(key)] = dict(kappa_lsq=round(kap, 4), mean=round(q.mean(), 4), spread=[round(q.min(), 3), round(q.max(), 3)])
S["B kappa, W >= 20 sites, E_F +- 0.1 eV"] = fit
w = B["E=-0.09"]
for nm in ("pooled", "orbital"):
    ku, kd = fit[f"up/{nm}"]["kappa_lsq"], fit[f"dn/{nm}"]["kappa_lsq"]
    bu, bd = (1.0, 0.5) if nm == "pooled" else (w["b_up_ratio"], 0.5 * w["b_dn_ratio"])
    S[f"B P_T wide limit at E_F with fitted kappas, {nm}"] = round((ku * bu - kd * bd) / (ku * bu + kd * bd), 4)
json.dump(S, open(ROOT / "data/s6d_orbital_bounds.json", "w"), indent=1)
print(json.dumps(S, indent=1))
