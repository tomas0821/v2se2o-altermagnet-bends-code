"""S6c analysis. Reads data/s6c_asymmetric_L.jsonl and the S5 calibration (data/s5_results.jsonl).
Per-sample P = (T_up - T_dn)/(T_up + T_dn), mean, standard error, rms; compared with
  clean limit 0;  Eq. (5);  and a no-fit series interpolation 1/T_s = 1/T_s(clean) + sum_arms L/(N l), with the per-spin N and l
  of the S5 calibration along the easy and hard axes (transmission mean free paths, Table S2).
Run from the repository root: python calc/s6c_analysis.py -> data/s6c_summary.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
S3 = json.load(open(ROOT / "data/s3_summary.json"))
r = S3["network: r used (KV2Se2O, E_F, 300 K)"]; Lc = S3["L-bend corner term"]["L_c_over_W"]
# Table S2 of the paper: mean free paths (nm) and lower bounds on xi_slow (nm); a = 0.3952 nm
TAB = {(20, .25): (24.7, 9.7, 87), (20, .30): (17.2, 6.2, 74), (20, .35): (12.2, 4.7, 54),
       (38, .25): (24.4, 10.5, 158), (38, .30): (17.0, 7.2, 104), (38, .35): (12.6, 5.1, 80)}
D = defaultdict(dict)
for l in open(ROOT / "data/s6c_asymmetric_L.jsonl"):
    x = json.loads(l); t = x["task"]
    D[(t["W"], t["L1"], t["L2"], t["U"])][(t["spin"], t["orb"])] = (np.array(x["T"]), x["N"])
out = {}
clean = {}
for k in sorted(D, key=lambda k: k[3]):
    d = D[k]
    if len(d) < 4:
        print("incomplete", k); continue
    up, dn = (d[(s, "xz")][0] + d[(s, "xy")][0] for s in ("up", "dn"))
    Nx, Ny = (sum(d[(s, o)][1][0] for o in ("xz", "xy")) for s in ("up", "dn"))
    W, L1, L2, U = k
    P = (up - dn) / (up + dn)
    e = dict(samples=len(P), P_mean=round(float(P.mean()), 4), stderr=round(float(P.std(ddof=1) / np.sqrt(len(P))), 4) if len(P) > 1 else None,
             rms=round(float(P.std(ddof=1)), 4) if len(P) > 1 else None, T_up=round(float(up.mean()), 3), T_dn=round(float(dn.mean()), 3),
             P_of_means=round(float((up.mean() - dn.mean()) / (up.mean() + dn.mean())), 4),
             P_eq5=round((r - 1) / (r + 1) * (L1 - L2) / (L1 + L2 + Lc * W), 4))
    if U == 0:
        clean[k[:3]] = (float(up[0]), float(dn[0]))
    else:
        lf, ls, xi = TAB[(W, U)]; a = 0.3952
        Ru = 1 / clean[k[:3]][0] + L1 * a / (Nx * lf) + L2 * a / (Ny * ls)
        Rd = 1 / clean[k[:3]][1] + L1 * a / (Ny * ls) + L2 * a / (Nx * lf)
        e.update(P_series_interpolation=round((Rd - Ru) / (Rd + Ru), 4), path_nm=round((L1 + L2 + W) * a, 1), xi_slow_lower_bound_nm=xi,
                 nonlocalized=bool(min(up.mean(), dn.mean()) >= 1 and (L1 + L2 + W) * a < xi))
    out[f"W={W}, L1={L1}, L2={L2}, U={U}"] = e
json.dump(out, open(ROOT / "data/s6c_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
