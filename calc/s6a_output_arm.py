"""S6a: delivered polarization against the OUTPUT-arm length, for any arm ratio.

One-dimensional two-current (Valet-Fert) result for two arms with opposite own polarization +-P_str and spin-sink
contacts, spin-accumulation decay length l_s along the arms:
    L-bend:  P_out = P_str [ 2 sinh(a1) / sinh(a1 + a2) - 1 ]
    T-arm:   P_out = P_str [ 4 / ( sinh(a) (coth(s) + 2 coth(a)) ) - 1 ]
with a_i = (L_i + delta W)/l_s. For l_s -> inf these give Eq. (5) of the paper when the corner offsets are split
between the arms: L-bend delta = L_c/2 each; T: delta_s = (d_T + L_T)/4, delta_a = (L_T - d_T)/2.
l_s = lambda_sf sqrt(2 sqrt(r)/(r+1)) in the network's convention (see s3f_lambda_correction.py).
For L_1 -> inf the L-bend gives P_str [2 exp(-a2) - 1], zero at a2 = ln 2.

No parameter is fitted here: the offsets come from the spin-conserving fit of s3_diffusive.py. The formulas are tested
against the two-current network over arm lengths 0.25-12 W, lambda_sf/W = 0.5-10 and W = 10, 20, 30 cells.
Run from the repository root: OMP_NUM_THREADS=1 python calc/s6a_output_arm.py
Outputs: data/s6a_output_arm.csv, data/s6a_output_arm.json
"""
import csv, json, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).parent))
import network2c as N

ROOT = Path(__file__).resolve().parent.parent
S3 = json.load(open(ROOT / "data/s3_summary.json"))
R = S3["network: r used (KV2Se2O, E_F, 300 K)"]
PSTR = (R - 1) / (R + 1)
LC = S3["L-bend corner term"]["L_c_over_W"]
DT, LT = S3["T-junction terms"]["d_T_over_W"], S3["T-junction terms"]["L_T_over_W"]
KAPPA = np.sqrt(2 * np.sqrt(R) / (R + 1))          # l_s / lambda_sf
COND = {"up": (R, 1.0), "dn": (1.0, R)}


def P_L(l1, l2, lam):
    """lengths and lambda_sf in units of W"""
    if lam is None:
        return PSTR * (l1 - l2) / (l1 + l2 + LC)
    ls = KAPPA * lam
    a1, a2 = (l1 + LC / 2) / ls, (l2 + LC / 2) / ls
    # 2 sinh(a1)/sinh(a1+a2), overflow-safe
    return PSTR * (2 * np.exp(-a2) * (1 - np.exp(-2 * a1)) / (1 - np.exp(-2 * (a1 + a2))) - 1)


def P_T(ls_, la, lam):
    ds, da = (DT + LT) / 4, (LT - DT) / 2
    if lam is None:
        return PSTR * (2 * ls_ - la + DT) / (2 * ls_ + la + LT)
    k = KAPPA * lam
    s, a = (ls_ + ds) / k, (la + da) / k
    return PSTR * (4 / (np.sinh(a) * (1 / np.tanh(s) + 2 / np.tanh(a))) - 1)


def pol(d):
    return (d["up"] - d["dn"]) / (d["up"] + d["dn"])


def net(geom, W, n1, n2, lam):
    g = 0.0 if lam is None else np.sqrt(R) / (2 * (lam * W) ** 2)
    if geom == "L":
        cells, cin, cout = N.L_cells(W, n1, n2)
        fixed = [(cin, 1.0), (cout, 0.0)]
    else:
        cells, cin, ca, cb = N.T_cells(W, n1, n2)
        fixed = [(cin, 1.0), (ca, 0.0), (cb, 0.0)]
    I = N.solve(cells, COND, fixed=fixed, g_sf=g)["I_fixed"]
    return pol(I[1]), pol(I[0])


def main():
    rows = []
    for W, arms in ((20, (5, 10, 20, 40, 80, 160, 240)), (10, (10, 20, 40)), (30, (30, 60))):
        for geom in "LT":
            for lam in (None, 10, 5, 2, 1, 0.5):
                for n1 in arms:
                    for n2 in arms:
                        p, pin = net(geom, W, n1, n2, lam)
                        f = (P_L if geom == "L" else P_T)(n1 / W, n2 / W, lam)
                        rows.append(dict(geometry=geom, W=W, lambda_sf_over_W="inf" if lam is None else lam, arm1_or_stem=n1,
                                         arm2_or_arm=n2, P_output=round(p, 5), P_input=round(pin, 5), P_formula=round(f, 5)))
        print("done W =", W, flush=True)
    with open(ROOT / "data/s6a_output_arm.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    S = {"P_str": PSTR, "l_s_over_lambda_sf": KAPPA, "formula offsets over W": dict(L=LC / 2, T_stem=(DT + LT) / 4, T_arm=(LT - DT) / 2)}
    err = {}
    for geom in "LT":
        for lam in ("inf", 10, 5, 2, 1, 0.5):
            e = [abs(r["P_output"] - r["P_formula"]) for r in rows if r["geometry"] == geom and r["lambda_sf_over_W"] == lam]
            err[f"{geom}, lambda_sf/W = {lam}"] = [round(max(e), 4), round(float(np.mean(e)), 4), len(e)]
    S["|P_network - P_formula| [max, mean, n]"] = err
    # zero of the delivered polarization in the output-arm length (network, W = 20, bisection on integer cells by interpolation)
    zeros = {}
    for geom, long1 in (("L", 240), ("T", 240)):
        for lam in (5, 2, 1):
            W = 20 if lam < 5 else 10
            n1 = int(12 * W) if lam < 5 else 25 * W
            xs = list(range(1, int(2.2 * lam * W)))
            lo, hi = 1, xs[-1]
            f = lambda n: net(geom, W, n1, n, lam)[0]
            flo, fhi = f(lo), f(hi)
            while hi - lo > 1:
                mid = (lo + hi) // 2; fm = f(mid)
                if fm > 0: lo, flo = mid, fm
                else: hi, fhi = mid, fm
            z = lo + flo / (flo - fhi)
            zeros[f"{geom}, lambda_sf/W = {lam}, input arm {n1 / W:g}W"] = dict(L2_over_lambda=round(z / (lam * W), 3), L2_over_ls=round(z / (lam * W * KAPPA), 3))
    S["network: output-arm length of the sign change for a long input arm"] = zeros
    S["1D: sign change, input arm -> inf"] = dict(L=dict(over_ls=float(np.log(2)), over_lambda=float(np.log(2) * KAPPA)),
        T=dict(over_ls=float(np.log((4 + np.sqrt(13)) / 3)), over_lambda=float(KAPPA * np.log((4 + np.sqrt(13)) / 3))))
    # rule check: output negative whenever L2 exceeds a fraction of lambda_sf, any input arm; converged to -P_str
    for frac in (0.5, 0.55, 0.69, 0.75, 1.0, 2.0, 3.0):
        for geom in "LT":
            sel = [r for r in rows if r["geometry"] == geom and r["lambda_sf_over_W"] != "inf" and r["arm2_or_arm"] / r["W"] >= frac * r["lambda_sf_over_W"] - 1e-9]
            S.setdefault("network: most positive P_output for output arm >= x lambda_sf (any input arm)", {})[f"{geom}, x = {frac}"] = [max(r["P_output"] for r in sel), len(sel)]
    # counter-examples to the submitted rule 'L_tot >~ lambda_sf'
    S["network: positive outputs although L_tot >= lambda_sf"] = [
        [r["geometry"], r["lambda_sf_over_W"], r["arm1_or_stem"] / r["W"], r["arm2_or_arm"] / r["W"], r["P_output"]] for r in rows
        if r["lambda_sf_over_W"] != "inf" and r["W"] == 20 and (r["arm1_or_stem"] + r["arm2_or_arm"] + 20) / 20 >= r["lambda_sf_over_W"] and r["P_output"] > 0.1]
    # quadratic coefficient against arm ratio
    base = {(r["geometry"], r["W"], r["arm1_or_stem"], r["arm2_or_arm"]): r["P_output"] for r in rows if r["lambda_sf_over_W"] == "inf"}
    q = []
    for r in rows:
        if r["lambda_sf_over_W"] == "inf": continue
        Lt = (r["arm1_or_stem"] + r["arm2_or_arm"] + r["W"]) / r["W"] / r["lambda_sf_over_W"]
        if 0.2 <= Lt <= 1.0:
            q.append((r["geometry"], round(r["arm1_or_stem"] / r["arm2_or_arm"], 3), round(Lt, 3), round((base[(r["geometry"], r["W"], r["arm1_or_stem"], r["arm2_or_arm"])] - r["P_output"]) / Lt ** 2, 4),
                      round(base[(r["geometry"], r["W"], r["arm1_or_stem"], r["arm2_or_arm"])] - r["P_output"], 4)))
    S["quadratic coefficient c' (dP = -c' (L_tot/lambda_sf)^2, L_tot <= lambda_sf) by arm ratio"] = {
        g: {str(k): [min(x[3] for x in q if x[0] == g and x[1] == k), max(x[3] for x in q if x[0] == g and x[1] == k), sum(1 for x in q if x[0] == g and x[1] == k)]
            for k in sorted({x[1] for x in q if x[0] == g})} for g in "LT"}
    S["max |dP| for L_tot <= 0.55 lambda_sf, any ratio"] = {g: max([x[4] for x in q if x[0] == g and x[2] <= 0.55] or [0]) for g in "LT"}
    json.dump(S, open(ROOT / "data/s6a_output_arm.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
