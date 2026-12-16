"""S6e: bounds at L_out = lambda_sf and 2 lambda_sf, and the range of the shift coefficient c', from the 1D result
(supplement, Eq. S4) down to the narrow-ribbon limit, with network runs at L_out = lambda_sf for lambda_sf = 2W, 5W and 10W."""
import json, inspect
from pathlib import Path
import numpy as np
R = 7.986; PS = (R - 1) / (R + 1); D = np.sqrt(2 * np.sqrt(R) / (R + 1))
def PL(L1, L2, w, lam): a, b = (L1 + .21 * w) / (D * lam), (L2 + .21 * w) / (D * lam); return PS * (2 * np.sinh(a) / np.sinh(a + b) - 1)
def PT(Ls, La, w, lam): s, a = (Ls + .15 * w) / (D * lam), (La + .14 * w) / (D * lam); return PS * (4 / (np.sinh(a) * (1 / np.tanh(s) + 2 / np.tanh(a))) - 1)
def PL0(L1, L2, w): return PS * (L1 - L2) / (L1 + L2 + .42 * w)
def PT0(Ls, La, w): s, a = Ls + .15 * w, La + .14 * w; return PS * (4 / (a / s + 2) - 1)
S = {"lambda_arm/lambda_sf": round(D, 4)}
for k in (1, 2): S[f"narrow limit, long input, output = {k} lambda_sf"] = dict(L=round(PL(50, k, 0, 1), 4), T=round(PT(50, k, 0, 1), 4))
for nm, f, f0, lo, hi in (("L", PL, PL0, .5, 4), ("T", PT, PT0, .25, 2)):
    v = []
    for q in np.linspace(lo, hi, 41):
        for w in (0, .05, .1, .15, .2, .25, .3):                       # W / lambda_sf
            for tot in np.linspace(.05, 1, 39):              # arms + corner, in lambda_sf
                arms = tot - w
                if arms <= 0 or min(q, 1) * arms / (1 + q) < w * .999: continue     # both arms >= W
                i, o = arms * q / (1 + q), arms / (1 + q); v.append(-(f(i, o, w, 1) - f0(i, o, w)) / tot ** 2)
    S[f"c' {nm}, ratio {lo}-{hi}, arms >= W, L_tot <= lambda_sf"] = [round(min(v), 4), round(max(v), 4)]
    S[f"max |dP| {nm}, any ratio, L_tot <= 0.55 lambda_sf"] = round(max(abs(f(x * .55, (1 - x) * .55, 0, 1) - f0(x * .55, (1 - x) * .55, 0)) for x in np.linspace(.01, .99, 99)), 4)
Path(__file__).resolve().parent.parent.joinpath("data/s6e_narrow_limit.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))
import s6a_output_arm as A                                   # network check, W = 10 cells, input arm 12W
N = {}
for lam in (2, 5, 10):
    for k in (1, 2):
        N[f"lambda_sf = {lam}W, output = {k} lambda_sf"] = {g: round(float(A.net(g, 10, 120, 10 * lam * k, lam)[0]), 4) for g in ("L", "T")}
S["network"] = N; print(json.dumps(N, indent=1))
Path(__file__).resolve().parent.parent.joinpath("data/s6e_narrow_limit.json").write_text(json.dumps(S, indent=1))
