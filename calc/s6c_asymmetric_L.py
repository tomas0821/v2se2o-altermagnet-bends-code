"""S6c: asymmetric L-bends in the disordered ensembles of S5.

Clean limit: T_sigma does not depend on the arm lengths, so P = 0 for any L1, L2 (diagonal mirror of the corner).
Eq. (5): P_L = P_str (L1 - L2)/(L1 + L2 + 0.42 W), i.e. 0.227 for L1 = 2W, L2 = W and 0.43 for L1 = 4W, L2 = W.
Same model, energy, disorder and seeds-per-ensemble as calc/s5_disorder.py (200 samples; U = 0.25, 0.30, 0.35 eV;
W = 20 and 38 sites); spins and orbitals independent. Criterion for "nonlocalized" as in S5, fixed before the run:
slow-spin <T> >= 1 and disordered path (L1 + W + L2) below the calibrated xi_slow. The 4:1 bend is run at W = 20, U = 0.30 only.
Every finished task is appended to data/s6c_asymmetric_L.jsonl; a rerun skips finished tasks.
Run from the repository root: OMP_NUM_THREADS=1 nice -n 19 python calc/s6c_asymmetric_L.py
"""
import json, os, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v2x2o_tb as tb

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/s6c_asymmetric_L.jsonl"
E_F = -0.09


def tasks():
    T = []
    cases = [(W, 2 * W, W, U, 200) for W in (20, 38) for U in (0.25, 0.30, 0.35)] + [(20, 80, 20, 0.30, 200)]
    cases += [(W, 2 * W, W, 0.0, 1) for W in (20, 38)] + [(20, 80, 20, 0.0, 1)]
    for W, L1, L2, U, n in cases:
        for sp in ("up", "dn"):
            for o in ("xz", "xy"):
                T.append(dict(W=W, L1=L1, L2=L2, U=U, spin=sp, orb=o, n=n, key=f"L|{W}|{L1}|{L2}|{U}|{sp}|{o}"))
    return T


def run(t):
    import kwant
    from kwant.digest import uniform
    t0 = time.time()
    p = dict(tb.orbital_params(tb.MODELS["cheng"], t["spin"]))[t["orb"]]
    W, L1, L2 = t["W"], t["L1"], t["L2"]
    lat = kwant.lattice.square(a=1, norbs=1)

    def onsite(site, U, salt):
        return p[0] + U * (uniform(repr(site.tag), salt) - 0.5) if U > 0 else p[0]
    b = kwant.Builder()
    for s in [(x, y) for x in range(-L1, W) for y in range(W)] + [(x, y) for x in range(W) for y in range(W, W + L2)]:
        b[lat(*s)] = onsite
    for d, h in tb._hops(p).items():
        if h != 0.0:
            b[kwant.builder.HoppingKind(d, lat)] = h
    for dirn, cells in (((-2, 0), [(x, y) for x in range(2) for y in range(W)]), ((0, 2), [(x, y) for x in range(W) for y in range(2)])):
        ld = kwant.Builder(kwant.TranslationalSymmetry(dirn)); tb._fill(ld, lat, p, cells); b.attach_lead(ld)
    f = b.finalized()
    T, N = [], None
    for s in range(t["n"]):
        sm = kwant.smatrix(f, E_F, params=dict(U=t["U"], salt=f"asymL|{t['U']}|{W}|{L1}|{L2}|{t['spin']}{s}"))
        T.append(float(sm.transmission(1, 0)))
        N = N or [int(sm.num_propagating(i)) for i in range(2)]
    return dict(key=t["key"], task=t, N=N, T=T, seconds=round(time.time() - t0, 1))


def main():
    os.nice(19)
    done = {json.loads(l)["key"] for l in open(OUT)} if OUT.exists() else set()
    todo = sorted([t for t in tasks() if t["key"] not in done], key=lambda t: -t["n"] * t["W"] ** 3 * (t["L1"] + t["L2"]))
    print(len(done), "done,", len(todo), "to run", flush=True)
    t0 = time.time()
    with Pool(4, maxtasksperchild=4) as pool:
        for i, res in enumerate(pool.imap_unordered(run, todo), 1):
            with open(OUT, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"{i}/{len(todo)} {res['key']} {res['seconds']} s, elapsed {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
