"""S6b: probe-arm length, contact resistance and control measurements for the corner readout.

Finite elements (bilinear, unit-square cells refined m times) for the two-current drift-diffusion problem
    div( sigma_s grad phi_s ) = +- g (phi_up - phi_dn),   J_s . n = 0 at free edges,
with the full 2x2 tensor per spin, so devices cut at any angle theta to [100] can be treated (the resistor network
of S3/S4 has no off-diagonal terms). sigma_up = diag(r, 1) and sigma_dn = diag(1, r) in the crystal frame.
Contacts: source/drain nonmagnetic, probes floating (one common potential for both spins, no net current), each with
an optional interface conductance G (per unit contact width and spin, in units of sigma_hard / cell; inf = ideal).

Geometry: symmetric L, W = 20, arms 40 (cells of 1 nm), probes of width wp and length Lp at the outer corner, as in S4.
Blocks: (1) mesh convergence and agreement with the S4 network; (2) probe length; (3) contact resistance;
(4) controls: no altermagnetism (r = 1, the paramagnetic state), device rotated by 45 deg, probe misalignment,
    probe pair moved away from the corner, reversed Neel vector.
Run from the repository root: OMP_NUM_THREADS=1 python calc/s6b_readout_controls.py
Outputs: data/s6b_readout_controls.csv, data/s6b_readout_controls.json
"""
import csv, json, os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parent.parent
S3 = json.load(open(ROOT / "data/s3_summary.json"))
R = S3["network: r used (KV2Se2O, E_F, 300 K)"]
PSTR = (R - 1) / (R + 1)
KAPPA = np.sqrt(2 * np.sqrt(R) / (R + 1))     # decay length along the arms / lambda_sf

# bilinear element on a square, nodes (0,0),(1,0),(1,1),(0,1); stiffness is scale free in 2D
KXX = np.array([[2, -2, -1, 1], [-2, 2, 1, -1], [-1, 1, 2, -2], [1, -1, -2, 2]]) / 6.0
KYY = np.array([[2, 1, -1, -2], [1, 2, -2, -1], [-1, -2, 2, 1], [-2, -1, 1, 2]]) / 6.0
KXY = np.array([[1, 1, -1, -1], [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1, -1, -1]]) / 4.0     # int dN_i/dx dN_j/dy
MASS = np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36.0


def tensor(a, b, theta):
    c, s = np.cos(theta), np.sin(theta)          # device axes rotated by theta from the crystal axes
    return a * c * c + b * s * s, a * s * s + b * c * c, (b - a) * s * c


def fem(rects, contacts, r=R, theta=0.0, lam=None, m=2, swap=False):
    """rects: list of (x0, x1, y0, y1) in cells. contacts: list of dict(seg=((x0, y0), (x1, y1)), V=value or None, G=np.inf or value).
    Returns (potentials of the contacts, corner function phi(x, y) -> (up, dn), per-spin currents into the device)."""
    cells = set()
    for x0, x1, y0, y1 in rects:
        cells |= {(i, j) for i in range(round(x0 * m), round(x1 * m)) for j in range(round(y0 * m), round(y1 * m))}
    nodes = {}
    quad = []
    for i, j in sorted(cells):
        quad.append([nodes.setdefault(n, len(nodes)) for n in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))])
    quad = np.array(quad); n = len(nodes)
    up, dn = tensor(r, 1.0, theta), tensor(1.0, r, theta)
    if r == 1.0:
        up = dn = ((R + 1) / 2, (R + 1) / 2, 0.0)
    if swap:
        up, dn = dn, up
    g = 0.0 if lam is None else np.sqrt(R) / (2 * lam ** 2) / m ** 2       # per refined cell
    I, J = np.repeat(quad, 4, axis=1).ravel(), np.tile(quad, (1, 4)).ravel()
    blocks = []
    for sxx, syy, sxy in (up, dn):
        ke = sxx * KXX + syy * KYY + sxy * (KXY + KXY.T)
        blocks.append(sp.csr_matrix((np.tile(ke.ravel(), len(quad)), (I, J)), shape=(n, n)))
    M = sp.csr_matrix((np.tile(g * MASS.ravel(), len(quad)), (I, J)), shape=(n, n))
    nc = len(contacts)
    A = sp.bmat([[blocks[0] + M, -M], [-M, blocks[1] + M]], format="lil")
    N = 2 * n
    # contact unknowns appended after the nodes
    A = sp.bmat([[A, None], [None, sp.csr_matrix((nc, nc))]], format="csr")
    P_rows, P_cols, P_vals = [], [], []          # map full -> reduced for ideal contacts
    master = np.arange(N + nc)
    add = []
    for k, c in enumerate(contacts):
        (xa, ya), (xb, yb) = [(round(px * m), round(py * m)) for px, py in c["seg"]]
        L = max(abs(xb - xa), abs(yb - ya))
        pts = [nodes[(xa + (xb - xa) * t // L, ya + (yb - ya) * t // L)] for t in range(L + 1)]
        if np.isinf(c["G"]):
            for p in pts:
                master[p] = master[p + n] = N + k
        else:
            for t, p in enumerate(pts):
                w = c["G"] / m * (0.5 if t in (0, L) else 1.0)
                for q in (p, p + n):
                    add += [(q, q, w), (N + k, N + k, w), (q, N + k, -w), (N + k, q, -w)]
    if add:
        rr, cc, vv = zip(*add)
        A = A + sp.csr_matrix((vv, (rr, cc)), shape=A.shape)
    T = sp.csr_matrix((np.ones(N + nc), (np.arange(N + nc), master)), shape=(N + nc, N + nc))
    B = (T.T @ A @ T).tocsr()
    used = np.unique(master)
    fixed = np.array([N + k for k, c in enumerate(contacts) if c["V"] is not None])
    vals = np.array([c["V"] for c in contacts if c["V"] is not None], float)
    free = np.setdiff1d(used, fixed)
    x = np.zeros(N + nc); x[fixed] = vals
    x[free] = spla.spsolve(B[free][:, free].tocsc(), -(B[free][:, fixed] @ vals))
    x = x[master]
    Vc = [x[N + k] for k in range(nc)]
    phi = lambda px, py: (x[nodes[(round(px * m), round(py * m))]], x[n + nodes[(round(px * m), round(py * m))]])
    return Vc, phi


def device(wp=4, Lp=10, W=20, arm=40, shift=0, G=np.inf, Gsd=np.inf, **kw):
    """symmetric L with the probe pair at the outer corner; shift moves the second probe along the lower edge, away from the corner"""
    rects = [(-arm, W, 0, W), (0, W, W, W + arm), (W, W + Lp, 0, wp), (W - wp - shift, W - shift, -Lp, 0)]
    con = [dict(seg=((-arm, 0), (-arm, W)), V=1.0, G=Gsd), dict(seg=((0, W + arm), (W, W + arm)), V=0.0, G=Gsd),
           dict(seg=((W + Lp, 0), (W + Lp, wp)), V=None, G=G), dict(seg=((W - wp - shift, -Lp), (W - shift, -Lp)), V=None, G=G)]
    Vc, phi = fem(rects, con, **kw)
    u, d = phi(W, 0)
    return Vc[2] - Vc[3], u - d


def main():
    rows, S = [], {"P_str": PSTR, "decay length / lambda_sf": KAPPA}

    def rec(block, **k):
        par = {a: b for a, b in k.items()}
        dV, mu = device(**k)
        rows.append(dict(block=block, dV=round(dV, 5), mu_s_corner=round(mu, 5), params=json.dumps({a: (b if np.isfinite(b) else "inf") if isinstance(b, float) else b for a, b in par.items()})))
        return round(dV, 4)

    lams = {"inf": None, "5W": 100.0, "2W": 40.0, "W": 20.0}
    # 1 mesh
    S["1 mesh: dV/V at m = 1, 2, 4 (wp = 4, Lp = 10)"] = {k: [rec("mesh", wp=4, Lp=10, lam=v, m=m) for m in (1, 2, 4)] for k, v in lams.items()}
    net = {(r["lambda_sf_over_W"], r["wp"]): float(r["dV_AM"]) for r in csv.DictReader(open(ROOT / "data/s4_diffusive.csv"))}
    S["1 S4 network, same device"] = {k: round(net[(k.replace("W", "") or "1", "4")], 4) for k in lams}
    # 2 probe length
    Ls = (5, 10, 20, 40, 80, 160)
    for wp in (4, 8):
        S[f"2 probe length {list(Ls)}, wp = {wp}: dV/V"] = {k: [rec("length", wp=wp, Lp=L, lam=v) for L in Ls] for k, v in lams.items()}
        S[f"2 isotropic, wp = {wp}"] = [rec("length_iso", wp=wp, Lp=L, r=1.0) for L in (5, 10, 40, 160)]
    # 3 contact resistance: G in units of sigma_hard per cell; arm spin conductance scale 2r/(r+1)/l_s
    S["3 probe contact conductance G (Lp, lam): dV/V"] = {}
    for k, lam in (("inf", None), ("W", 20.0)):
        for Lp in (10, 20, 40, 80):
            S["3 probe contact conductance G (Lp, lam): dV/V"][f"lambda = {k}, Lp = {Lp}"] = {
                str(G): rec("probe_contact", wp=4, Lp=Lp, lam=lam, G=G) for G in (np.inf, 1.0, 0.1, 0.01, 0.001, 1e-5)}
    S["3 source/drain interface conductance Gsd (Lp = 40, lam = W)"] = {str(G): rec("sd_contact", wp=4, Lp=40, lam=20.0, Gsd=G) for G in (np.inf, 1.0, 0.1, 0.03)}
    # 4 controls
    th = np.pi / 4
    S["4 rotated by 45 deg: dV/V"] = {k: {f"wp={wp}, Lp={Lp}": rec("rot45", wp=wp, Lp=Lp, lam=v, theta=th, m=4) for wp in (4, 8) for Lp in (10, 40)} for k, v in lams.items()}
    S[f"4 rotated by 45 deg against probe length {list(Ls)}, wp = 4, lam = W"] = [rec("rot45_length", wp=4, Lp=L, lam=20.0, theta=th) for L in Ls]
    S["4 rotation angle (deg) 0, 15, 30, 45, 60, 75, 90; lam = W, wp = 4, Lp = 40"] = [rec("rotation", wp=4, Lp=40, lam=20.0, theta=np.radians(a)) for a in (0, 15, 30, 45, 60, 75, 90)]
    S["4 reversed Neel vector (lam = W, Lp = 40)"] = [rec("neel", wp=4, Lp=40, lam=20.0), rec("neel", wp=4, Lp=40, lam=20.0, swap=True)]
    S["4 misaligned [010] probe, shift 0, 1, 2, 4, 8 cells (Lp = 40): altermagnet lam = W / isotropic / rot45 lam = W"] = {
        "AM": [rec("shift", wp=4, Lp=40, lam=20.0, shift=s) for s in (0, 1, 2, 4, 8)],
        "iso": [rec("shift_iso", wp=4, Lp=40, r=1.0, shift=s) for s in (0, 1, 2, 4, 8)],
        "rot45": [rec("shift_rot45", wp=4, Lp=40, lam=20.0, theta=th, shift=s) for s in (0, 1, 2, 4, 8)]}
    # scaling with the anisotropy at fixed geometry: dV ~ P_str^2
    S["4 dV/V against r (lam = inf, wp = 4, Lp = 40)"] = {f"r={r}, P={round((r - 1) / (r + 1), 3)}": rec("r", wp=4, Lp=40, r=r) for r in (1.2, 1.5, 2.0, 3.0, 5.0, R)}
    with open(ROOT / "data/s6b_readout_controls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(S, open(ROOT / "data/s6b_readout_controls.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
