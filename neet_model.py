#!/usr/bin/env python3
"""
Numerical study for: "Multi-state mathematical model of youth NEET status dynamics"
(revised version, model B: E->U, E->W, W->U and return migration M->U, M->N added).

Run:   python3 neet_model.py            -> writes results.json and figs/*.png|pdf|eps
       python3 neet_model.py --selftest -> runs the failure controls (every gate must trip)

Every number quoted in the manuscript is copied from results.json produced by this script.
Requirements: numpy, scipy, matplotlib (versions are written to results.json).
"""
import sys, os, json, csv, platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
DATA = HERE + "/data"
FIGS = HERE + "/figs"

# ----------------------------------------------------------------------------- parameters
# Status of each value: "data" = anchored to Uzbek statistics (see calibrate_gamma),
# "definition" = fixed by the definition of the youth cohort, "conditional" = illustrative.
BASE = dict(
    Lam=1000.0,  # inflow into the youth cohort, persons/yr (normalisation; T* = Lam/mu when omega = mu)
    alpha=0.12,  # E -> N
    kU=0.15,     # E -> U   (new)
    kW=0.10,     # E -> W   (new)
    beta=0.40,   # N -> U
    gamma=None,  # U -> W   (calibrated to data, see calibrate_gamma)
    eta=0.20,    # N -> W
    rho=0.15,    # N -> E
    sigma=0.10,  # U -> N
    delta=0.08,  # W -> N
    lam=0.15,    # W -> U   (new)
    theta=0.05,  # U -> M
    phiU=0.18,   # M -> U   (new, return migration)
    phiN=0.12,   # M -> N   (new, return migration)
    omega=0.10,  # exit from M out of the system (ageing out / permanent emigration)
    mu=0.10,     # exit from E, N, U, W out of the youth cohort (ageing out): 1/(10 yr), ages 15-24
)
STATUS = dict(Lam="normalisation", mu="definition", omega="definition", gamma="data (+ assumed ratio)")
for k in BASE:
    STATUS.setdefault(k, "conditional")
CONDITIONAL = [k for k in BASE if STATUS[k] == "conditional"]
NAMES = ["E", "N", "U", "W", "M"]
SYMB = dict(Lam=r"$\Lambda$", alpha=r"$\alpha$", kU=r"$\kappa_U$", kW=r"$\kappa_W$", beta=r"$\beta$",
            gamma=r"$\gamma$", eta=r"$\eta$", rho=r"$\rho$", sigma=r"$\sigma$", delta=r"$\delta$",
            lam=r"$\lambda$", theta=r"$\theta$", phiU=r"$\varphi_U$", phiN=r"$\varphi_N$",
            omega=r"$\omega$", mu=r"$\mu$")

# Data assumption (not in the SDMX files): youth (15-24) unemployment rate is R times the
# all-age rate. R = 2.5 is taken from UNDP Uzbekistan (2018), analytical note, Sect. 3
# (ILO estimate for 2016). [ПРОВЕРИТЬ against a youth series before submission]
YOUTH_RATIO = 2.5
CAL_YEAR = "2025"


def matrix(p):
    a, kU, kW, b, g, e, r, s, d, l, th, fU, fN, w, mu = (p[k] for k in
        "alpha kU kW beta gamma eta rho sigma delta lam theta phiU phiN omega mu".split())
    A = np.array([
        [-(a + kU + kW + mu), r, 0, 0, 0],
        [a, -(b + e + r + mu), s, d, fN],
        [kU, b, -(g + s + th + mu), l, fU],
        [kW, e, g, -(d + l + mu), 0],
        [0, 0, th, 0, -(fU + fN + w)],
    ], dtype=float)
    bvec = np.array([p["Lam"], 0, 0, 0, 0], dtype=float)
    return A, bvec


class GateError(AssertionError):
    pass


def gate(cond, msg):
    if not cond:
        raise GateError(msg)


def equilibrium(p, check=True):
    A, b = matrix(p)
    X = np.linalg.solve(A, -b)
    if check:
        res = np.abs(A @ X + b).max()
        gate(res < 1e-8 * max(1.0, p["Lam"]), f"residual gate failed: {res}")
        outflow = p["mu"] * X[:4].sum() + p["omega"] * X[4]
        gate(abs(outflow - p["Lam"]) < 1e-8 * p["Lam"], f"mass-balance gate failed: {outflow} vs {p['Lam']}")
        cs = A.sum(axis=0)
        gate(np.allclose(cs, [-p["mu"]] * 4 + [-p["omega"]]), f"column-sum gate failed: {cs}")
        off = A - np.diag(np.diag(A))
        gate((off >= 0).all(), "Metzler gate failed")
        gate((X >= 0).all(), "non-negativity gate failed")
    return X


def youth_u(X):
    """ILO-type unemployment rate of the domestic youth labour force: U/(U+W)."""
    return X[2] / (X[2] + X[3])


# ----------------------------------------------------------------------------- data
def read_row(fn, code="1700"):
    with open(f"{DATA}/{fn}", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    years = rows[0][5:]
    for r in rows[1:]:
        if r[0] == code:
            return dict(zip(years, [float(x) for x in r[5:]]))
    raise KeyError(code)


def load_data():
    act = read_row("sdmx_data_554.csv"); emp = read_row("sdmx_data_567.csv")
    une = read_row("sdmx_data_1313.csv"); ina = read_row("sdmx_data_566.csv")
    lab = read_row("sdmx_data_515.csv")
    years = [str(y) for y in range(2018, 2026)]
    out = {}
    for y in years:
        gate(abs(act[y] - emp[y] - une[y]) < 0.051, f"data identity active=emp+unemp failed in {y}")
        gate(abs(lab[y] - act[y] - ina[y]) < 0.051, f"data identity labour res.=active+inactive failed in {y}")
        out[y] = dict(active=act[y], employed=emp[y], unemployed=une[y], inactive=ina[y], labour_res=lab[y],
                      u_rate=100 * une[y] / act[y], inactive_share=100 * ina[y] / lab[y])
    return out


def calibrate_gamma(p, target_u):
    """Find gamma such that youth_u(X*) = target_u (bisection; youth_u is monotone decreasing in gamma)."""
    lo, hi = 1e-4, 20.0
    f = lambda g: youth_u(equilibrium(dict(p, gamma=g))) - target_u
    gate(f(lo) > 0 > f(hi), "calibration bracket failed")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------- sensitivity
def dX_dp(p, k):
    """Exact derivative of X* w.r.t. parameter k:  dX/dp = -A^{-1} (dA/dp X* + db/dp)."""
    A, b = matrix(p); X = np.linalg.solve(A, -b)
    h = 1.0
    pk = dict(p); pk[k] = p[k] + h
    A1, b1 = matrix(pk)
    dA, db = A1 - A, b1 - b   # matrix() is affine in every parameter, so this is exact
    return np.linalg.solve(A, -(dA @ X + db)), X


def local_indices(p):
    out = {}
    for k in p:
        if k == "Lam":
            continue
        d, X = dX_dp(p, k)
        N, U, W = X[1], X[2], X[3]
        dN = d[1]
        du = (d[2] * W - U * d[3]) / (U + W) ** 2
        out[k] = dict(S_N=p[k] / N * dN, S_u=p[k] / youth_u(X) * du)
        # cross-check against central finite differences (a check that can fail)
        hh = 1e-6 * p[k]
        Np = equilibrium(dict(p, **{k: p[k] + hh}), check=False)[1]
        Nm = equilibrium(dict(p, **{k: p[k] - hh}), check=False)[1]
        fd = p[k] / N * (Np - Nm) / (2 * hh)
        gate(abs(fd - out[k]["S_N"]) < 1e-5, f"sensitivity cross-check failed for {k}: {fd} vs {out[k]['S_N']}")
    return out


def prcc(p, n=2000, spread=0.5, seed=12345):
    """LHS over the conditional parameters, uniform on [(1-spread)p, (1+spread)p]; PRCC with N* share and u*."""
    rng = np.random.default_rng(seed)
    keys = CONDITIONAL
    k = len(keys)
    # Latin hypercube
    u = (rng.permuted(np.tile(np.arange(n), (k, 1)), axis=1).T + rng.random((n, k))) / n
    lo = np.array([p[q] * (1 - spread) for q in keys]); hi = np.array([p[q] * (1 + spread) for q in keys])
    S = lo + u * (hi - lo)
    outs = np.zeros((n, 2))
    for i in range(n):
        q = dict(p, **dict(zip(keys, S[i])))
        X = equilibrium(q)
        outs[i] = [X[1] / X.sum(), youth_u(X)]
    R = np.column_stack([stats.rankdata(S[:, j]) for j in range(k)])
    res = {}
    for o, name in enumerate(["N_share", "u"]):
        y = stats.rankdata(outs[:, o])
        res[name] = {}
        for j, q in enumerate(keys):
            Z = np.column_stack([np.ones(n), np.delete(R, j, axis=1)])
            rx = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
            ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
            r = float(np.corrcoef(rx, ry)[0, 1])
            t = r * np.sqrt((n - 2 - (k - 1)) / (1 - r ** 2))
            pval = float(2 * stats.t.sf(abs(t), n - 2 - (k - 1)))
            res[name][q] = dict(prcc=r, p=pval)
    q5, q50, q95 = np.percentile(outs, [5, 50, 95], axis=0)
    return res, dict(N_share=[q5[0], q50[0], q95[0]], u=[q5[1], q50[1], q95[1]]), n, spread, seed


# ----------------------------------------------------------------------------- figures
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "lines.linewidth": 2})

FORMATS = ("png", "pdf", "eps")   # every figure is written in all three formats


def save(fig, path):
    """Save fig as path.png, path.pdf and path.eps (path given without or with .png)."""
    base = path[:-4] if path.endswith(".png") else path
    for ext in FORMATS:
        fig.savefig(f"{base}.{ext}")
    plt.close(fig)



def fig_flow(path):
    pos = dict(E=(0.0, 1.0), N=(1.6, 1.0), U=(3.2, 1.0), W=(1.6, -0.4), M=(3.2, -0.4))
    lab = dict(E="E\neducation /\ntraining", N="N\nNEET", U="U\njob search", W="W\nemployed", M="M\nlabour\nmigration")
    fig, ax = plt.subplots(figsize=(7.2, 3.8)); ax.set_axis_off(); ax.grid(False)
    for s, (x, y) in pos.items():
        ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.32), 0.9, 0.64, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#f4f8fe", ec=C[0], lw=1.4))
        ax.text(x, y, lab[s], ha="center", va="center", fontsize=9, color=INK)
    arrows = [("E", "N", r"$\alpha$", 0.15), ("N", "E", r"$\rho$", 0.15), ("N", "U", r"$\beta$", 0.15),
              ("U", "N", r"$\sigma$", 0.15), ("N", "W", r"$\eta$", 0.15), ("W", "N", r"$\delta$", 0.15),
              ("U", "W", r"$\gamma$", 0.12), ("W", "U", r"$\lambda$", 0.12), ("E", "W", r"$\kappa_W$", 0.0),
              ("E", "U", r"$\kappa_U$", -0.35), ("U", "M", r"$\theta$", 0.18), ("M", "U", r"$\varphi_U$", 0.18),
              ("M", "N", r"$\varphi_N$", -0.25)]
    for a, b_, t, rad in arrows:
        (x1, y1), (x2, y2) = pos[a], pos[b_]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, shrinkA=26, shrinkB=26,
                                    connectionstyle=f"arc3,rad={rad}"))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        nx, ny = -dy, dx; L = np.hypot(nx, ny) or 1
        off = 0.18 + abs(rad) * 0.9
        sgn = 1 if rad >= 0 else -1
        ax.text(mx - sgn * nx / L * off * (1 if rad != 0 else 0) + (0.12 if rad == 0 else 0),
                my - sgn * ny / L * off * (1 if rad != 0 else 0) + (0.05 if rad == 0 else 0),
                t, fontsize=9, color=INK, ha="center", va="center")
    ax.annotate("", xy=(-0.45, 1.0), xytext=(-1.05, 1.0), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=1.4))
    ax.text(-0.85, 1.12, r"$\Lambda$", color=INK, ha="center")
    ax.text(0.0, 1.55, r"$\mu$ (exit from E, N, U, W)", fontsize=8, color=INK2, ha="left")
    ax.text(3.2, -0.95, r"$\omega$ (exit from M)", fontsize=8, color=INK2, ha="center")
    ax.set_xlim(-1.2, 3.8); ax.set_ylim(-1.1, 1.7)
    save(fig, path)


def make_figures(p, X, A, eig, traj, T_traj, phase, sens, sweep, policy, data, lhs, model_u_band):
    fig_flow(f"{FIGS}/1.png")
    # 2 spectrum
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.axvspan(min(eig.real.min() * 1.2, -1), 0, color="#eef5ff", zorder=0)
    ax.axvline(0, color=INK2, lw=0.8); ax.axhline(0, color=INK2, lw=0.8)
    ax.scatter(eig.real, eig.imag, s=60, color=C[0], edgecolor="white", linewidth=1.5, zorder=3)
    ax.axvline(-min(p["mu"], p["omega"]), color=C[1], lw=1.2, ls="--")
    ax.text(-min(p["mu"], p["omega"]), ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 0 else 0.1,
            r"  Re $\lambda=-m$", color=INK, fontsize=9)
    ax.set_xlabel(r"Re $\lambda$ (yr$^{-1}$)"); ax.set_ylabel(r"Im $\lambda$ (yr$^{-1}$)")
    save(fig, f"{FIGS}/2.png")
    # 3 equilibrium shares
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    sh = 100 * X / X.sum()
    bars = ax.bar(NAMES, sh, color=C[0], width=0.6)
    for bb, v in zip(bars, sh):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    ax.set_ylabel(r"share of $T^*$ (%)"); ax.set_ylim(0, sh.max() * 1.18); ax.grid(axis="x", visible=False)
    save(fig, f"{FIGS}/3.png")
    # 4 trajectories
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    t, Y = traj
    for i, s in enumerate(NAMES):
        ax.plot(t, Y[i], color=C[i], label=s)
        ax.axhline(X[i], color=C[i], lw=1, ls="--")
    ax.set_xlabel("t (years)"); ax.set_ylabel("persons"); ax.legend(ncol=5, frameon=False, loc="upper center",
                                                                     bbox_to_anchor=(0.5, 1.12))
    save(fig, f"{FIGS}/4.png")
    # 5 total
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    t, T = T_traj
    ax.plot(t, T, color=C[0], label=r"$T(t)$")
    ax.axhline(p["Lam"] / min(p["mu"], p["omega"]), color=C[1], lw=1.2, ls="--", label=r"$\Lambda/m$")
    ax.set_xlabel("t (years)"); ax.set_ylabel("persons"); ax.legend(frameon=False)
    save(fig, f"{FIGS}/5.png")
    # 6 phase
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for i, (tt, YY) in enumerate(phase):
        ax.plot(YY[1], YY[2], color=C[i], label=f"start {i + 1}")
        ax.scatter(YY[1][0], YY[2][0], color=C[i], s=40, zorder=3)
    ax.scatter(X[1], X[2], marker="*", s=180, color=INK, zorder=4, label=r"$X^*$")
    ax.set_xlabel("N (persons)"); ax.set_ylabel("U (persons)"); ax.legend(frameon=False)
    save(fig, f"{FIGS}/6.png")
    # 7 tornado (local, N*)
    items = sorted(((k, v["S_N"]) for k, v in sens.items()), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.barh([SYMB[k] for k, _ in items], [v for _, v in items],
            color=[C[0] if v < 0 else C[1] for _, v in items], height=0.6)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel(r"normalised sensitivity $S(N^*,p)$")
    ax.grid(axis="y", visible=False)
    save(fig, f"{FIGS}/7.png")
    # 8 sweep
    bs, gs, Z = sweep
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#257de0", "#0e3d7e"])
    db, dg = bs[1] - bs[0], gs[1] - gs[0]          # uniform grid -> one image, no cell seams in PDF/EPS
    im = ax.imshow(Z.T, origin="lower", aspect="auto", cmap=cm, interpolation="none",
                   extent=(bs[0] - db / 2, bs[-1] + db / 2, gs[0] - dg / 2, gs[-1] + dg / 2))
    cb = fig.colorbar(im, ax=ax); cb.set_label(r"$N^*/T^*$ (%)")
    ax.scatter(p["beta"], p["gamma"], marker="*", s=160, color=C[1], edgecolor="white", zorder=3)
    ax.set_xlabel(r"$\beta$ (N$\to$U, yr$^{-1}$)"); ax.set_ylabel(r"$\gamma$ (U$\to$W, yr$^{-1}$)"); ax.grid(False)
    save(fig, f"{FIGS}/8.png")
    # 9 policy
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    (t0, N0), (t1, N1), Np = policy
    ax.plot(t0, N0, color=INK2, label="baseline")
    ax.plot(t1, N1, color=C[0], label="activation policy")
    ax.axhline(Np, color=C[0], lw=1, ls="--")
    ax.set_xlabel("t (years after policy start)"); ax.set_ylabel("N(t) (persons)"); ax.legend(frameon=False)
    save(fig, f"{FIGS}/9.png")
    # 10 data: unemployment rate 2018-2025 and implied youth band
    years = sorted(data)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ur = [data[y]["u_rate"] for y in years]
    ax.plot(years, ur, color=C[0], marker="o", markersize=6, label="all ages (Statistics Agency)")
    ax.plot(years, [YOUTH_RATIO * v for v in ur], color=C[1], marker="o", markersize=6, ls="--",
            label=f"youth, assumed ratio {YOUTH_RATIO}")
    ax.axhline(100 * model_u_band, color=INK, lw=1.2, ls=":", label=r"model $u^*$ (baseline)")
    ax.set_ylabel("unemployment rate (%)"); ax.legend(frameon=False, fontsize=8)
    save(fig, f"{FIGS}/10.png")
    # 11 PRCC
    res = lhs
    keys = CONDITIONAL
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.2), sharey=True)
    for ax, name, title in zip(axs, ["N_share", "u"], [r"NEET share $N^*/T^*$", r"youth unemployment $u^*$"]):
        v = [res[name][k]["prcc"] for k in keys]
        ax.barh([SYMB[k] for k in keys], v, color=[C[0] if x < 0 else C[1] for x in v], height=0.6)
        ax.axvline(0, color=INK2, lw=0.8); ax.set_xlim(-1, 1); ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False); ax.set_xlabel("PRCC")
    save(fig, f"{FIGS}/11.png")


# ----------------------------------------------------------------------------- main
def run():
    os.makedirs(FIGS, exist_ok=True)
    data = load_data()
    target_u = YOUTH_RATIO * data[CAL_YEAR]["u_rate"] / 100
    p = dict(BASE)
    p["gamma"] = calibrate_gamma(dict(BASE, gamma=1.0), target_u)
    A, b = matrix(p)
    X = equilibrium(p)
    eig = np.linalg.eigvals(A)
    m = min(p["mu"], p["omega"])
    gate(eig.real.max() <= -m + 1e-10, "spectral bound gate failed (Re lambda must be <= -m)")
    # log-norm (l1) equals -m
    lognorm = max(A[j, j] + sum(abs(A[i, j]) for i in range(5) if i != j) for j in range(5))
    gate(abs(lognorm + m) < 1e-12, "log-norm gate failed")
    # trajectories and the exponential bound ||X(t)-X*||_1 <= e^{-mt} ||X0-X*||_1
    X0 = np.array([5000, 1500, 1000, 1500, 500.0])
    f = lambda t, x: A @ x + b
    tt = np.linspace(0, 80, 801)
    sol = solve_ivp(f, (0, 80), X0, t_eval=tt, rtol=1e-10, atol=1e-8, method="LSODA")
    dev = np.abs(sol.y - X[:, None]).sum(axis=0)
    bound = np.exp(-m * tt) * np.abs(X0 - X).sum()
    gate((dev <= bound * (1 + 1e-6) + 1e-6).all(), "exponential-bound gate failed on trajectory")
    gate((sol.y >= -1e-6).all(), "trajectory non-negativity gate failed")
    T = sol.y.sum(axis=0)
    gate((T <= max(X0.sum(), p["Lam"] / m) * (1 + 1e-9)).all(), "boundedness gate failed")
    phase = []
    for X0i in [np.array([9000, 500, 200, 200, 100.0]), np.array([500, 6000, 3000, 300, 200.0]),
                np.array([500, 300, 300, 8000, 900.0])]:
        s = solve_ivp(f, (0, 80), X0i, t_eval=tt, rtol=1e-10, atol=1e-8, method="LSODA")
        phase.append((s.t, s.y))
    slow = float(np.min(np.abs(eig.real)))
    # local sensitivity (exact) + cross-check
    sens = local_indices(p)
    # sweep beta x gamma
    bs = np.linspace(0.05, 0.8, 60); gs = np.linspace(0.2 * p["gamma"], 2.0 * p["gamma"], 60)
    Z = np.array([[100 * (lambda Y: Y[1] / Y.sum())(equilibrium(dict(p, beta=bb, gamma=gg))) for gg in gs] for bb in bs])
    # policy scenario (same increments as the original manuscript, applied to the new baseline)
    pol = dict(p, beta=p["beta"] + 0.15, gamma=p["gamma"] + 0.20, eta=p["eta"] + 0.15, rho=p["rho"] + 0.10)
    Xp = equilibrium(pol)
    Ap, bp = matrix(pol)
    sp = solve_ivp(lambda t, x: Ap @ x + bp, (0, 20), X, t_eval=np.linspace(0, 20, 801), rtol=1e-10, atol=1e-8)
    N_red = 1 - Xp[1] / X[1]
    t_half = float(sp.t[np.argmax(X[1] - sp.y[1] >= 0.5 * (X[1] - Xp[1]))])
    t_90 = float(sp.t[np.argmax(X[1] - sp.y[1] >= 0.9 * (X[1] - Xp[1]))])
    # data-plausibility of the baseline
    u_star = youth_u(X)
    yrs = sorted(data)
    band = [YOUTH_RATIO * min(data[y]["u_rate"] for y in yrs), YOUTH_RATIO * max(data[y]["u_rate"] for y in yrs)]
    # global sensitivity
    lhs, lhs_q, n, spread, seed = prcc(p)
    make_figures(p, X, A, eig, (sol.t, sol.y), (sol.t, T), phase, sens, (bs, gs, Z),
                 ((sp.t, np.full_like(sp.t, X[1])), (sp.t, sp.y[1]), Xp[1]), data, lhs, u_star)
    out = dict(
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      matplotlib=matplotlib.__version__),
        params=p, status=STATUS, youth_ratio=YOUTH_RATIO, cal_year=CAL_YEAR, target_u=target_u,
        X=dict(zip(NAMES, X.tolist())), T=float(X.sum()), shares=dict(zip(NAMES, (100 * X / X.sum()).tolist())),
        u_star=u_star, eig=[[float(z.real), float(z.imag)] for z in eig], m=m, slowest=slow,
        relax_time=1 / slow, lognorm=lognorm, col_sums=A.sum(axis=0).tolist(),
        sens=sens, policy=dict(params={k: pol[k] for k in ["beta", "gamma", "eta", "rho"]},
                               X=dict(zip(NAMES, Xp.tolist())), N_reduction=N_red,
                               U_change=Xp[2] / X[2] - 1, W_change=Xp[3] / X[3] - 1, M_change=Xp[4] / X[4] - 1,
                               u_star=youth_u(Xp), t_half=t_half, t_90=t_90),
        data=data, youth_band=band,
        lhs=dict(n=n, spread=spread, seed=seed, prcc=lhs, quantiles=lhs_q),
        sweep=dict(Nshare_min=float(Z.min()), Nshare_max=float(Z.max())),
    )
    with open(f"{HERE}/results.json", "w") as fjs:
        json.dump(out, fjs, indent=1, ensure_ascii=False)
    return out


def selftest():
    """Failure controls: each injected fault must trip its gate for the intended reason."""
    ok = True
    def expect(fn, word):
        nonlocal ok
        try:
            fn(); print(f"CONTROL NOT CAUGHT: {word}"); ok = False
        except GateError as e:
            caught = word in str(e)
            print(("caught    " if caught else "WRONG GATE") + f": {word} -> {e}"); ok &= caught
    p = dict(BASE, gamma=0.5)
    # 1. broken flow pair (W -> U added to U but not removed from W): column sum and mass balance must trip
    def broken():
        global matrix
        orig = matrix
        def bad(q):
            A, b = orig(q); A[3, 3] += q["lam"]; return A, b
        matrix = bad
        try:
            equilibrium(p)
        finally:
            matrix = orig
    expect(broken, "gate failed")
    # 2. wrong equilibrium (the original manuscript's numbers) must fail the residual check
    def paper():
        A, b = matrix(dict(BASE, gamma=0.5)); Xp = np.array([4267.96, 2438.31, 1455.708, 1806.15, 242.62])
        gate(np.abs(A @ Xp + b).max() < 1e-6, "residual gate failed (paper X*)")
    expect(paper, "residual gate failed")
    # 3. corrupted data identity must trip
    def baddata():
        global read_row
        orig = read_row
        def bad(fn, code="1700"):
            d = orig(fn, code)
            if fn == "sdmx_data_1313.csv":
                d = {k: v + 10 for k, v in d.items()}
            return d
        read_row = bad
        try:
            load_data()
        finally:
            read_row = orig
    expect(baddata, "data identity")
    # 4. clean run must pass every gate
    try:
        run(); print("clean run: all gates passed")
    except GateError as e:
        print("CLEAN RUN FAILED:", e); ok = False
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    r = run()
    print(json.dumps({k: r[k] for k in ["params", "X", "T", "shares", "u_star", "target_u", "eig", "relax_time",
                                        "policy", "youth_band", "sweep"]}, indent=1, ensure_ascii=False))
    print("local S(N*,p):", {k: round(v["S_N"], 4) for k, v in r["sens"].items()})
    print("local S(u*,p):", {k: round(v["S_u"], 4) for k, v in r["sens"].items()})
    print("PRCC:", {o: {k: round(v["prcc"], 3) for k, v in r["lhs"]["prcc"][o].items()} for o in r["lhs"]["prcc"]})
    print("LHS quantiles:", r["lhs"]["quantiles"])
