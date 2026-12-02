"""
Variant of the baseline for the national youth band of Uzbekistan (18-30 years, 12 years):
mu = omega = 1/12 instead of 0.1 (ILO band 15-24, 10 years). Everything else as in neet_model.py.

Two readings of the anchoring parameter gamma are computed:
  (a) gamma held at the ILO-baseline calibrated value;
  (b) gamma re-calibrated so that the youth unemployment rate equals the same target
      u* = 2.5 x 4.75 % (2025). The ratio 2.5 refers to ages 15-24, so (b) is an assumption.

Writes results_national.json next to the working directory. Uses the gates of neet_model.py
(residual, mass balance, column sums, Metzler, non-negativity) and adds the spectral bound.
"""
import json, sys, os
import numpy as np
from scipy.integrate import solve_ivp

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neet_model as nm  # noqa: E402

KEYS_N = ["delta", "beta", "alpha", "eta", "rho"]
KEYS_U = ["gamma", "lam", "delta", "kW", "kU"]


def summarise(p, label):
    A, b = nm.matrix(p)
    X = nm.equilibrium(p)                       # gates inside
    eig = np.linalg.eigvals(A)
    m = min(p["mu"], p["omega"])
    nm.gate(eig.real.max() <= -m + 1e-10, f"{label}: spectral bound gate failed")
    nm.gate(abs(X.sum() - p["Lam"] / p["mu"]) < 1e-6 * X.sum(), f"{label}: T* = Lam/mu gate failed")
    sens = nm.local_indices(p)                  # exact indices + finite-difference cross-check gate
    pol = dict(p, beta=p["beta"] + 0.15, gamma=p["gamma"] + 0.20, eta=p["eta"] + 0.15, rho=p["rho"] + 0.10)
    Xp = nm.equilibrium(pol)
    Ap, bp = nm.matrix(pol)
    sp = solve_ivp(lambda t, x: Ap @ x + bp, (0, 20), X, t_eval=np.linspace(0, 20, 801), rtol=1e-10, atol=1e-8)
    t_half = float(sp.t[np.argmax(X[1] - sp.y[1] >= 0.5 * (X[1] - Xp[1]))])
    t_90 = float(sp.t[np.argmax(X[1] - sp.y[1] >= 0.9 * (X[1] - Xp[1]))])
    return dict(
        mu=p["mu"], omega=p["omega"], gamma=p["gamma"],
        X=dict(zip(nm.NAMES, X.tolist())), T=float(X.sum()),
        shares=dict(zip(nm.NAMES, (100 * X / X.sum()).tolist())),
        neet_ilo_share=float(100 * (X[1] + X[2]) / X.sum()),
        u_star=float(nm.youth_u(X)),
        eig=sorted(float(z.real) for z in eig), max_abs_imag=float(np.abs(eig.imag).max()),
        S_N={k: sens[k]["S_N"] for k in KEYS_N}, S_u={k: sens[k]["S_u"] for k in KEYS_U},
        policy=dict(N_reduction=float(1 - Xp[1] / X[1]), u_star=float(nm.youth_u(Xp)), t_half=t_half, t_90=t_90),
    )


def main(out_dir="."):
    base = json.load(open(os.path.join(HERE, "results.json")))
    p_ilo = dict(base["params"])
    target_u = base["target_u"]
    nat = dict(p_ilo, mu=1 / 12, omega=1 / 12)
    res = dict(
        note="national band 18-30: mu = omega = 1/12; (a) gamma fixed, (b) gamma re-calibrated to the ILO-band target",
        ilo=summarise(p_ilo, "ILO"),
        national_a=summarise(nat, "national (a)"),
    )
    g_b = nm.calibrate_gamma(dict(nat, gamma=1.0), target_u)
    res["national_b"] = summarise(dict(nat, gamma=g_b), "national (b)")
    # the ILO row must reproduce results.json exactly (a check that can fail)
    nm.gate(abs(res["ilo"]["X"]["N"] - base["X"]["N"]) < 1e-9 and abs(res["ilo"]["u_star"] - base["u_star"]) < 1e-12,
            "ILO row does not reproduce results.json")
    nm.gate(abs(res["national_b"]["u_star"] - target_u) < 1e-9, "re-calibration gate failed")
    with open(os.path.join(out_dir, "results_national.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main(HERE)
