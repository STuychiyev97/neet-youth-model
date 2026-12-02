"""
Численное решение модели Б (E, N, U, W, M) и график траекторий.

Запуск:  python3 plot_solution.py
Результат: numerical_solution.png, .pdf и .eps в текущей папке.

Требуется: numpy, scipy, matplotlib.
Параметры — базовые из статьи (Таблица 3); gamma откалибрована в neet_model.py.
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------- параметры (yr^-1) ----------
p = dict(
    Lam=1000.0,                     # приток в когорту, чел./год
    alpha=0.12, kU=0.15, kW=0.10,   # E -> N, E -> U, E -> W
    rho=0.15, beta=0.40, eta=0.20,  # N -> E, N -> U, N -> W
    gamma=1.8744484524054719,       # U -> W (калибровка, 2025 г.)
    sigma=0.10, theta=0.05,         # U -> N, U -> M
    delta=0.08, lam=0.15,           # W -> N, W -> U
    phiU=0.18, phiN=0.12,           # M -> U, M -> N
    mu=0.10, omega=0.10,            # выход из когорты
)


def rhs(t, X, p):
    E, N, U, W, M = X
    dE = p["Lam"] + p["rho"]*N - (p["alpha"] + p["kU"] + p["kW"] + p["mu"])*E
    dN = (p["alpha"]*E + p["sigma"]*U + p["delta"]*W + p["phiN"]*M
          - (p["beta"] + p["eta"] + p["rho"] + p["mu"])*N)
    dU = (p["kU"]*E + p["beta"]*N + p["lam"]*W + p["phiU"]*M
          - (p["gamma"] + p["sigma"] + p["theta"] + p["mu"])*U)
    dW = p["kW"]*E + p["eta"]*N + p["gamma"]*U - (p["delta"] + p["lam"] + p["mu"])*W
    dM = p["theta"]*U - (p["phiU"] + p["phiN"] + p["omega"])*M
    return [dE, dN, dU, dW, dM]


def equilibrium(p):
    """X* = -A^{-1} b: решаем rhs(X) = 0 как линейную систему."""
    f0 = np.array(rhs(0, np.zeros(5), p))                 # = b
    A = np.column_stack([np.array(rhs(0, e, p)) - f0 for e in np.eye(5)])
    return np.linalg.solve(A, -f0)


# ---------- численное решение ----------
X0 = [5000, 1500, 1000, 1500, 500]      # начальные условия
t_end = 80
t = np.linspace(0, t_end, 801)
sol = solve_ivp(rhs, (0, t_end), X0, args=(p,), t_eval=t,
                method="LSODA", rtol=1e-10, atol=1e-8)
assert sol.success, sol.message

Xs = equilibrium(p)
# контроль: невязка равновесия и сходимость решения к нему
assert np.abs(rhs(0, Xs, p)).max() < 1e-8
assert np.abs(sol.y[:, -1] - Xs).max() < 1e-2 * Xs.max()
print("X* =", dict(zip("ENUWM", np.round(Xs, 2))), " T* =", round(Xs.sum(), 2))

# ---------- график ----------
names = ["E(t) — education/training", "N(t) — NEET (inactive)",
         "U(t) — job search", "W(t) — employed", "M(t) — labour migration"]
colors = ["#257de0", "#f47230", "#00b894", "#7b5cd6", "#e0457b"]

fig, ax = plt.subplots(figsize=(8, 4.8))
for i in range(5):
    ax.plot(sol.t, sol.y[i], color=colors[i], lw=2, label=names[i])
    ax.axhline(Xs[i], color=colors[i], lw=1, ls="--")
ax.set_xlabel("t (years)")
ax.set_ylabel("number of persons")
ax.set_xlim(0, t_end)
ax.set_ylim(bottom=0)
ax.grid(color="#e6e6e6", linewidth=0.6)
ax.legend(frameon=False, fontsize=9, loc="center right")
ax.set_title("Numerical solution of the model (dashed lines: equilibrium $X^*$)", fontsize=11)
fig.tight_layout()
fig.savefig("numerical_solution.png", dpi=300)
fig.savefig("numerical_solution.pdf")
fig.savefig("numerical_solution.eps")
print("saved numerical_solution.png / .pdf / .eps")
