import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

def solve_falkner_skan(beta, eta_max=10.0, n_points=300):
    """
    Solve the Falkner-Skan BVP for given beta

    Returns velocity profile f'(eta)
    """

    def odes(eta, y):
        # y = [f, f', f'']
        f, fp, fpp = y
        return [fp, fpp, -f * fpp - beta * (1.0 - fp ** 2)]

    def boundary_conditions(ya, yb):
        # f(0) = 0,  f'(0) = 0,  f'(eta_max) = 1
        return [ya[0], ya[1], yb[1] - 1.0]

    eta = np.linspace(0, eta_max, n_points)

    y_guess = np.zeros((3, n_points))
    y_guess[1] = 1.0 - np.exp(-eta)
    y_guess[2] = np.exp(-eta)

    sol = solve_bvp(odes, boundary_conditions, eta, y_guess, tol=1e-8, max_nodes=5000)

    if not sol.success:
        raise RuntimeError(f"BVP solver failed for beta={beta:.4f}: {sol.message}")

    return sol.sol(eta)[1]

BETA_MIN = -0.19
BETA_MAX = 2.0
N_BETA = 200
ETA_MAX = 10.0
N_ETA = 300

beta_values = np.linspace(BETA_MIN, BETA_MAX, N_BETA)
eta_grid    = np.linspace(0, ETA_MAX, N_ETA)

print(f"Solving Falkner-Skan for {N_BETA} values of beta ...")
snapshots = []
failed    = []

for beta in beta_values:
    try:
        profile = solve_falkner_skan(beta, eta_max=ETA_MAX, n_points=N_ETA)
        snapshots.append(profile)
    except RuntimeError as e:
        print(f"  WARNING: {e}")
        failed.append(beta)


A = np.column_stack(snapshots)
print(f"Snapshot matrix shape: {A.shape}")

# Singular Value Decomposition
U, sigma, Vt = np.linalg.svd(A, full_matrices=False)

cumulative_energy = np.cumsum(sigma**2) / np.sum(sigma**2)

# common threshold
for threshold in [0.99, 0.999, 0.9999, 0.99999]:
    n_modes = int(np.searchsorted(cumulative_energy, threshold)) + 1
    print(f"  {threshold * 100:.3f}% energy  -->  {n_modes} modes")

print(f"\nFirst 10 singular values: {sigma[:10].round(6)}")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# --- Panel A: singular value decay ---
ax = axes[0]
ax.semilogy(range(1, 21), sigma[:20], 'o-', color='steelblue',
            markersize=5, linewidth=1.5)
ax.set_xlabel("Mode index", fontsize=11)
ax.set_ylabel("Singular value", fontsize=11)
ax.set_title("Singular Value Decay", fontsize=12)
ax.set_xlim(0.5, 20.5)
ax.grid(True, which="both", linestyle="--", alpha=0.4)

# --- Panel B: cumulative energy (zoomed to first 20 modes) ---
ax = axes[1]
n_show = 20
ax.plot(range(1, n_show + 1), cumulative_energy[:n_show] * 100,
        'o-', color='steelblue', markersize=5, linewidth=1.5)

ax.set_xlabel("Number of modes  (p)", fontsize=11)
ax.set_ylabel("Cumulative energy (%)", fontsize=11)
ax.set_title("Cumulative Energy", fontsize=12)
ax.set_xlim(0.5, n_show + 0.5)
ax.set_ylim(99, 100.05)
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)

plt.suptitle("Proper Orthogonal Decomposition of Falkner–Skan Solution Family")
plt.tight_layout()
plt.savefig("figures/pod_analysis.png", dpi=300)
print("\nFigure saved to figures/pod_analysis.png")
plt.show()


