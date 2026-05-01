import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': 0.5})

def analyze_bifurcation():
    beta_vals = np.linspace(-0.1988, 0.0, 100)
    eta_max = 10.0

    upper_alpha = []
    lower_alpha = []
    valid_betas_upper = []
    valid_betas_lower = []

    for beta in beta_vals:
        def ode_ivp(eta, y):
            f, df, d2f = y
            return [df, d2f, -f * d2f - beta * (1.0 - df ** 2)]

        def shooting_residual(s):
            sol = solve_ivp(ode_ivp, [0, eta_max], [0.0, 0.0, s])
            return sol.y[1, -1] - 1.0

        # Search Upper Branch (Attached Flow)
        try:
            res_upper = root_scalar(shooting_residual, bracket=[0.0, 0.5], method='brentq')
            upper_alpha.append(res_upper.root)
            valid_betas_upper.append(beta)
        except ValueError:
            pass

        # Search Lower Branch (Reversed Flow)
        # Stewartson's reversed flow exists for beta < 0
        if beta <= 0.0:
            try:
                res_lower = root_scalar(shooting_residual, bracket=[-0.15, 0.0], method='brentq')
                lower_alpha.append(res_lower.root)
                valid_betas_lower.append(beta)
            except ValueError:
                pass

    plt.figure(figsize=(8, 6))
    plt.plot(valid_betas_upper, upper_alpha, 'b-', lw=2, label="Upper Branch (Attached Flow)")
    plt.plot(valid_betas_lower, lower_alpha, 'r--', lw=2, label="Lower Branch (Reversed Flow)")

    # Mark the bifurcation point
    plt.plot(-0.1988, 0, 'ko', markersize=8, label="Bifurcation Point (Separation)")

    plt.title("Falkner-Skan Saddle-Node Bifurcation")
    plt.xlabel(r"Pressure Gradient Parameter ($\beta$)")
    plt.ylabel(r"Wall Shear Stress $\alpha = f''(0)$")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/bifurcation_diagram.png", dpi=300)
    print("Bifurcation diagram saved.")
    plt.show()


if __name__ == '__main__':
    analyze_bifurcation()