import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import bisect

def blasius_system(eta, y):
    """
    Convert 2f^(3)+f^(2)f' = 0 as system of first-order ODEs
    y[0] = f
    y[1] = f'
    y[2] = f^(2)
    """
    f, df, ddf = y
    dddf = -0.5 * f * ddf
    return [df, ddf, dddf]

def shoot(f_0, eta_max=10.0):
    """Integrates ODE given a guess for f^(2)(0) and returns error at infinity"""
    # Boundary conditions (eta=0): f(0)=0 f'(0)=0, f^(2)(0)= f_0
    y0 = [0, 0, f_0]

    # Integrate from eta=0 to eta_max
    sol = solve_ivp(blasius_system, [0, eta_max], y0,
                    t_eval=[eta_max], rtol=1e-8)

    # want f'(eta_max) = 1.0 (substitute for infinity in BC)
    return sol.y[1, -1] - 1.0

# Utilise bisection method to find correct f^(2)(0)
ff_0 = bisect(shoot, 0.1, 1.0)
print(f"Calculated f''(0) (Skin Friction Coefficient): {ff_0:.5f}")

# Generate greoudn truth solution
eta_span = np.linspace(0, 10, 500)
final_sol = solve_ivp(blasius_system, [0,10], [0,0, ff_0], t_eval=eta_span)

# u/U_inf for f' and scale for v
f = final_sol.y[0]
df = final_sol.y[1]
v_scale = 0.5 * (eta_span * df - f)

# Visualisation
plt.figure(figsize=(10, 5))

# Plot u/U_inf
plt.subplot(1, 2, 1)
plt.plot(df, eta_span, 'b-', label="u / $U_\infty$ (Blasius)")
plt.axvline(0.99, color='r', linestyle='--', label="99% Boundary Layer")
plt.ylabel('$\eta$ (Similarity Variable)')
plt.xlabel('Dimensionless Velocity')
plt.title('Horizontal Velocity Profile')
plt.legend()
plt.grid(True)

# Plot v component
plt.subplot(1, 2, 2)
plt.plot(v_scale, eta_span, 'g-', label="v (Scaled)")
plt.ylabel('$\eta$')
plt.xlabel('Vertical Velocity Component')
plt.title('Vertical Velocity Profile')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

