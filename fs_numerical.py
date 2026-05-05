import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root_scalar


def generate_fs_data(beta_values, eta_max=10.0, num_eta_points=100):
    betas_input = np.array(beta_values)
    eta_eval = np.linspace(0, eta_max, num_eta_points)
    dataset = []

    # Initial guess for BVP (used for beta >= 0)
    y_guess_bvp = np.zeros((3, num_eta_points))
    y_guess_bvp[1] = eta_eval / eta_max

    for beta in betas_input:
        if beta >= 0.0:
            def ode_bvp(eta, y):
                f, df, d2f = y
                return np.vstack((df, d2f, -f * d2f - beta * (1.0 - df ** 2)))

            def bc_bvp(ya, yb):
                return np.array([ya[0], ya[1], yb[1] - 1.0])

            res = solve_bvp(ode_bvp, bc_bvp, eta_eval, y_guess_bvp, tol=1e-5)

            if res.success:
                y_exact = res.sol(eta_eval)
                dataset.append({'beta': beta, 'eta': eta_eval, 'u': y_exact[1]})
                y_guess_bvp = y_exact  # Update guess for next positive beta
            else:
                print(f"Warning: solve_bvp failed for beta = {beta}")

        else:
            def ode_ivp(eta, y):
                f, df, d2f = y
                return [df, d2f, -f * d2f - beta * (1.0 - df ** 2)]

            def shooting_residual(s):
                """Integrates outward; returns how far off the freestream velocity is."""
                sol = solve_ivp(ode_ivp, [0, eta_max], [0.0, 0.0, s], dense_output=True)
                return sol.y[1, -1] - 1.0  # Target: f'(10) = 1.0

            try:
                # brentq root finder (bracketed roots combining secant and bisection method).
                # look only between s=0.0 (Separation) and s=0.5 (Blasius is approx 0.47)
                res_root = root_scalar(shooting_residual, bracket=[0.0, 0.5], method='brentq')

                # solve the curve one last time to get full profile
                s_exact = res_root.root
                sol_final = solve_ivp(ode_ivp, [0, eta_max], [0.0, 0.0, s_exact], t_eval=eta_eval)

                if sol_final.success:
                    dataset.append({'beta': beta, 'eta': sol_final.t, 'u': sol_final.y[1]})

            except ValueError:
                print(f"Warning: Shooting method failed to bracket root for beta = {beta}")

    return dataset


if __name__ == '__main__':
    beta_train = np.linspace(-0.15, 1.0, 50)
    train_data = generate_fs_data(beta_train)
    print(f"Successfully generated {len(train_data)} exact profiles.")