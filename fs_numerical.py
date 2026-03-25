import numpy as np
from scipy.integrate import solve_bvp


def generate_fs_data(beta_values, eta_max=10.0, num_eta_points=100):
    betas_input = np.array(beta_values)
    eta_eval = np.linspace(0, eta_max, num_eta_points)
    dataset = []

    for beta in betas_input:
        y_guess_bvp = np.zeros((3, num_eta_points))
        y_guess_bvp[1] = eta_eval / eta_max  # Linear velocity guess

        def ode_bvp(eta, y):
            f, df, d2f = y
            return np.vstack((df, d2f, -f * d2f - beta * (1.0 - df ** 2)))

        def bc_bvp(ya, yb):
            return np.array([ya[0], ya[1], yb[1] - 1.0])

        res = solve_bvp(ode_bvp, bc_bvp, eta_eval, y_guess_bvp, tol=1e-5)

        if res.success:
            dataset.append({'beta': beta, 'eta': res.x, 'u': res.y[1]})

    return dataset


if __name__ == '__main__':
    beta_train = np.linspace(-0.1988, 4/3, 65)
    train_data = generate_fs_data(beta_train)
    print(f"Successfully generated {len(train_data)} exact profiles.")