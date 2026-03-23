import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt

def generate_fs_data(beta_values, eta_max=10, num_eta_points=100):
    eta = np.linspace(0, eta_max, num_eta_points)
    dataset = []

    for beta in beta_values:
        # y = [f, f', f'']
        def ode(eta, y):
            f, df, d2f = y
            d3f = -f * d2f - beta * (1.0 - df**2)
            return np.vstack((df, d2f, d3f))

        def bc(ya, yb):
            # f(0)=0, f'(0)=0, f'(eta_max)=1
            return np.array([ya[0], ya[1], yb[1] - 1.0])

        y_guess = np.zeros((3, eta.size))
        y_guess[1] = eta / eta_max

        res = solve_bvp(ode, bc, eta, y_guess, tol=1e-5)

        if res.success:
            dataset.append({
                'beta': beta,
                'eta': res.x,
                'u': res.y[1]  # f'
            })

    return dataset

if __name__ == '__main__':
    # Generate data for 50 different wedge angles
    beta_train = np.linspace(-0.15, 1.0, 50)
    train_data = generate_fs_data(beta_train)