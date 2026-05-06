import torch
import numpy as np
import matplotlib.pyplot as plt
from fs_deeponet import DeepONet

plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': 0.5})


def plot_minimum_eigenvalue():
    device = torch.device("cpu")
    model = DeepONet().to(device)

    try:
        model.load_state_dict(torch.load('data/fs_deeponet.pth', map_location=device, weights_only=True))
    except FileNotFoundError:
        print("Error: data/fs_deeponet.pth not found.")
        return

    model = model.double()
    model.eval()

    beta_test_vals = [2.0, 4/3, 1.0000, 0.5000, 0.0000, -0.1000, -0.1200, -0.1500, -0.1800, -0.1988]
    N_points = 50

    min_eigenvalues = []

    for beta in beta_test_vals:
        tensor_beta = torch.full((N_points, 1), beta, dtype=torch.float64, device=device)
        tensor_eta = torch.linspace(0, 10.0, N_points, dtype=torch.float64,
                                    requires_grad=True, device=device).view(-1,1)

        f_pred = model(tensor_beta, tensor_eta)
        df = torch.autograd.grad(f_pred, tensor_eta, grad_outputs=torch.ones_like(f_pred), create_graph=True)[0]
        ddf = torch.autograd.grad(df, tensor_eta, grad_outputs=torch.ones_like(df), create_graph=True)[0]
        dddf = torch.autograd.grad(ddf, tensor_eta, grad_outputs=torch.ones_like(ddf), create_graph=True)[0]

        ode_residual = dddf + f_pred * ddf + tensor_beta * (1.0 - df ** 2)

        J = []
        for i in range(N_points):
            model.zero_grad()
            res_i = ode_residual[i]
            grads = torch.autograd.grad(res_i, model.branch.parameters(), retain_graph=True)
            grad_vec = torch.cat([g.contiguous().view(-1) for g in grads])
            J.append(grad_vec.detach().numpy())

        J = np.array(J)

        # Calculate SVD
        _, singular_values, _ = np.linalg.svd(J)

        # The minimum eigenvalue of the NTK is the square of the minimum singular value of J
        min_sv = np.min(singular_values[singular_values > 1e-13])  # Filter float64 noise
        lambda_min = min_sv ** 2

        min_eigenvalues.append(lambda_min)
        print(f"β = {beta:7.4f} | Min Eigenvalue (λ_min) = {lambda_min:.3e}")

    plt.figure(figsize=(10, 6))
    plt.plot(beta_test_vals, min_eigenvalues, 'b-o', linewidth=2, markersize=8)

    plt.axvspan(0, 2.0, color='green', alpha=0.1, label='Accelerating Flow ($\\beta > 0$)')
    plt.axvspan(-0.1988, 0, color='red', alpha=0.1, label='Decelerating Flow ($\\beta < 0$)')
    plt.axvline(-0.1988, color='k', linestyle='--', label='Separation Limit')

    plt.yscale('log')
    plt.title('NTK Minimum Eigenvalue ($\lambda_{min}$)')
    plt.xlabel(r'Pressure Gradient Parameter ($\beta$)')
    plt.ylabel(r'Minimum Eigenvalue $\lambda_{min}$')
    plt.legend()
    plt.tight_layout()

    plt.savefig('figures/domain_lambda_min.png', dpi=300)
    print("\nSaved plot to figures/domain_lambda_min.png")
    plt.show()


if __name__ == '__main__':
    plot_minimum_eigenvalue()