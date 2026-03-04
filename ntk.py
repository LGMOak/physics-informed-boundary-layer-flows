import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from blasius_pinn import BlasiusPINN

device = torch.device("xpu" if torch.cuda.is_available() else "cpu")

def compute_empirical_ntk(model, x_points):
    """Computes the empirical NTK by calculating the Jacobian J and K = J @ J.T"""
    model.eval()
    N = x_points.shape[0]
    jacobian = []

    for i in range(N):
        model.zero_grad()
        out = model(x_points[i:i + 1])
        out.backward()
        grads = [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
        jacobian.append(torch.cat(grads).detach().cpu().numpy())

    J = np.array(jacobian)
    K = J @ J.T
    eigenvalues, _ = np.linalg.eigh(K)
    return np.sort(eigenvalues)[::-1]


def main():
    torch.manual_seed(99)
    np.random.seed(99)

    # 2. Define the hyperparameter sweep and colormap
    sigmas = [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
    colors = cm.viridis(np.linspace(0, 1, len(sigmas)))

    # Generate collocation points specifically for the NTK evaluation
    ntk_eta = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    plt.figure(figsize=(8, 6))

    for sigma, color in zip(sigmas, colors):
        print(f"Computing Epoch 0 NTK for sigma = {sigma}...")

        model = BlasiusPINN(scale=sigma, m=1024).to(device)

        # Compute NTK immediately before optimisation
        eigenvalues = compute_empirical_ntk(model, ntk_eta)

        plt.semilogy(eigenvalues, '.-', color=color, label=f"$\sigma$ = {sigma}")

    plt.title("NTK Eigenvalue Spectrum")
    plt.xlabel("Index (i)")
    plt.ylabel("Eigenvalue $\lambda_i$")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig("epoch0_ntk_spectrum_rff.png", bbox_inches='tight')
    print("Saved plots successfully.")

    plt.show()


if __name__ == "__main__":
    main()