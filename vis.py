import torch
import numpy as np
import matplotlib.pyplot as plt
from blasius_pinn import VanillaPINN, ExactAnsatzPINN


def compute_ntk(model, x_points):
    model.eval()
    N = x_points.shape[0]
    jacobian = []

    for i in range(N):
        model.zero_grad()
        out = model(x_points[i:i + 1])
        out.backward()
        grads = torch.cat([p.grad.view(-1) for p in model.parameters() if p.grad is not None])
        jacobian.append(grads.detach().cpu().numpy())

    J = np.array(jacobian)
    K = J @ J.T

    # Calculate eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(K)

    # eigh returns in ascending order, we need descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    return K, eigenvalues, eigenvectors


device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")

plt.rcParams.update({
    'axes.grid': True,
    'grid.alpha': 0.4,
    'grid.linestyle': '--',
    'font.size': 12
})


def analyse_ntk():
    print("Computing NTK and Condition Numbers (This takes a few seconds)...")

    vanilla_model = VanillaPINN().to(device)
    exact_model = ExactAnsatzPINN().to(device)

    try:
        vanilla_model.load_state_dict(torch.load("data/vanilla_pinn.pth", map_location=device, weights_only=True))
        exact_model.load_state_dict(torch.load("data/exact_ansatz_pinn.pth", map_location=device, weights_only=True))
    except FileNotFoundError:
        print("Could not find the .pth files!")
        return

    eta_np = np.linspace(0, 10, 200)
    ntk_eta = torch.tensor(eta_np, dtype=torch.float32).view(-1, 1).to(device)

    K_van, eig_van, evecs_van = compute_ntk(vanilla_model, ntk_eta)
    K_exact, eig_exact, evecs_exact = compute_ntk(exact_model, ntk_eta)

    diag_van = np.diag(K_van)
    diag_exact = np.diag(K_exact)

    # Calculate Robust Stiffness Metrics (Filter floating point noise)
    eig_van_clean = eig_van[eig_van > 1e-10]
    eig_exact_clean = eig_exact[eig_exact > 1e-10]

    bias_van = eig_van[0] / np.mean(eig_van_clean)
    bias_exact = eig_exact[0] / np.mean(eig_exact_clean)

    print("\n--- NTK Mathematical Diagnostics ---")
    print(f"Soft-Constrained PINN Max Eigenvalue: {eig_van[0]:.2e}")
    print(f"Exact Ansatz Max Eigenvalue: {eig_exact[0]:.2e}")
    print("------------------------------------\n")

    # ==========================================
    # FIGURE 1: NTK DIAGNOSTICS (1x2)
    # ==========================================
    plt.figure(figsize=(14, 6))

    ax1 = plt.subplot(1, 2, 1)
    ax1.axvspan(0, 5, color='gray', alpha=0.15, label='Approx. Boundary Layer')
    ax1.plot(eta_np, diag_van, 'r-', lw=2.5, label='Soft-Constrained PINN')
    ax1.plot(eta_np, diag_exact, 'b-', lw=2.5, label='Exact Ansatz')
    ax1.set_title("NTK Diagonal: $\mathbf{K}(\eta, \eta)$")
    ax1.set_xlabel(r"Similarity Variable ($\eta$)")
    ax1.set_ylabel(r"$\mathbf{K}(\eta, \eta)$ Magnitude")
    ax1.set_yscale('log')
    ax1.legend()

    ax2 = plt.subplot(1, 2, 2)
    ax2.semilogy(eig_van, 'ro-', markersize=3, label='Soft-Constrained PINN')
    ax2.semilogy(eig_exact, 'bo-', markersize=3, label='Exact Ansatz')
    ax2.set_title("NTK Eigenvalue Spectrum")
    ax2.set_xlabel(r"Eigenvalue Index ($i$)")
    ax2.set_ylabel(r"Eigenvalue $\lambda_i$")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("figures/ntk_diagnostics.png", dpi=300)
    print("Saved Figure 1: ntk_diagnostics.png")
    plt.show()

    # ==========================================
    # FIGURE 2: EIGENVECTORS (1x2)
    # ==========================================
    plt.figure(figsize=(14, 6))

    # Left Plot: Dominant Eigenvector (Easy to learn)
    ax3 = plt.subplot(1, 2, 1)
    ax3.plot(eta_np, evecs_exact[:, 0], 'g-', lw=2.5)
    ax3.set_title(f"Dominant Eigenvector ($i=0$) \nFast Convergence ($\lambda_0 = {eig_exact[0]:.1e}$)")
    ax3.set_xlabel(r"Similarity Variable ($\eta$)")
    ax3.set_ylabel("Eigenvector Amplitude")

    # Right Plot: Minor Eigenvector
    clean_tail_index = 80
    ax4 = plt.subplot(1, 2, 2)
    ax4.plot(eta_np, evecs_exact[:, clean_tail_index], 'purple', lw=2.0)
    ax4.set_title(
        f"Minor Eigenvector ($i={clean_tail_index}$) \nSlow Convergence ($\lambda_{{{clean_tail_index}}} = {eig_exact[clean_tail_index]:.1e}$)")
    ax4.set_xlabel(r"Similarity Variable ($\eta$)")
    ax4.set_ylabel("Eigenvector Amplitude")

    plt.tight_layout()
    plt.savefig("figures/ntk_eigenvectors.png", dpi=300)
    print("Saved Figure 2: ntk_eigenvectors.png")
    plt.show()


if __name__ == "__main__":
    analyse_ntk()