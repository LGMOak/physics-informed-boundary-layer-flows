import torch
import numpy as np
import matplotlib.pyplot as plt
from blasius_pinn import VanillaPINN, ExpAnsatzPINN


# Define NTK computation inline just in case it got lost in your branch swapping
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
    eigenvalues, _ = np.linalg.eigh(K)
    return K, np.sort(eigenvalues)[::-1]


device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")

# Set default styling
plt.rcParams.update({
    'axes.grid': True,
    'grid.alpha': 0.4,
    'grid.linestyle': '--',
    'font.size': 12
})


def analyze_ntk():
    print("Computing NTK and Condition Numbers (This takes a few seconds)...")

    # 1. Load Models
    vanilla_model = VanillaPINN().to(device)
    exp_model = ExpAnsatzPINN().to(device)

    try:
        # Note: Make sure these filenames match exactly what your training script saved
        vanilla_model.load_state_dict(torch.load("data/vanilla_pinn.pth", map_location=device, weights_only=True))
        exp_model.load_state_dict(torch.load("data/exp_ansatz_pinn.pth", map_location=device, weights_only=True))
    except FileNotFoundError:
        print("Could not find the .pth files. Make sure you trained them on this branch!")
        return

    # 2. Compute NTK over the spatial domain
    eta_np = np.linspace(0, 10, 200)
    ntk_eta = torch.tensor(eta_np, dtype=torch.float32).view(-1, 1).to(device)

    K_van, eig_van = compute_ntk(vanilla_model, ntk_eta)
    K_exp, eig_exp = compute_ntk(exp_model, ntk_eta)

    diag_van = np.diag(K_van)
    diag_exp = np.diag(K_exp)

    # 3. Calculate Robust Stiffness Metrics
    # Filter out numerical floating-point noise (keep eigenvalues > 1e-10)
    eig_van_clean = eig_van[eig_van > 1e-10]
    eig_exp_clean = eig_exp[eig_exp > 1e-10]

    # Standard Condition Number of the effective rank
    cond_van = eig_van_clean[0] / eig_van_clean[-1]
    cond_exp = eig_exp_clean[0] / eig_exp_clean[-1]

    # Spectral Bias Ratio (Max / Mean) - Very common in PINN literature
    bias_van = eig_van[0] / np.mean(eig_van_clean)
    bias_exp = eig_exp[0] / np.mean(eig_exp_clean)

    print("\n--- NTK Mathematical Diagnostics ---")
    print(f"Vanilla PINN:")
    print(f"  Max Eigenvalue : {eig_van[0]:.2e}")
    print(f"  Condition Num  : {cond_van:.2e}")
    print(f"  Spectral Bias  : {bias_van:.2e}")
    print(f"\nExp Ansatz:")
    print(f"  Max Eigenvalue : {eig_exp[0]:.2e}")
    print(f"  Condition Num  : {cond_exp:.2e}")
    print(f"  Spectral Bias  : {bias_exp:.2e}")
    print("------------------------------------\n")
    # 4. Create the 1x2 Plot
    plt.figure(figsize=(14, 6))

    # --- PLOT 1: Local NTK Diagonal K(x,x) ---
    ax1 = plt.subplot(1, 2, 1)
    ax1.axvspan(0, 5, color='gray', alpha=0.15, label='Approx. Boundary Layer')

    ax1.plot(eta_np, diag_van, 'r-', lw=2.5, label='Vanilla PINN')
    ax1.plot(eta_np, diag_exp, 'b-', lw=2.5, label='Exp Ansatz (Proposed)')

    ax1.set_title("Pointwise NTK Diagonal: $\mathbf{K}(\eta, \eta)$ \n(Local Learning Rate)")
    ax1.set_xlabel(r"Similarity Variable ($\eta$)")
    ax1.set_ylabel(r"$\mathbf{K}(\eta, \eta)$ Magnitude (Log Scale)")
    ax1.set_yscale('log')
    ax1.legend()

    # --- PLOT 2: Eigenspectrum ---
    ax2 = plt.subplot(1, 2, 2)
    ax2.semilogy(eig_van, 'ro-', markersize=4, label=f'Vanilla PINN')
    ax2.semilogy(eig_exp, 'bo-', markersize=4, label=f'Exp Ansatz')

    ax2.set_title("NTK Eigenvalue Spectrum \n(Global Optimization Conditioning)")
    ax2.set_xlabel(r"Eigenvalue Index ($i$)")
    ax2.set_ylabel(r"Eigenvalue $\lambda_i$ (Log Scale)")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("figures/ntk_final_analysis.png", dpi=300)
    print("Saved beautiful plot to figures/ntk_final_analysis.png")
    plt.show()


if __name__ == "__main__":
    analyze_ntk()