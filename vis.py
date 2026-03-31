import torch
import numpy as np
import matplotlib.pyplot as plt
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def plot_stress_test(model, ansatz_type):
    # Define the two test cases
    test_betas = [0.5, -0.198838]
    colors = ['blue', 'red']
    labels = ['Accelerating ($\\beta=0.5$)', 'Separation ($\\beta=-0.1988$)']

    eta_vals = np.linspace(0, 10, 100)
    tensor_eta = torch.tensor(eta_vals, dtype=torch.float32).view(-1, 1)

    plt.figure(figsize=(8, 6))

    # Get Numerical Ground Truth (Assuming this function works as expected)
    try:
        gt_data = generate_fs_data(test_betas, num_eta_points=100)
        # Add plotting for gt_data here if you want ground truth lines on the stress test
    except Exception as e:
        pass  # Skipping GT generation if fs_numerical is not perfectly set up yet

    model.eval()
    for i, beta in enumerate(test_betas):
        tensor_beta = torch.full((100, 1), beta, dtype=torch.float32)
        tensor_eta_test = torch.linspace(0, 10, 100).view(-1, 1).requires_grad_(True)

        f_out = model(tensor_beta, tensor_eta_test)

        # Compute the velocity f' = df/d_eta
        pred_u = torch.autograd.grad(
            f_out, tensor_eta_test,
            grad_outputs=torch.ones_like(f_out),
            create_graph=False
        )[0].detach().numpy().flatten()

        # Now plot pred_u vs eta_vals
        plt.plot(eta_vals, pred_u, '-', color=colors[i], label=labels[i])

    plt.axhline(1.0, color='black', ls=':', alpha=0.5)
    plt.xlabel('$\\eta$ (Similarity Variable)')
    plt.ylabel("$f'(\\eta)$ (Velocity Ratio)")
    plt.title(f'DeepONet Stress Test ({ansatz_type.upper()} Ansatz)')
    plt.legend()
    plt.grid(True, ls=':', alpha=0.6)

    filename = f'figures/stress_test_{ansatz_type}.png'
    plt.savefig(filename)
    print(f"Saved {filename}")
    plt.close()


def plot_skin_friction(model, ansatz_type):
    # Sweep beta from separation to accelerating flow
    beta_range = np.linspace(-0.1988, 1.0, 30)
    pred_f_double_prime_0 = []

    model.eval()
    for beta in beta_range:
        eta_wall = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
        beta_tensor = torch.tensor([[beta]], dtype=torch.float32)

        u_wall = model(beta_tensor, eta_wall)

        # Calculate du/d_eta at the wall
        f_pp_0 = torch.autograd.grad(u_wall, eta_wall,
                                     grad_outputs=torch.ones_like(u_wall),
                                     create_graph=False)[0]

        pred_f_double_prime_0.append(f_pp_0.item())

    plt.figure(figsize=(8, 5))
    plt.plot(beta_range, pred_f_double_prime_0, 'ro-', markersize=4, label='DeepONet $f\'\'(0)$')

    # Add a horizontal line at 0 - the theoretical separation point
    plt.axhline(0, color='black', lw=1, ls='-')
    plt.axvline(-0.1988, color='gray', lw=1, ls='--', label='Hartree Limit')

    plt.xlabel('Wedge Parameter $\\beta$')
    plt.ylabel('Wall Shear $f\'\'(0)$')
    plt.title(f'Predicted Skin Friction ({ansatz_type.upper()} Ansatz)')
    plt.grid(True, ls='--', alpha=0.5)
    plt.legend()

    filename = f'figures/skin_friction_curve_{ansatz_type}.png'
    plt.savefig(filename)
    print(f"Saved {filename}")
    plt.close()


def print_skin_friction_stats(model, ansatz_type):
    test_betas = [1.0, 0.5, 0.0, -0.15, -0.1988]

    print("\n" + "=" * 45)
    print(f"Stats for {ansatz_type.upper()} Ansatz")
    print(f"{'Beta':>10} | {'Predicted f''(0)':>15}")
    print("-" * 45)

    model.eval()
    for beta in test_betas:
        eta_wall = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
        beta_tensor = torch.tensor([[beta]], dtype=torch.float32)

        f = model(beta_tensor, eta_wall)
        f_p = torch.autograd.grad(f, eta_wall, create_graph=True)[0]
        f_pp_0 = torch.autograd.grad(f_p, eta_wall)[0]

        print(f"{beta:10.4f} | {f_pp_0.item():15.6f}")
    print("=" * 45 + "\n")


def compare_ansatz_robustness():
    print("Generating Parametric Robustness Comparison...")

    # Load both models
    model_poly = DeepONet(ansatz='poly')
    try:
        model_poly.load_state_dict(torch.load('data/pi_deeponet_poly.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Could not find data/pi_deeponet_poly.pth. Skipping comparison.")
        return
    model_poly.eval()

    model_exp = DeepONet(ansatz='exp')
    try:
        model_exp.load_state_dict(torch.load('data/pi_deeponet_exp.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Could not find data/pi_deeponet_exp.pth. Skipping comparison.")
        return
    model_exp.eval()

    beta_range = np.linspace(-0.1988, 1.0, 50)
    poly_f_pp, exp_f_pp = [], []

    for beta in beta_range:
        eta_wall = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
        beta_tensor = torch.tensor([[beta]], dtype=torch.float32)

        # Evaluate Poly
        u_poly = model_poly(beta_tensor, eta_wall)
        f_p_poly = torch.autograd.grad(u_poly, eta_wall, create_graph=True)[0]
        f_pp_poly = torch.autograd.grad(f_p_poly, eta_wall)[0]
        poly_f_pp.append(f_pp_poly.item())

        # Evaluate Exp
        u_exp = model_exp(beta_tensor, eta_wall)
        f_p_exp = torch.autograd.grad(u_exp, eta_wall, create_graph=True)[0]
        f_pp_exp = torch.autograd.grad(f_p_exp, eta_wall)[0]
        exp_f_pp.append(f_pp_exp.item())

    plt.figure(figsize=(10, 6))

    # Plotting the data
    plt.plot(beta_range, poly_f_pp, 'r--', linewidth=2, label="Polynomial Ansatz ($x^2$)")
    plt.plot(beta_range, exp_f_pp, 'b-', linewidth=2, label="Exponential Ansatz ($(1-e^{-x})^2$)")

    # Ground truth markers
    plt.plot(-0.1988, 0, 'ko', markersize=8, label="Theoretical Separation Point")
    plt.axhline(0, color='black', lw=1, ls='-')
    plt.axvline(-0.1988, color='gray', lw=1, ls=':')

    plt.xlabel('Pressure Gradient Parameter ($\\beta$)')
    plt.ylabel('Wall Shear Stress $f\'\'(0)$')
    plt.title('Parametric Spectral Bias:\nAnsatz Failure near the Separation Limit')
    plt.legend()
    plt.grid(True, ls='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('figures/ansatz_comparison.png')
    print("Saved figures/ansatz_comparison.png")
    plt.close()


def plot_velocity_profiles():
    print("Generating Spatial Velocity Profiles Comparison...")

    # Representative betas: Accelerating, Blasius, Weak Adverse, Separation
    betas_to_plot = [1.0, 0.0, -0.15, -0.1988]
    colors = ['blue', 'green', 'orange', 'red']

    eta_vals = np.linspace(0, 10, 100)
    tensor_eta = torch.tensor(eta_vals, dtype=torch.float32).view(-1, 1).requires_grad_(True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # --- Left Plot: Polynomial Ansatz ---
    model_poly = DeepONet(ansatz='poly')
    try:
        model_poly.load_state_dict(torch.load('data/pi_deeponet_poly.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Poly model not found.")
        return
    model_poly.eval()

    for beta, color in zip(betas_to_plot, colors):
        tensor_beta = torch.full((100, 1), beta, dtype=torch.float32)
        u = model_poly(tensor_beta, tensor_eta)
        u_eta = torch.autograd.grad(u, tensor_eta, torch.ones_like(u), create_graph=False)[0]
        axes[0].plot(eta_vals, u_eta.detach().numpy(), color=color, label=f'$\\beta={beta}$')

    axes[0].set_title('Polynomial Ansatz ($x^2$)\nNetwork frozen; ignores parameter changes')
    axes[0].set_xlabel('$\\eta$ (Similarity Variable)')
    axes[0].set_ylabel("$f'(\\eta)$ (Velocity Ratio)")
    axes[0].axhline(1.0, color='k', linestyle=':', alpha=0.5)
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # --- Right Plot: Exponential Ansatz ---
    model_exp = DeepONet(ansatz='exp')
    try:
        model_exp.load_state_dict(torch.load('data/pi_deeponet_exp.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Exp model not found.")
        return
    model_exp.eval()

    for beta, color in zip(betas_to_plot, colors):
        tensor_beta = torch.full((100, 1), beta, dtype=torch.float32)
        u = model_exp(tensor_beta, tensor_eta)
        u_eta = torch.autograd.grad(u, tensor_eta, torch.ones_like(u), create_graph=False)[0]
        axes[1].plot(eta_vals, u_eta.detach().numpy(), color=color, label=f'$\\beta={beta}$')

    axes[1].set_title('Exponential Ansatz ($(1-e^{-x})^2$)\nNetwork actively learning the parameter space')
    axes[1].set_xlabel('$\\eta$ (Similarity Variable)')
    axes[1].axhline(1.0, color='k', linestyle=':', alpha=0.5)
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('figures/velocity_profiles_comparison.png')
    print("Saved figures/velocity_profiles_comparison.png")
    plt.show()

if __name__ == '__main__':
    ansatz_types = ['poly', 'exp']

    for ansatz in ansatz_types:
        print(f"--- Evaluating model: {ansatz.upper()} ---")
        model = DeepONet(branch_dim=32, trunk_dim=128, p_dim=10, ansatz=ansatz)

        try:
            model.load_state_dict(torch.load(f'data/pi_deeponet_{ansatz}.pth', map_location='cpu'))
            print(f"Successfully loaded {ansatz} model.")

            # Generate individual plots for this specific model
            plot_stress_test(model, ansatz_type=ansatz)
            plot_skin_friction(model, ansatz_type=ansatz)
            print_skin_friction_stats(model, ansatz_type=ansatz)

        except FileNotFoundError:
            print(f"Error: data/pi_deeponet_{ansatz}.pth not found. Have you trained it yet?")

    compare_ansatz_robustness()
    plot_velocity_profiles()