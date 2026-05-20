import torch
import torch.nn as nn
import numpy as np
import os, time, csv

class DeepONet(nn.Module):
    def __init__(self, branch_layers, branch_width, trunk_layers, trunk_width, p_dim):
        super().__init__()

        def mlp(input_dim, hidden_layers, hidden_dim, output_dim):
            layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
            for _ in range(hidden_layers - 2):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
            if hidden_layers > 1:
                layers.append(nn.Linear(hidden_dim, output_dim))

            return nn.Sequential(*layers)

        self.branch = mlp(1, branch_layers, branch_width, p_dim)
        self.trunk = mlp(1, trunk_layers, trunk_width, p_dim)
        # bias
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u_branch, y_trunk):
        b = self.branch(u_branch)
        t = self.trunk(y_trunk)

        # Dot product over latent dimension
        output = torch.sum(b * t, dim=1, keepdim=True) + self.bias
        return (y_trunk ** 2) * output

def train(config, device):
    torch.manual_seed(101)

    model = DeepONet(
        branch_layers=config['b_layers'], branch_width=config['b_width'],
        trunk_layers=config['t_layers'], trunk_width=config['t_width'],
        p_dim=config['p_dim']
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.999)

    # generate collocation points
    beta_vals = np.linspace(-0.15, 4/3, 75)
    eta_vals = np.linspace(0, 10.0, 100)

    B, E = np.meshgrid(beta_vals, eta_vals)
    tensor_beta = torch.tensor(B.flatten()[:, None], dtype=torch.float32).to(device)
    tensor_eta_coloc = torch.tensor(E.flatten()[:, None], dtype=torch.float32, requires_grad=True).to(device)

    # Boundary points
    # for each beta we need a point at eta=0 and eta=10
    tensor_beta_bc = torch.tensor(beta_vals[:, None], dtype=torch.float32).to(device)
    tensor_eta_inf = torch.full_like(tensor_beta_bc, 10.0, requires_grad=True).to(device)

    loss_history_total, loss_history_pde, loss_history_bc = [], [], []

    epochs = 2000
    start_time = time.time()
    for epoch in range(epochs+1):
        optimiser.zero_grad()

        f_pred = model(tensor_beta, tensor_eta_coloc)

        # autograd derivatives
        df = torch.autograd.grad(f_pred, tensor_eta_coloc, grad_outputs=torch.ones_like(f_pred), create_graph=True)[0]
        ddf = torch.autograd.grad(df, tensor_eta_coloc, grad_outputs=torch.ones_like(df), create_graph=True)[0]
        dddf = torch.autograd.grad(ddf, tensor_eta_coloc, grad_outputs=torch.ones_like(ddf), create_graph=True)[0]

        # physics residual
        pde_residual = dddf + f_pred * ddf + tensor_beta * (1.0 - df**2)
        loss_pde = torch.mean(pde_residual**2)

        # freestream infinity BC only (eta = 10): f' = 1
        f_inf = model(tensor_beta_bc, tensor_eta_inf)
        f_eta_inf = torch.autograd.grad(f_inf, tensor_eta_inf, grad_outputs=torch.ones_like(f_inf), create_graph=True)[
            0]
        loss_bc = torch.mean((f_eta_inf - 1.0) ** 2)

        loss = loss_pde + loss_bc

        loss_history_total.append(loss.item())
        loss_history_pde.append(loss_pde.item())
        loss_history_bc.append(loss_bc.item())

        loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch} | Total: {loss.item():.6f} | PDE: {loss_pde.item():.6f} | BC: {loss_bc.item():.6f}")

    compute_time = time.time() - start_time
    save_dir = "experiments"
    os.makedirs(save_dir, exist_ok=True)

    torch.save(model.state_dict(), f"{save_dir}/{config['run_name']}_model.pth")
    np.save(f"{save_dir}/{config['run_name']}_loss.npy", loss_history_total)

    return {
        "final_total_loss": loss.item(),
        "final_pde_loss": loss_pde.item(),
        "final_bc_loss": loss_bc.item(),
        "compute_time_sec": round(compute_time, 2)
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    print(f"HPC Node utilizing device: {device}")

    experiments = [
        {"run_name": "p_sweep_p2", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 2},
        {"run_name": "p_sweep_p4", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 4},
        {"run_name": "p_sweep_p6", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 6},
        {"run_name": "p_sweep_p8", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 8},
        {"run_name": "p_sweep_p12", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 12},
        {"run_name": "p_sweep_p16", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 16},
        {"run_name": "p_sweep_p24", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 24},

        # --- Asymmetry: fixed p (chosen from sweep above), symmetric vs asymmetric ---
        {"run_name": "sym_baseline_p5", "b_layers": 6, "b_width": 64, "t_layers": 6, "t_width": 64, "p_dim": 5},
        {"run_name": "asym_optimal_p5", "b_layers": 2, "b_width": 32, "t_layers": 6, "t_width": 64, "p_dim": 5}
    ]

    # Initialise csv
    csv_filename = "data/experiment_log.csv"
    file_exists = os.path.isfile(csv_filename)

    with open(csv_filename, mode='a', newline='') as csvfile:
        fieldnames = ['run_name', 'b_layers', 'b_width', 't_layers', 't_width', 'p_dim', 'final_total_loss',
                      'final_pde_loss','final_bc_loss', 'compute_time_sec']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        # Run the loop
        for config in experiments:
            metrics = train(config, device)

            # Merge config and metrics to save to CSV
            row_data = {**config, **metrics}
            writer.writerow(row_data)
            csvfile.flush()

    print("\nAll experiments completed successfully. Check experiment_log.csv.")


if __name__ == '__main__':
    main()