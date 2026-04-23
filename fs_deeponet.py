import torch
import torch.nn as nn
import numpy as np

class DeepONet(nn.Module):
    def __init__(self, branch_dim=64, trunk_dim=128, p_dim=10):
        super().__init__()

        # Branch Network: Process Beta parameter & singularity feature
        self.branch = nn.Sequential(
            nn.Linear(2, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, p_dim)
        )

        # Trunk network: Process spatial domain Eta
        self.trunk = nn.Sequential(
            nn.Linear(1, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, p_dim)
        )

        # bias parameter
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u_branch, y_trunk):
        b = self.branch(u_branch)
        t = self.trunk(y_trunk)

        # Dot product over latent dimension
        output = torch.sum(b * t, dim=1, keepdim=True) + self.bias

        return torch.square(1.0 - torch.exp(-y_trunk)) * output

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = DeepONet().to(device)

    # generate collocation points
    beta_sep = np.linspace(-0.198838, 0, 100)
    beta_smooth = np.linspace(0, 4/3, 50)
    beta_vals = np.concatenate([beta_sep, beta_smooth])
    eta_vals = np.linspace(0, 10.0, 200)

    B, E = np.meshgrid(beta_vals, eta_vals)
    tensor_beta = torch.tensor(B.flatten()[:, None], dtype=torch.float32).to(device)
    tensor_eta_coloc = torch.tensor(E.flatten()[:, None], dtype=torch.float32, requires_grad=True).to(device)

    tensor_beta_bc = torch.tensor(beta_vals[:, None], dtype=torch.float32).to(device)
    tensor_eta_inf = torch.full_like(tensor_beta_bc, 10.0, requires_grad=True).to(device)

    # Singular limit parameter
    beta_0 = -0.198838

    # self-adaptive weights
    # lambda weight created for every collocation point
    lambda_beta = nn.Parameter(torch.ones_like(tensor_beta, device=device))

    # min-max optimisers
    optimiser_theta = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimiser_lambda = torch.optim.Adam([lambda_beta], lr=5e-3, maximize=True)
    scheduler_theta = torch.optim.lr_scheduler.ExponentialLR(optimiser_theta, gamma=0.9995)

    loss_history_total = []

    epochs = 10000
    burnin = 500
    for epoch in range(epochs+1):
        optimiser_theta.zero_grad()
        optimiser_lambda.zero_grad()

        # pass both beta and sqrt(max(beta - beta_0, 0)) into the branch network
        singularity_feature = torch.sqrt(torch.relu(tensor_beta - beta_0))
        branch_input = torch.cat([tensor_beta, singularity_feature], dim=1)

        f_pred = model(branch_input, tensor_eta_coloc)

        # autograd derivatives
        df = torch.autograd.grad(f_pred, tensor_eta_coloc, grad_outputs=torch.ones_like(f_pred), create_graph=True)[0]
        ddf = torch.autograd.grad(df, tensor_eta_coloc, grad_outputs=torch.ones_like(df), create_graph=True)[0]
        dddf = torch.autograd.grad(ddf, tensor_eta_coloc, grad_outputs=torch.ones_like(ddf), create_graph=True)[0]

        # physics residual
        pde_residual = dddf + f_pred * ddf + tensor_beta * (1.0 - df**2)
        loss_pde = torch.mean((lambda_beta ** 2) * (pde_residual ** 2))

        # BC loss (infinity)
        singularity_feature_bc = torch.sqrt(torch.relu(tensor_beta_bc - beta_0))
        branch_input_bc = torch.cat([tensor_beta_bc, singularity_feature_bc], dim=1)
        f_inf = model(branch_input_bc, tensor_eta_inf)
        f_eta_inf = torch.autograd.grad(f_inf, tensor_eta_inf, grad_outputs=torch.ones_like(f_inf), create_graph=True)[
            0]
        loss_bc = 10.0 * torch.mean((f_eta_inf - 1.0) ** 2)

        # Hartree loss terms
        # From below penalty
        loss_overshoot = torch.mean(torch.relu(df - 1.0) ** 2)

        # maximise y''(0)
        mask_neg = (tensor_beta < 0.0).flatten()
        if mask_neg.any():
            beta_neg = tensor_beta[mask_neg]
            branch_input_neg = branch_input[mask_neg]

            # exactly at the wall (eta = 0)
            eta_zero = torch.zeros_like(beta_neg, requires_grad=True)
            f_neg = model(branch_input_neg, eta_zero)

            df_neg = torch.autograd.grad(f_neg, eta_zero, grad_outputs=torch.ones_like(f_neg), create_graph=True)[0]
            ddf_neg = torch.autograd.grad(df_neg, eta_zero, grad_outputs=torch.ones_like(df_neg), create_graph=True)[0]

            # Maximise f''(0) by minimising -f''(0).
            # Weighted lightly (0.05) so it guides the solution without overpowering the PDE.
            loss_shear = -0.05 * torch.mean(ddf_neg)
        else:
            loss_shear = torch.tensor(0.0, device=device)

        total_loss = loss_pde + loss_bc + loss_overshoot + loss_shear
        total_loss.backward()

        if epoch <= burnin:
            optimiser_theta.step()
        else:
            optimiser_theta.step()
            optimiser_lambda.step()
            scheduler_theta.step()

        loss_history_total.append(total_loss.item())

        if epoch % 500 == 0:
            with torch.no_grad():
                max_lambda = torch.max(lambda_beta).item()
                mean_lambda = torch.mean(lambda_beta).item()
            print(
                f"Epoch {epoch:5d} | PDE Loss: {loss_pde.item():.6f} | "
                f"Shear Bias: {loss_shear.item():.4f} | "
                f"Mean $\lambda$: {mean_lambda:.4f} | Max $\lambda$: {max_lambda:.4f}"
            )

    save_path = 'data/pi_deeponet.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}\n")

    lambda_mean_per_beta = lambda_beta.detach().cpu().view(200, 150).mean(dim=0).numpy()
    np.save('data/lambda_distribution.npy', lambda_mean_per_beta)

    # Save Loss Histories
    np.save('data/loss_history_total.npy', loss_history_total)
    print("Loss histories saved.")

if __name__ == '__main__':
    train()