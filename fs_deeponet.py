import torch
import torch.nn as nn
import numpy as np

class DeepONet(nn.Module):
    def __init__(self, branch_dim=64, trunk_dim=128, p_dim=10):
        super().__init__()

        # Branch Network: Process Beta parameter & singularity feature
        self.branch = nn.Sequential(
            nn.Linear(1, branch_dim), nn.Tanh(),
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

        return y_trunk - (1.0 - torch.exp(-y_trunk)) * output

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

    tensor_eta_zero = torch.zeros_like(tensor_beta, requires_grad=True).to(device)

    # self-adaptive weights
    # lambda weight created for every collocation point
    lambda_beta = nn.Parameter(torch.ones_like(tensor_beta, device=device))

    # min-max optimisers
    optimiser_theta = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimiser_lambda = torch.optim.Adam([lambda_beta], lr=5e-3, maximize=True)
    scheduler_theta = torch.optim.lr_scheduler.ExponentialLR(optimiser_theta, gamma=0.9995)

    loss_history_total = []

    epochs = 2000
    burnin = 500
    for epoch in range(epochs+1):
        optimiser_theta.zero_grad()
        optimiser_lambda.zero_grad()

        f_pred = model(tensor_beta, tensor_eta_coloc)

        # autograd derivatives
        df = torch.autograd.grad(f_pred, tensor_eta_coloc, grad_outputs=torch.ones_like(f_pred), create_graph=True)[0]
        ddf = torch.autograd.grad(df, tensor_eta_coloc, grad_outputs=torch.ones_like(df), create_graph=True)[0]
        dddf = torch.autograd.grad(ddf, tensor_eta_coloc, grad_outputs=torch.ones_like(ddf), create_graph=True)[0]

        # physics residual
        pde_residual = dddf + f_pred * ddf + tensor_beta * (1.0 - df**2)
        loss_pde = torch.mean((lambda_beta ** 2) * (pde_residual ** 2))

        # BC loss - wall no-slip
        f_wall = model(tensor_beta, tensor_eta_zero)
        df_wall = torch.autograd.grad(f_wall, tensor_eta_zero, grad_outputs=torch.ones_like(f_wall), create_graph=True)[0]
        ddf_wall = torch.autograd.grad(df_wall, tensor_eta_zero, grad_outputs=torch.ones_like(df_wall), create_graph=True)[0]

        loss_wall = 10*torch.mean(df_wall ** 2)

        # Hartree loss terms
        # From below penalty
        loss_overshoot = 5*torch.mean(torch.relu(df - 1.0) ** 2)

        # maximise y''(0)
        # mask_neg = (tensor_beta < 0.0).flatten()
        # if mask_neg.any():
        #     # Filter the already-computed wall shear stress for negative betas
        #     ddf_wall_neg = ddf_wall[mask_neg]
        #     # Weighted lightly (0.05) so it guides without overpowering PDE
        #     loss_shear = -0.05 * torch.mean(ddf_wall_neg)
        # else:
        #     loss_shear = torch.tensor(0.0, device=device)

        total_loss = loss_pde + loss_wall + loss_overshoot
        total_loss.backward()

        if epoch <= burnin:
            optimiser_theta.step()
        else:
            optimiser_theta.step()
            optimiser_lambda.step()
            scheduler_theta.step()

        loss_history_total.append(total_loss.item())

        if epoch % 200 == 0:
            with torch.no_grad():
                max_lambda = torch.max(lambda_beta).item()
                mean_lambda = torch.mean(lambda_beta).item()
            print(
                f"Epoch {epoch:5d} | PDE Loss: {loss_pde.item():.6f} | "
                f"Wall Loss: {loss_wall.item():.6f} | "
                f"Overshoot term: {loss_overshoot.item():.4f} | "
                f"Max Lambda: {max_lambda:.2f} | "
                f"Mean Lambda: {mean_lambda:.2f}"
            )

    save_path = 'data/fs_deeponet.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}\n")

    # Save tracking data
    np.save('data/loss_history_total.npy', loss_history_total)

if __name__ == '__main__':
    train()