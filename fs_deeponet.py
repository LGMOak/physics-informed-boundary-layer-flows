import torch
import torch.nn as nn
import numpy as np

class DeepONet(nn.Module):
    def __init__(self, branch_dim=32, trunk_dim=128, p_dim=10, ansatz='exp'):
        super().__init__()
        self.ansatz = ansatz

        # Branch Network: Process Beta parameter
        # small network
        self.branch = nn.Sequential(
            nn.Linear(1, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, p_dim), nn.Tanh(),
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

        # bias
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u_branch, y_trunk):
        b = self.branch(u_branch)
        t = self.trunk(y_trunk)

        # Dot product over latent dimension
        output = torch.sum(b * t, dim=1, keepdim=True) + self.bias

        if self.ansatz == 'poly':
            # Explodes at infinity, relies on network to decay
            return (y_trunk ** 2) * output
        elif self.ansatz == 'exp':
            # Bounds growth at infinity smoothly
            return torch.square(1.0 - torch.exp(-y_trunk)) * output
        else:
            raise ValueError("Ansatz must be 'poly' or 'exp'")

def train(ansatz_type='exp'):
    device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = DeepONet(ansatz=ansatz_type).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.995)

    # generate collocation points
    beta_vals = np.linspace(-0.198838, 4/3, 75)
    eta_vals = np.linspace(0, 10.0, 100)

    B, E = np.meshgrid(beta_vals, eta_vals)
    tensor_beta = torch.tensor(B.flatten()[:, None], dtype=torch.float32).to(device)
    tensor_eta_coloc = torch.tensor(E.flatten()[:, None], dtype=torch.float32, requires_grad=True).to(device)

    # Boundary points
    # for each beta we need a point at eta=0 and eta=10
    tensor_beta_bc = torch.tensor(beta_vals[:, None], dtype=torch.float32).to(device)
    tensor_eta_wall = torch.zeros_like(tensor_beta_bc, requires_grad=True).to(device)
    tensor_eta_inf = torch.full_like(tensor_beta_bc, 10.0, requires_grad=True).to(device)

    loss_history_total, loss_history_pde, loss_history_bc = [], [], []

    epochs = 10000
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

        # Add no-slip BC back
        f_wall = model(tensor_beta_bc, tensor_eta_wall)
        f_eta_wall = torch.autograd.grad(f_wall, tensor_eta_wall, grad_outputs=torch.ones_like(f_wall),
                                         create_graph=True)[0]
        loss_wall = torch.mean(f_eta_wall ** 2)

        # freestream infinity BC only (eta = 10): f' = 1
        f_inf = model(tensor_beta_bc, tensor_eta_inf)
        f_eta_inf = torch.autograd.grad(f_inf, tensor_eta_inf, grad_outputs=torch.ones_like(f_inf), create_graph=True)[
            0]
        loss_bc = torch.mean((f_eta_inf - 1.0) ** 2)

        loss = loss_pde + loss_bc + loss_wall

        loss_history_total.append(loss.item())
        loss_history_pde.append(loss_pde.item())
        loss_history_bc.append(loss_bc.item())

        loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch} | Total: {loss.item():.6f} | PDE: {loss_pde.item():.6f} | BC: {loss_bc.item():.6f}")

    save_path = f'data/pi_deeponet_{ansatz_type}.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}\n")

    # 2. Save Loss Histories
    np.save(f'data/loss_history_total_{ansatz_type}.npy', loss_history_total)
    np.save(f'data/loss_history_pde_{ansatz_type}.npy', loss_history_pde)
    np.save(f'data/loss_history_bc_{ansatz_type}.npy', loss_history_bc)
    print("Loss histories saved.")

if __name__ == '__main__':
    train(ansatz_type='exp')
    train(ansatz_type='poly')