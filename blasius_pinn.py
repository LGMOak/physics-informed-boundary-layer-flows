import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp

device = torch.device("cuda" if torch.cuda.is_available() else "xpu")
print(f"Using device: {device}")

class FourierEmbedding(nn.Module):
    def __init__(self, in_features, out_features, scale):
        super().__init__()
        # Stores parameter but marks non-trainable
        self.register_buffer('B', torch.randn(in_features, out_features) * scale)

    def forward(self, x):
        x_proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

# PINN Architecture
class BlasiusPINN(nn.Module):
    def __init__(self, scale=1.0, m=32):
        super().__init__()

        self.embedding = FourierEmbedding(in_features=1, out_features=m, scale=scale)

        self.net = nn.Sequential(
            nn.Linear(2*m, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, eta):
        inputs = self.embedding(eta)
        return self.net(inputs)

def get_gradients(model, eta):
    eta.requires_grad_(True)

    f = model(eta)
    df = torch.autograd.grad(f, eta, torch.ones_like(f), create_graph=True)[0]
    ddf = torch.autograd.grad(df, eta, torch.ones_like(df), create_graph=True)[0]
    dddf = torch.autograd.grad(ddf, eta, torch.ones_like(ddf), create_graph=True)[0]

    return f, df, ddf, dddf

if __name__ == "__main__":
    sigmas = [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]

    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)
    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)
    epochs = 10000

    for sigma in sigmas:
        torch.manual_seed(101) # each trial gets same seed
        print(f"\n--- Training RFF Model with sigma (scale) = {sigma} ---")
        model = BlasiusPINN(scale=sigma).to(device)
        optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.999)
        history = []

        for epoch in range(epochs+1):
            optimiser.zero_grad()

            f, df, ddf, dddf = get_gradients(model, collocation_points)
            loss_ode = torch.mean((2 * dddf + f * ddf) ** 2)

            f0, df0, ddf0, _ = get_gradients(model, eta_0)
            _, df_inf, _, _ = get_gradients(model, eta_inf)

            loss_bc = (f0 ** 2) + (df0 ** 2) + (df_inf - 1.0) ** 2

            total_loss = loss_ode + 10.0 * loss_bc
            total_loss.backward()
            optimiser.step()
            scheduler.step()

            curr_wall_stress = ddf0.item()
            history.append(curr_wall_stress)

            if epoch % 500 == 0:
                print(f"Epoch {epoch}: Loss = {total_loss.item():.6f}, f''(0) = {curr_wall_stress:.4f}")

        torch.save(model.state_dict(), f"data/blasius_model_rff_sigma_{sigma}.pth")
        np.save(f"data/blasius_history_rff_sigma_{sigma}.npy", np.array(history))