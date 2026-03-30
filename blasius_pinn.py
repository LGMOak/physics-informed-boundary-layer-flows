import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp

device = torch.device("cuda" if torch.cuda.is_available() else "xpu")
print(f"Using device: {device}")
torch.manual_seed(101)

# Ground truth
def blasius_system(eta, y):
    f, df, ddf = y

    return [df, ddf, -0.5 * f * ddf]

# We found numerically that f^(2)(0) = 0.33206 approximately
sol = solve_ivp(blasius_system, [0,10], [0,0,0.33206],
                t_eval=np.linspace(0, 10, 200))
gt_eta = torch.tensor(sol.t, dtype=torch.float32).view(-1, 1).to(device)
gt_f_prime = torch.tensor(sol.y[1], dtype=torch.float32).view(-1, 1).to(device)

# PINN Architecture
class BlasiusPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return x**2 * self.net(x)

def get_gradients(model, eta):
    eta.requires_grad_(True)

    f = model(eta)
    df = torch.autograd.grad(f, eta, torch.ones_like(f), create_graph=True)[0]
    ddf = torch.autograd.grad(df, eta, torch.ones_like(df), create_graph=True)[0]
    dddf = torch.autograd.grad(ddf, eta, torch.ones_like(ddf), create_graph=True)[0]

    return f, df, ddf, dddf

if __name__ == "__main__":
    model = BlasiusPINN().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.999)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history = []
    epochs = 2000

    for epoch in range(epochs+1):
        optimiser.zero_grad()

        # Physics loss (ODE Residual)
        f, df, ddf, dddf = get_gradients(model, collocation_points)
        loss_ode = torch.mean((2 * dddf + f * ddf)**2)

        # Boundary condition loss
        f0, df0, ddf0, _ = get_gradients(model, eta_0)
        _, df_inf, _, _ = get_gradients(model, eta_inf)

        loss_bc = (df_inf - 1.0)**2

        total_loss = loss_ode + loss_bc
        total_loss.backward()
        optimiser.step()
        scheduler.step()

        curr_wall_stress = ddf0.item()
        history.append(curr_wall_stress)

        if epoch % 100 == 0:
            print(
                f"Epoch {epoch:4d} | Total: {total_loss.item():.5f} | "
                f"ODE: {loss_ode.item():.5f} | BC_inf: {loss_bc.item():.5f} | f''(0): {curr_wall_stress:.4f}")

    torch.save(model.state_dict(), "data/blasius_pinn_model.pth")
    np.save("data/blasius_history.npy", np.array(history))
    print("Model weights and training history successfully saved.")