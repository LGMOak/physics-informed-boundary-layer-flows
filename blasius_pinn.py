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

class BumpActivation(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        self.eps = 1e-7 # avoid division by 0

    def forward(self, x):
        # narrower or wider support region available
        x_scaled = x / self.scale

        # Boolean mask for compact support region
        mask = torch.abs(x_scaled) < 1.0

        out = torch.zeros_like(x_scaled)

        # Calculate bump function inside mask ONLY
        x_in = x_scaled[mask]
        out[mask] = torch.exp(- 1.0 / (1.0 - (x_in)**2 + self.eps))

        return out

def init_weights(m):
    """
    Custom initialisation for compact activation functions.
    Forces wx+b to have high probilibility of landing in [-1, 1] given physical domain is [0, 10]
    """
    if isinstance(m, nn.Linear):
        nn.init.uniform_(m.weight, -0.15, -0.15)

        nn.init.uniform_(m.bias, -1.0, 1.0)

# PINN Architecture
class BlasiusPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), BumpActivation(),
            nn.Linear(64, 64), BumpActivation(),
            nn.Linear(64, 64), BumpActivation(),
            nn.Linear(64, 64), BumpActivation(),
            nn.Linear(64, 64), BumpActivation(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

def get_gradients(model, eta):
    eta.requires_grad_(True)

    f = model(eta)
    df = torch.autograd.grad(f, eta, torch.ones_like(f), create_graph=True)[0]
    ddf = torch.autograd.grad(df, eta, torch.ones_like(df), create_graph=True)[0]
    dddf = torch.autograd.grad(ddf, eta, torch.ones_like(ddf), create_graph=True)[0]

    return f, df, ddf, dddf

def compute_ntk(model, x_points):
    """
    Computes the Neural Tangent Kernel of model output f(x) wrt parameters
    """
    model.eval()
    N = x_points.shape[0]

    jacobian = []

    # iterate over each point to get the gradient of the output
    for i in range(N):
        model.zero_grad()
        # forward pass on single point
        out = model(x_points[i:i+1])
        # Compute gradients of this output
        out.backward()

        # Flatten gradients into single vector
        grads = [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
        grads = torch.cat(grads)

        jacobian.append(grads.detach().cpu().numpy())

    J = np.array(jacobian)
    K = J @ J.T # NTK matrix

    eigenvalues, _ = np.linalg.eig(K)

    # Sort eigenvalues
    eigenvalues = np.sort(eigenvalues)[::-1]

    return K, eigenvalues

if __name__ == "__main__":
    model = BlasiusPINN().to(device)
    model.apply(init_weights)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.999)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history = []
    res_history = []
    epochs = 2000

    for epoch in range(epochs+1):
        optimiser.zero_grad()

        # Physics loss (ODE Residual)
        f, df, ddf, dddf = get_gradients(model, collocation_points)
        residual = 2 * dddf + f * ddf

        loss_ode = torch.mean((residual)**2)

        # Boundary condition loss
        f0, df0, ddf0, _ = get_gradients(model, eta_0)
        _, df_inf, _, _ = get_gradients(model, eta_inf)

        loss_bc = (f0**2) + (df0**2) + (df_inf - 1.0)**2

        total_loss = loss_ode + 10.0 * loss_bc
        total_loss.backward()
        optimiser.step()
        scheduler.step()

        curr_wall_stress = ddf0.item()
        history.append(curr_wall_stress)

        if epoch % 100 == 0:
            res_spatial = np.abs(residual.detach().cpu().numpy().flatten())
            res_history.append(res_spatial)
            print(f"Epoch {epoch}: Loss = {total_loss.item():.6f}, f''(0) = {curr_wall_stress:.4f}")

    torch.save(model.state_dict(), "data/blasius_pinn_model.pth")
    np.save("data/blasius_history.npy", np.array(history))
    np.save("data/residual_history.npy", np.array(res_history))
    print("Model weights and training history successfully saved.")