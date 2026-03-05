import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp

device = torch.device("cuda" if torch.cuda.is_available() else "xpu")
print(f"Using device: {device}")

# Ground truth
def blasius_system(eta, y):
    f, df, ddf = y

    return [df, ddf, -0.5 * f * ddf]

# We found numerically that self.net( f^(2)(0) = 0.33206 approximately
sol = solve_ivp(blasius_system, [0,10], [0,0,0.33206],
                t_eval=np.linspace(0, 10, 200))
gt_eta = torch.tensor(sol.t, dtype=torch.float32).view(-1, 1).to(device)
gt_f_prime = torch.tensor(sol.y[1], dtype=torch.float32).view(-1, 1).to(device)

# PINN Architecture
class BlasiusPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 48), nn.Tanh(),
            nn.Linear(48, 48), nn.Tanh(),
            nn.Linear(48, 48), nn.Tanh(),
            nn.Linear(48, 1)
        )

    def forward(self, x):
        return x ** 2 * self.net(x)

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

def train_sa():
    model = BlasiusPINN().to(device)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history = []
    history_lambda = []
    epochs = 10000

    lambda_r = nn.Parameter(torch.ones_like(collocation_points, device=device))

    optimiser_theta = torch.optim.Adam(model.parameters(), lr=0.01)
    optimiser_lambda = torch.optim.Adam([lambda_r], lr=0.01, maximize=True)

    for epoch in range(epochs+1):
        optimiser_theta.zero_grad()
        optimiser_lambda.zero_grad()

        # Physics loss (ODE Residual)
        f, df, ddf, dddf = get_gradients(model, collocation_points)
        residual = 2 * dddf + f * ddf

        # point-wise weighting
        # Square masking used
        loss_ode = torch.mean((lambda_r**2) * (residual**2))

        # Boundary condition loss
        f0, df0, ddf0, _ = get_gradients(model, eta_0)
        _, df_inf, _, _ = get_gradients(model, eta_inf)
        loss_bc = (df_inf - 1.0)**2

        total_loss = loss_ode + loss_bc
        total_loss.backward()

        optimiser_theta.step()
        optimiser_lambda.step()

        history.append(ddf0.item())
        history_lambda.append(lambda_r.detach().cpu().numpy().flatten())

        if epoch % 1000 == 0:
            print(f"Epoch {epoch}: Loss = {total_loss.item():.6f}, f''(0) = {ddf0.item():.4f}")

    model.eval()
    _, final_df, _, _ = get_gradients(model, collocation_points)

    np.save("sa_history.npy", np.array(history))
    np.save("sa_history_lambda.npy", np.array(history_lambda))
    np.save("sa_final_velocity.npy", final_df.detach().cpu().numpy())

    return model

def train_ntk():
    model = BlasiusPINN().to(device)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history_ddf0 = []
    history_w_ntk = []
    history_trace_uu = []
    history_trace_rr = []

    epochs = 10000
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

    # NTK hyperparameters
    w_ntk = 1.0
    alpha_ema = 0.9
    update_freq = 100

    for epoch in range(epochs+1):
        optimiser.zero_grad()

        f, df, ddf, dddf = get_gradients(model, collocation_points)
        residual = 2 * dddf + f * ddf
        loss_ode = torch.mean(residual**2)

        f0, df0, ddf0, _ = get_gradients(model, eta_0)
        _, df_inf, _, _ = get_gradients(model, eta_inf)
        loss_bc = (df_inf - 1.0)**2

        # NTK trace update
        if epoch % update_freq == 0:
            grads_r = torch.autograd.grad(loss_ode, model.parameters(), retain_graph=True)
            trace_rr = sum(torch.sum(g**2) for g in grads_r)

            grads_u = torch.autograd.grad(loss_bc, model.parameters(), retain_graph=True)
            trace_uu = sum(torch.sum(g**2) for g in grads_u)

            # Calculate the new weight
            with torch.no_grad():
                current_ratio = trace_uu / (trace_rr + 1e-9) # avoid division by 0
                current_ratio = torch.clamp(current_ratio, max=100.0)
                w_ntk = alpha_ema * w_ntk + (1 - alpha_ema) * current_ratio.item()

            history_w_ntk.append(w_ntk)
            history_trace_uu.append(trace_uu.item())
            history_trace_rr.append(trace_rr.item())

        total_loss = w_ntk * loss_ode + loss_bc
        total_loss.backward()
        optimiser.step()

        history_ddf0.append(ddf0.item())
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}: Loss = {total_loss.item():.6f}, f''(0) = {ddf0.item():.4f}, w_ntk = {w_ntk:.2f}")

    model.eval()
    _, final_df, _, _ = get_gradients(model, collocation_points)

    # Save arrays
    np.save("ntk_history_ddf0.npy", np.array(history_ddf0))
    np.save("ntk_history_w.npy", np.array(history_w_ntk))
    np.save("ntk_history_trace_uu.npy", np.array(history_trace_uu))
    np.save("ntk_history_trace_rr.npy", np.array(history_trace_rr))
    np.save("ntk_final_velocity.npy", final_df.detach().cpu().numpy())

    return model

if __name__ == "__main__":
    train_sa()
    # train_ntk()