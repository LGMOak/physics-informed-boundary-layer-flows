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

# We found numerically that f^(2)(0) = 0.33206 approximately
sol = solve_ivp(blasius_system, [0,10], [0,0,0.33206],
                t_eval=np.linspace(0, 10, 200))
true_eta = torch.tensor(sol.t, dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
true_f_prime = torch.tensor(sol.y[1], dtype=torch.float32).view(-1, 1).to(device)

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

def train_sa():
    torch.manual_seed(101)
    model = BlasiusPINN().to(device)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history = []
    history_lambda = []
    epochs = 10000
    burnin = 500 # start lambda weights after this value

    lambda_r = nn.Parameter(torch.ones_like(collocation_points, device=device))

    optimiser_theta = torch.optim.Adam(model.parameters(), lr=0.001)
    optimiser_lambda = torch.optim.Adam([lambda_r], lr=0.005, maximize=True)

    for epoch in range(epochs+1):
        optimiser_theta.zero_grad()
        optimiser_lambda.zero_grad()

        if epoch < burnin:
            f_pred = model(true_eta)
            df_pred = torch.autograd.grad(f_pred, true_eta, torch.ones_like(f_pred), create_graph=True)[0]

            total_loss = torch.mean((df_pred - true_f_prime) ** 2)
            curr_wall_stress = 0.0

            total_loss.backward()
            optimiser_theta.step()

        else:
            # Physics Loss (ODE residuals)
            f, df, ddf, dddf = get_gradients(model, collocation_points)
            residual = 2 * dddf + f * ddf

            # Apply the lambda mask to the physics loss
            loss_ode = torch.mean((lambda_r ** 2) * (residual ** 2))

            # ALL boundaries are back in play
            f0, df0, ddf0, _ = get_gradients(model, eta_0)
            _, df_inf, _, _ = get_gradients(model, eta_inf)
            loss_bc = (f0 ** 2) + (df0 ** 2) + (df_inf - 1.0) ** 2

            # Multiply BC by 10.0 to match the Vanilla formulation
            total_loss = loss_ode + 10.0 * loss_bc

            total_loss.backward()
            optimiser_theta.step()
            optimiser_lambda.step()

            curr_wall_stress = ddf0.item()
            history.append(curr_wall_stress)

            # Save the lambda evolution every 1000 epochs
            if epoch % 1000 == 0:
                history_lambda.append(lambda_r.detach().cpu().numpy().flatten())

        if epoch % 1000 == 0:
            if epoch < burnin:
                print(f"Epoch {epoch} (Warmup): Loss = {total_loss.item():.6f}")
            else:
                print(f"Epoch {epoch}: Loss = {total_loss.item():.6f}, f''(0) = {curr_wall_stress:.4f}")

    model.eval()
    _, final_df, _, _ = get_gradients(model, collocation_points)

    np.save("data/sa_history.npy", np.array(history))
    np.save("data/sa_history_lambda.npy", np.array(history_lambda))
    np.save("data/sa_final_velocity.npy", final_df.detach().cpu().numpy())

    return model

def train_ntk():
    torch.manual_seed(101)
    model = BlasiusPINN().to(device)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history_ddf0 = []
    history_w_ntk = []
    history_trace_uu = []
    history_trace_rr = []

    epochs = 10000
    burnin =  500
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)

    # NTK hyperparameters
    w_ntk = 1.0
    alpha_ema = 0.9
    update_freq = 100

    for epoch in range(epochs+1):
        optimiser.zero_grad()

        if epoch < burnin:
            f_pred = model(true_eta)
            df_pred = torch.autograd.grad(f_pred, true_eta, torch.ones_like(f_pred), create_graph=True)[0]

            total_loss = torch.mean((df_pred - true_f_prime) ** 2)
            curr_wall_stress = 0.0

            total_loss.backward()
            optimiser.step()

        else:
            f, df, ddf, dddf = get_gradients(model, collocation_points)
            residual = 2 * dddf + f * ddf
            loss_ode = torch.mean(residual**2)

            f0, df0, ddf0, _ = get_gradients(model, eta_0)
            _, df_inf, _, _ = get_gradients(model, eta_inf)
            loss_bc = (f0 ** 2) + (df0 ** 2) + (df_inf - 1.0) ** 2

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

            total_loss = w_ntk * loss_ode + 10.0 * loss_bc
            total_loss.backward()
            optimiser.step()

            curr_wall_stress = ddf0.item()
            history_ddf0.append(curr_wall_stress)

        if epoch % 500 == 0:
            if epoch < burnin:
                print(f"Epoch {epoch} (Warmup): Loss = {total_loss.item():.6f}")
            else:
                print(
                    f"Epoch {epoch}: Loss = {total_loss.item():.6f}, f''(0) = {curr_wall_stress:.4f}, w_ntk = {w_ntk:.2f}")

    model.eval()
    _, final_df, _, _ = get_gradients(model, collocation_points)

    # Save arrays
    np.save("data/ntk_history_ddf0.npy", np.array(history_ddf0))
    np.save("data/ntk_history_w.npy", np.array(history_w_ntk))
    np.save("data/ntk_history_trace_uu.npy", np.array(history_trace_uu))
    np.save("data/ntk_history_trace_rr.npy", np.array(history_trace_rr))
    np.save("data/ntk_final_velocity.npy", final_df.detach().cpu().numpy())

    return model

if __name__ == "__main__":
    train_sa()
    train_ntk()