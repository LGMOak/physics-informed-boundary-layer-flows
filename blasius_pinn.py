import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
print(f"Using device: {device}")
torch.manual_seed(101)

class VanillaPINN(nn.Module):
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


class ExpAnsatzPINN(nn.Module):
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
        return x - (1.0 - torch.exp(-x)) * self.net(x)


class SquaredAnsatzPINN(nn.Module):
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
        return torch.square(1.0 - torch.exp(-x)) * self.net(x)


class PolynomialAnsatzPINN(nn.Module):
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
        return (x ** 2) * self.net(x)

class ExactAnsatzPINN(nn.Module):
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
        bg_flow = x - 1.0 + torch.exp(-x)
        perturbation = torch.square(1.0 - torch.exp(-x)) * self.net(x)
        return bg_flow + perturbation


def get_gradients(model, eta):
    eta.requires_grad_(True)
    f = model(eta)
    df = torch.autograd.grad(f, eta, torch.ones_like(f), create_graph=True)[0]
    ddf = torch.autograd.grad(df, eta, torch.ones_like(df), create_graph=True)[0]
    dddf = torch.autograd.grad(ddf, eta, torch.ones_like(ddf), create_graph=True)[0]
    return f, df, ddf, dddf


def train_model(model, save_name, model_type):
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.999)
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).to(device)

    eta_0 = torch.tensor([[0.0]], device=device)
    eta_inf = torch.tensor([[10.0]], device=device)

    history = []
    epochs = 2000

    print(f"--- Starting {save_name} ---")

    for epoch in range(epochs + 1):
        optimiser.zero_grad()

        # Physics ODE Loss
        f, df, ddf, dddf = get_gradients(model, collocation_points)
        loss_ode = torch.mean((2 * dddf + f * ddf) ** 2)

        # Boundary Values
        f0, df0, ddf0, _ = get_gradients(model, eta_0)
        _, df_inf, _, _ = get_gradients(model, eta_inf)
        history.append(ddf0.item())

        if model_type == "vanilla":
            # Must learn everything
            loss_wall = (f0 - 0.0) ** 2 + (df0 - 0.0) ** 2
            loss_bc = (df_inf - 1.0) ** 2
            total_loss = loss_ode + loss_wall + loss_bc

        elif model_type == "exp_ansatz":
            # Hardcodes f(0)=0 and df(inf)=1. Must learn df(0)=0.
            loss_wall = (df0 - 0.0) ** 2
            total_loss = loss_ode + loss_wall

        elif model_type == "square_exp_ansatz":
            # Hardcodes f(0)=0 and df(0)=0. Must learn df(inf)=1.
            loss_bc = (df_inf - 1.0) ** 2
            total_loss = loss_ode + loss_bc

        elif model_type == "polynomial_ansatz":
            # Hardcodes f(0)=0 and df(0)=0. Must learn df(inf)=1.
            loss_bc = (df_inf - 1.0) ** 2
            total_loss = loss_ode + loss_bc

        elif model_type == "exact_ansatz":
            # Hardcodes f(0)=0, df(0)=0, and df(inf)=1.
            # The network only has to learn the physics!
            total_loss = loss_ode

        total_loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:4d} | Total Loss: {total_loss.item():.6f} | f''(0): {ddf0.item():.4f} | df(inf): {df_inf.item():.4f}")

    np.save(f"data/{save_name}_history.npy", np.array(history))
    torch.save(model.state_dict(), f"data/{save_name}.pth")
    print(f"Completed {save_name}.\n")


if __name__ == "__main__":
    # train_model(VanillaPINN().to(device), "vanilla_pinn", "vanilla")
    # train_model(PolynomialAnsatzPINN().to(device), "polynomial_ansatz_pinn", "polynomial_ansatz")
    # train_model(ExpAnsatzPINN().to(device), "exp_ansatz_pinn", "exp_ansatz")
    # train_model(SquaredAnsatzPINN().to(device), "square_exp_ansatz_pinn", "square_exp_ansatz")
    train_model(ExactAnsatzPINN().to(device), "exact_ansatz_pinn", "exact_ansatz")