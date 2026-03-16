import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "xpu")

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
        return (x**2) * self.net(x)

def main():
    model = BlasiusPINN().to(device)
    model.load_state_dict(torch.load("data/blasius_pinn_model.pth", map_location=device, weights_only=True))

    model.eval()

    # Define physical fluid parameters
    U_inf = 1.0 # free stream velocity
    nu = 1e-4 # kinematic velocity

    # 2D physical grid (x,y)
    x_vals = np.linspace(0.05, 2.0, 300) # avoid x=0 for division by zero
    y_vals = np.linspace(0.0, 0.1, 300)
    X, Y = np.meshgrid(x_vals, y_vals)

    # calculate eta
    eta = Y * np.sqrt(U_inf / (nu * X))
    eta = np.clip(eta, 0.0, 10.0) # trained on eta up to 10.0
    eta_tensor = torch.tensor(eta.flatten(), dtype=torch.float32).view(-1, 1).to(device)
    eta_tensor.requires_grad_(True)

    # get f(eta) and f'(eta)
    f = model(eta_tensor)
    df = torch.autograd.grad(f, eta_tensor, torch.ones_like(f))[0]

    f_np = f.detach().cpu().numpy().reshape(X.shape)
    df_np = df.detach().cpu().numpy().reshape(X.shape)

    # Reconstruct physical velocities
    # u(x,y) = U_inf * f'(eta)
    u_vel = U_inf * df_np

    # v(x,y) = 0.5 * sqrt(nu * U_inf / x) * (eta * f'(eta) - f(eta))
    v_vel = 0.5 * np.sqrt(nu * U_inf / X) * (eta * df_np - f_np)

    # Calculate boundary layer thickness (u = 0.99 * U_inf)
    # theory suggests occurs at eta approx 4.9
    delta = 4.9 * np.sqrt(nu * x_vals / U_inf)

    # Plotting the resulting flow field
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Horizontal Velocity (u)
    cf1 = ax1.contourf(X, Y, u_vel, levels=100, cmap='coolwarm')
    ax1.plot(x_vals, delta, 'k--', linewidth=2, label="Boundary Layer Edge ($\delta_{99}$)")
    ax1.set_title("Streamwise Velocity $u(x,y)$")
    ax1.set_ylabel("$y$ (Vertical Distance)")
    ax1.legend(loc="upper left")
    fig.colorbar(cf1, ax=ax1, label="$u$ (m/s)")

    # Vertical Velocity (v)
    cf2 = ax2.contourf(X, Y, v_vel, levels=100, cmap='viridis')
    ax2.plot(x_vals, delta, 'k--', linewidth=2)
    ax2.set_title("Transverse Velocity $v(x,y)$")
    ax2.set_xlabel("$x$ (Distance along plate)")
    ax2.set_ylabel("$y$ (Vertical Distance)")
    fig.colorbar(cf2, ax=ax2, label="$v$ (m/s)")

    plt.tight_layout()
    plt.savefig("figures/physical_flow_field.png", dpi=300)
    print("Saved beautiful physical flow field to figures/physical_flow_field.png")
    plt.show()

if __name__ == "__main__":
    main()

