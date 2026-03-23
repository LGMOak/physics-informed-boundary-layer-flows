import torch
import torch.nn as nn
import numpy as np
from fs_numerical import generate_fs_data

class DeepONet(nn.Module):
    """
    Data-driven supervised learning
    """
    def __init__(self, branch_dim=1, trunk_dim=1, hidden_dim=64, p_dim=40):
        super().__init__()

        # Branch Network: Process Beta parameter
        self.branch = nn.Sequential(
            nn.Linear(branch_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, p_dim)
        )

        # Trunk network: Process spatial domain Eta
        self.trunk = nn.Sequential(
            nn.Linear(trunk_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, p_dim)
        )

        # bias
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u_branch, y_trunk):
        b = self.branch(u_branch)
        t = self.trunk(y_trunk)

        # Dot product over latent dimension
        output = torch.sum(b * t, dim=1, keepdim=True) + self.bias
        return output

def train():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    print(f"Training on device: {device}")

    beta_inputs = []
    eta_inputs = []
    u_targets = []
    loss_history = []

    beta_train = np.linspace(-0.15, 1.0, 50)
    train_data = generate_fs_data(beta_train)

    for data in train_data:
        b_val = data['beta']
        for e_val, u_val in zip(data['eta'], data['u']):
            beta_inputs.append([b_val])
            eta_inputs.append([e_val])
            u_targets.append([u_val])

    tensor_beta = torch.tensor(beta_inputs, dtype=torch.float32).to(device)
    tensor_eta = torch.tensor(eta_inputs, dtype=torch.float32).to(device)
    tensor_u = torch.tensor(u_targets, dtype=torch.float32).to(device)

    model = DeepONet().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=500)
    criterion = nn.MSELoss()

    epochs = 10000
    for epoch in range(epochs+1):
        optimiser.zero_grad()

        predictions = model(tensor_beta, tensor_eta)

        loss = criterion(predictions, tensor_u)
        loss_history.append(loss.item())

        loss.backward()
        optimiser.step()
        scheduler.step(loss)

        if epoch % 500 == 0:
            print(f"Epoch {epoch} | Loss: {loss.item():.6f}")

    model_save_path = 'data/vanilla_deeponet.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f"Model weights saved to {model_save_path}")

    np.save('data/loss_history.npy', loss_history)
    print("Loss history saved to data/loss_history.npy")

if __name__ == '__main__':
    train()