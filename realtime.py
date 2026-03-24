import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.patches import Polygon

# Import your cleanly hardcoded model and the numerical solver
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def main():
    # 1. Load the trained DeepONet
    model = DeepONet()
    try:
        model.load_state_dict(torch.load('data/pi_deeponet_best.pth', map_location='cpu', weights_only=True))
    except FileNotFoundError:
        print("Error: Could not find 'data/pi_deeponet_best.pth'. Please train the model first.")
        return

    # 2. Setup Figure and Axes
    fig, (ax_geom, ax_prof) = plt.subplots(1, 2, figsize=(14, 6))
    plt.subplots_adjust(bottom=0.25, wspace=0.3)
    fig.canvas.manager.set_window_title('DeepONet vs Exact: Real-Time Solver')

    # --- Geometry Axis (Left) ---
    ax_geom.set_xlim(-1.2, 1.2)  # Widened to fit the backward wedge
    ax_geom.set_ylim(-1.2, 1.2)
    ax_geom.set_aspect('equal')
    ax_geom.set_title("Physical Flow Geometry", fontsize=14)
    ax_geom.axis('off')

    # Initialize the physical wedge patch
    wedge_patch = Polygon([[0, 0], [1, 0], [1, -0.05], [0, -0.05]], closed=True, color='slategray', zorder=2)
    ax_geom.add_patch(wedge_patch)

    # Add flow indicator arrows
    for y_pos in [-0.5, 0.0, 0.5]:
        ax_geom.arrow(-0.8, y_pos, 0.3, 0, head_width=0.05, color='blue', alpha=0.3, zorder=1)
    ax_geom.text(-0.9, 0.0, "Free\nStream", color='blue', va='center', ha='right', alpha=0.6)

    # --- Velocity Profile Axis (Right) ---
    ax_prof.set_xlim(0, 8)
    ax_prof.set_ylim(0, 1.05)
    ax_prof.set_xlabel("$\\eta$ (Similarity Variable)", fontsize=12)
    ax_prof.set_ylabel("$u/U_e = f'(\\eta)$", fontsize=12)
    ax_prof.set_title("Real-Time Velocity Profile", fontsize=14)
    ax_prof.grid(True, ls="--", alpha=0.5)

    # Initialize BOTH prediction and exact lines
    eta_vals = np.linspace(0, 10, 200)
    line_exact, = ax_prof.plot([], [], color='black', lw=2, linestyle='-', alpha=0.6, label="Exact (ODE Solver)")
    line_pred, = ax_prof.plot([], [], color='#d73027', lw=3, linestyle='--', label="DeepONet Prediction")

    # Text box to show real-time MSE error
    error_text = ax_prof.text(0.5, 0.2, '', fontsize=11, bbox=dict(facecolor='white', alpha=0.8))
    ax_prof.legend(loc="lower right")

    # --- The Slider ---
    ax_slider = plt.axes([0.25, 0.1, 0.5, 0.03])  # [left, bottom, width, height]
    beta_slider = Slider(
        ax=ax_slider,
        label='$\\beta$ (Pressure Gradient / Wedge Angle)',
        valmin=-0.15,
        valmax=1.333,
        valinit=0.0,
        color='#4575b4'
    )

    # --- Update Function ---
    def update(val):
        beta = beta_slider.val

        # 1. Visually update the Wedge Geometry (Using robust circular projection)
        theta = beta * (np.pi / 2)
        R = 2.0

        if beta == 0.0:
            # Artificially thicken the Blasius flat plate so it is visible
            vertices = [[0, 0], [R, 0], [R, -0.05], [0, -0.05]]
        elif beta > 0.0:
            x_face = R * np.cos(theta)
            y_face = R * np.sin(theta)
            vertices = [[0, 0], [x_face, y_face], [2.0, y_face], [2.0, -y_face], [x_face, -y_face]]
        else:
            x_face = R * np.cos(theta)
            y_face = R * np.sin(theta)  # theta is negative here
            vertices = [[0, 0], [x_face, y_face], [x_face, -1.2], [0, -1.2]]

        wedge_patch.set_xy(vertices)

        # 2. Mathematically update the Exact Numerical Solution
        exact_data = generate_fs_data([beta])[0]
        eta_exact = exact_data['eta']
        u_exact = exact_data['u']
        line_exact.set_data(eta_exact, u_exact)

        # 3. Mathematically update the DeepONet Prediction
        b_tensor = torch.tensor([[beta]] * len(eta_exact), dtype=torch.float32)
        e_tensor = torch.tensor([[e] for e in eta_exact], dtype=torch.float32, requires_grad=True)

        f_pred = model(b_tensor, e_tensor)
        u_pred_tensor = torch.autograd.grad(f_pred, e_tensor, grad_outputs=torch.ones_like(f_pred))[0]
        u_pred = u_pred_tensor.detach().numpy().flatten()

        line_pred.set_data(eta_exact, u_pred)

        # 4. Calculate and display Real-Time MSE
        mse_error = np.mean((u_exact - u_pred) ** 2)
        error_text.set_text(f'Real-Time MSE: {mse_error:.2e}')

        fig.canvas.draw_idle()

    # Trigger update immediately so it draws the valinit state
    beta_slider.on_changed(update)
    update(0.0)

    plt.show()


if __name__ == '__main__':
    main()