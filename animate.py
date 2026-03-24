import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon

# Import your cleanly hardcoded model and numerical solver
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def main():
    # 1. Load the trained DeepONet
    model = DeepONet()
    try:
        model.load_state_dict(torch.load('data/pi_deeponet_best.pth', map_location='cpu', weights_only=True))
    except FileNotFoundError:
        print("Error: Could not find 'data/pi_deeponet_best.pth'.")
        return

    os.makedirs('figures', exist_ok=True)

    # 2. Setup Figure and Axes
    fig, (ax_geom, ax_prof) = plt.subplots(1, 2, figsize=(14, 6))
    plt.subplots_adjust(bottom=0.15, wspace=0.3)
    fig.suptitle('Falkner-Skan Operator Learning: DeepONet vs Exact', fontsize=16, y=0.95)

    # --- Geometry Axis (Left) ---
    ax_geom.set_xlim(-1.2, 1.2)
    ax_geom.set_ylim(-1.2, 1.2)
    ax_geom.set_aspect('equal')
    ax_geom.set_title("Physical Flow Geometry", fontsize=14)
    ax_geom.axis('off')

    wedge_patch = Polygon([[0, 0], [1, 0], [1, -0.05], [0, -0.05]], closed=True, color='slategray', zorder=2)
    ax_geom.add_patch(wedge_patch)

    for y_pos in [-0.5, 0.0, 0.5]:
        ax_geom.arrow(-0.8, y_pos, 0.3, 0, head_width=0.05, color='blue', alpha=0.3, zorder=1)
    ax_geom.text(-0.9, 0.0, "Free\nStream", color='blue', va='center', ha='right', alpha=0.6)

    # A text box to display the current Beta value in real-time
    beta_text = ax_geom.text(-1.0, 1.0, '', fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # --- Velocity Profile Axis (Right) ---
    ax_prof.set_xlim(0, 8)
    ax_prof.set_ylim(0, 1.05)
    ax_prof.set_xlabel("$\\eta$ (Similarity Variable)", fontsize=12)
    ax_prof.set_ylabel("$u/U_\\infty = f'(\\eta)$", fontsize=12)
    ax_prof.set_title("Velocity Profile Comparison", fontsize=14)
    ax_prof.grid(True, ls="--", alpha=0.5)

    # Initialize the two lines
    eta_vals = np.linspace(0, 10, 200)
    line_exact, = ax_prof.plot([], [], color='black', lw=2, linestyle='-', alpha=0.6, label="Exact (Numerical)")
    line_pred, = ax_prof.plot([], [], color='#d73027', lw=3, linestyle='--', label="DeepONet Prediction")
    ax_prof.legend(loc="lower right")

    # 3. Define the Animation Sequence (100 frames from -0.15 to 1.333)
    num_frames = 100
    beta_sequence = np.linspace(-0.15, 1.333, num_frames)

    # 4. The Animation Update Function
    def animate(frame_idx):
        beta = beta_sequence[frame_idx]
        beta_text.set_text(f'$\\beta$ = {beta:.3f}')

        print(f"Rendering frame {frame_idx + 1}/{num_frames} (Beta: {beta:.3f})...", end='\r')

        # --- A. Update Geometry ---
        theta = beta * (np.pi / 2)
        R = 2.0

        if beta == 0.0:
            vertices = [[0, 0], [R, 0], [R, -0.05], [0, -0.05]]
        elif beta > 0.0:
            x_face = R * np.cos(theta)
            y_face = R * np.sin(theta)
            vertices = [[0, 0], [x_face, y_face], [2.0, y_face], [2.0, -y_face], [x_face, -y_face]]
        else:
            x_face = R * np.cos(theta)
            y_face = R * np.sin(theta)
            vertices = [[0, 0], [x_face, y_face], [x_face, -1.2], [0, -1.2]]

        wedge_patch.set_xy(vertices)

        # --- B. Calculate Exact Solution ---
        # generate_fs_data returns a list of dicts, we pass a list of one beta
        exact_data = generate_fs_data([beta])[0]
        eta_exact = exact_data['eta']
        u_exact = exact_data['u']
        line_exact.set_data(eta_exact, u_exact)

        # --- C. Calculate DeepONet Prediction ---
        b_tensor = torch.tensor([[beta]] * len(eta_vals), dtype=torch.float32)
        e_tensor = torch.tensor([[e] for e in eta_vals], dtype=torch.float32, requires_grad=True)

        f_pred = model(b_tensor, e_tensor)
        u_pred_tensor = torch.autograd.grad(f_pred, e_tensor, grad_outputs=torch.ones_like(f_pred))[0]
        u_pred = u_pred_tensor.detach().numpy().flatten()

        line_pred.set_data(eta_vals, u_pred)

        return line_exact, line_pred, wedge_patch, beta_text

    # 5. Render and Save the GIF
    print(f"Starting GIF generation ({num_frames} frames). This will take a moment to solve the ODEs...")
    anim = animation.FuncAnimation(fig, animate, frames=num_frames, interval=100, blit=True)

    gif_path = 'figures/falkner_skan_sweep.gif'
    # 'pillow' is built into matplotlib and doesn't require installing external dependencies like ImageMagick
    anim.save(gif_path, writer='pillow', fps=15)

    print(f"\nSuccess! GIF saved to {gif_path}")


if __name__ == '__main__':
    main()