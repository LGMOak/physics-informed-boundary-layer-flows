import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider
from matplotlib.patches import Polygon

from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def main():
    model = DeepONet()
    model.load_state_dict(torch.load('data/pi_deeponet_ansatz.pth', map_location='cpu', weights_only=True))
    model.eval()

    fig, (ax_geom, ax_prof) = plt.subplots(1, 2, figsize=(14, 6))
    plt.subplots_adjust(bottom=0.25, top=0.85, wspace=0.3)

    # Initialize Plotting Objects
    wedge_patch = Polygon([[0, 0], [1, 0], [1, -0.05], [0, -0.05]], color='slategray', zorder=2)
    ax_geom.add_patch(wedge_patch)

    line_exact, = ax_prof.plot([], [], color='black', lw=2, alpha=0.6, label="Exact (Numerical)")
    line_pred, = ax_prof.plot([], [], color='#d73027', lw=3, ls='--', label="DeepONet Prediction")

    beta_display = ax_geom.text(-1.1, 1.1, '', fontsize=12, fontweight='bold',
                                bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray'))

    mse_text = ax_prof.text(0.5, 0.1, '', fontsize=11, color='grey', fontweight='bold',
                            bbox=dict(facecolor='white', alpha=0.8))

    def refresh_static_ui():
        """Handles all visual elements shared by Widget and GIF."""
        # 1. Main Title
        fig.suptitle("Operator Learning for Falkner-Skan Boundary Layers",
                     fontsize=16, fontweight='bold', y=0.95)

        # 2. Geometry Axis
        ax_geom.set_xlim(-1.2, 1.2);
        ax_geom.set_ylim(-1.2, 1.2)
        ax_geom.set_aspect('equal');
        ax_geom.axis('off')
        ax_geom.set_title("Physical Flow Geometry", fontsize=13, pad=10)
        for y in [-0.5, 0.0, 0.5]:
            ax_geom.arrow(-1.0, y, 0.25, 0, head_width=0.06, color='blue', alpha=0.2)

        # 3. Profile Axis
        ax_prof.set_xlim(0, 8);
        ax_prof.set_ylim(0, 1.05)
        ax_prof.set_title("Velocity Profile $u/U_e$", fontsize=13, pad=10)
        ax_prof.set_xlabel(r"$\eta$ (Similarity Variable)")
        ax_prof.grid(True, ls="--", alpha=0.3)

        ax_prof.legend(loc="lower right", fontsize=10)

    def update_physics(beta):
        # Wedge Geometry logic
        theta = beta * (np.pi / 2);
        R = 2.0
        if beta == 0.0:
            v = [[0, 0], [R, 0], [R, -0.05], [0, -0.05]]
        elif beta > 0.0:
            v = [[0, 0], [R * np.cos(theta), R * np.sin(theta)], [2, R * np.sin(theta)], [2, -R * np.sin(theta)],
                 [R * np.cos(theta), -R * np.sin(theta)]]
        else:
            v = [[0, 0], [R * np.cos(theta), R * np.sin(theta)], [R * np.cos(theta), -1.2], [0, -1.2]]
        wedge_patch.set_xy(v)
        beta_display.set_text(fr'$\beta = {beta:.3f}$')

        angle_deg = beta * 180
        beta_display.set_text(fr'$\beta = {beta:.3f}$' + '\n' + fr'Angle: {angle_deg:.1f}$^\circ$')

    def update(val):
        beta = beta_slider.val
        refresh_static_ui()
        update_physics(beta)

        num_pts = 200
        eta_grid = np.linspace(0, 10, num_pts)
        exact_data = generate_fs_data([beta], num_eta_points=num_pts)[0]
        u_ex = np.interp(eta_grid, exact_data['eta'], exact_data['u'])

        b_t = torch.tensor([[beta]] * num_pts, dtype=torch.float32)
        e_t = torch.tensor([[e] for e in eta_grid], dtype=torch.float32, requires_grad=True)
        u_pr = torch.autograd.grad(model(b_t, e_t), e_t, grad_outputs=torch.ones_like(e_t))[
            0].detach().numpy().flatten()

        line_exact.set_data(eta_grid, u_ex)
        line_pred.set_data(eta_grid, u_pr)
        mse_text.set_text(f'MSE: {np.mean((u_ex - u_pr) ** 2):.2e}')
        fig.canvas.draw_idle()

    ax_slider_area = plt.axes([0.25, 0.08, 0.5, 0.03])
    beta_slider = Slider(ax_slider_area, r'$\beta$', -0.1988, 1.333, valinit=0.0, color='gray')
    beta_slider.on_changed(update)

    def on_close(event):
        print("\nWindow closed. Generating final GIF...")
        os.makedirs('figures', exist_ok=True)
        beta_slider.ax.set_visible(False)
        mse_text.set_visible(False)

        num_frames = 120
        beta_seq = np.linspace(-0.1988, 1.333, num_frames)

        def anim_update(i):
            beta = beta_seq[i]
            print(f"Rendering Frame {i + 1}/{num_frames}", end='\r')
            refresh_static_ui()
            update_physics(beta)

            exact = generate_fs_data([beta])[0]
            line_exact.set_data(exact['eta'], exact['u'])

            eta_vals = np.linspace(0, 10, 200)
            b_t = torch.tensor([[beta]] * 200, dtype=torch.float32)
            e_t = torch.tensor([[e] for e in eta_vals], dtype=torch.float32, requires_grad=True)
            u_pr = torch.autograd.grad(model(b_t, e_t), e_t, grad_outputs=torch.ones_like(e_t))[0].detach().numpy()
            line_pred.set_data(eta_vals, u_pr)

        ani = animation.FuncAnimation(fig, anim_update, frames=num_frames, blit=False)
        ani.save('figures/falkner_skan_sweep.gif', writer='pillow', fps=12)
        print("\nGIF Saved to figures/falkner_skan_sweep.gif!")

    fig.canvas.mpl_connect('close_event', on_close)
    update(0.0)
    plt.show()


if __name__ == '__main__':
    main()