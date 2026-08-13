import pyvista as pv
import numpy as np
import matplotlib.pyplot as plt
import glob
import os


def perform_pod(vtk_files):
    """
    Performs Proper Orthogonal Decomposition on a set of VTK snapshots.
    Calculates the optimal p_dim for a DeepONet.
    """
    print(f"Loading {len(vtk_files)} snapshots for POD analysis...")

    # 1. Load data and flatten into snapshot matrices
    U_snapshots = []
    p_snapshots = []

    for file in vtk_files:
        mesh = pv.read(file)

        # Extract u, v, p and flatten them
        u = mesh['U'][:, 0]
        v = mesh['U'][:, 1]
        p_field = mesh['p']

        # Combine U and V into a single kinetic energy vector, or analyze them separately
        # Here we analyze Velocity (U, V) and Pressure (p) separately to see which needs more modes
        uv_combined = np.hstack((u, v))

        U_snapshots.append(uv_combined)
        p_snapshots.append(p_field)

    # Form the snapshot matrices (Columns = Snapshots, Rows = Spatial Points)
    X_u = np.column_stack(U_snapshots)
    X_p = np.column_stack(p_snapshots)

    # 2. Subtract the temporal/ensemble mean
    X_u_mean = np.mean(X_u, axis=1, keepdims=True)
    X_p_mean = np.mean(X_p, axis=1, keepdims=True)

    X_u_fluc = X_u - X_u_mean
    X_p_fluc = X_p - X_p_mean

    # 3. Perform SVD (Singular Value Decomposition)
    print("Performing SVD on Velocity field...")
    U_u, S_u, Vh_u = np.linalg.svd(X_u_fluc, full_matrices=False)

    print("Performing SVD on Pressure field...")
    U_p, S_p, Vh_p = np.linalg.svd(X_p_fluc, full_matrices=False)

    # 4. Calculate Energy Spectrum (Eigenvalues)
    lambda_u = S_u ** 2
    lambda_p = S_p ** 2

    energy_u = lambda_u / np.sum(lambda_u)
    energy_p = lambda_p / np.sum(lambda_p)

    cumulative_u = np.cumsum(energy_u)
    cumulative_p = np.cumsum(energy_p)

    # 5. Plot the Energy Spectrum
    plt.figure(figsize=(10, 5))

    modes = np.arange(1, len(cumulative_u) + 1)
    plt.plot(modes, cumulative_u, 'b-o', label='Velocity Energy', linewidth=2)
    plt.plot(modes, cumulative_p, 'r-s', label='Pressure Energy', linewidth=2)

    plt.axhline(y=0.99, color='k', linestyle='--', label='99% Energy Threshold')
    plt.axhline(y=0.999, color='gray', linestyle=':', label='99.9% Energy Threshold')

    plt.title("Cumulative Energy vs. Number of POD Modes (p_dim)")
    plt.xlabel("Number of Modes (p_dim)")
    plt.ylabel("Cumulative Energy Retained")
    plt.xticks(modes)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Print numerical results
    print("\n--- POD RESULTS ---")
    for thresh in [0.95, 0.99, 0.999]:
        u_modes = np.argmax(cumulative_u >= thresh) + 1
        p_modes = np.argmax(cumulative_p >= thresh) + 1
        print(f"Modes for {thresh * 100}% Velocity Energy: {u_modes}")
        print(f"Modes for {thresh * 100}% Pressure Energy: {p_modes}")


# --- Run the Script ---
data_directory = "openFOAM/POD/"

search_pattern = os.path.join(data_directory, "*.vtk")
vtk_sweep = glob.glob(search_pattern)
vtk_sweep.sort()

if len(vtk_sweep) == 0:
    print(f"Error: No VTK files found in {data_directory}")
else:
    perform_pod(vtk_sweep)