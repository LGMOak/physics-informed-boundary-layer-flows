import math


def calculate_gci(phi1, phi2, phi3, r=1.414):
    """
    Calculate GCI using Richardson Extrapolation.
    phi1: Fine mesh result (L2)
    phi2: Medium mesh result (L1)
    phi3: Coarse mesh result (L0)
    r: Refinement ratio (default is sqrt(2) based on your previous mesh script)
    """
    # Calculate the differences between grid levels
    eps32 = phi3 - phi2
    eps21 = phi2 - phi1

    # Calculate the apparent order of convergence (p)
    # Note: If eps32 / eps21 is negative, the solution is oscillating,
    # and Richardson extrapolation is technically invalid.
    try:
        p = math.log(abs(eps32 / eps21)) / math.log(r)
    except ValueError:
        print("Error: Solution is not converging monotonically.")
        return

    # Calculate the Richardson Extrapolated value (the "true" mathematical zero-grid value)
    phi_ext = (r ** p * phi1 - phi2) / (r ** p - 1)

    # Calculate approximate relative error between medium and fine
    ea21 = abs((phi1 - phi2) / phi1)

    # Calculate GCI for the fine grid using a Safety Factor (Fs) of 1.25
    # (1.25 is standard when using 3 or more grids)
    gci21 = (1.25 * ea21) / (r ** p - 1)

    print("--- Grid Convergence Study Results ---")
    print(f"Apparent order of convergence (p): {p:.4f}")
    print(f"Richardson Extrapolated Value:     {phi_ext:.6f}")
    print(f"Fine Mesh GCI:                     {gci21 * 100:.3f}%")

# Example usage (Replace these with your final converged Cd values!)
calculate_gci(phi1=0.29571713, phi2=0.29557449, phi3=0.29302351)

calculate_gci(phi1=0.23703967, phi2=0.23703421, phi3=0.28141223)