"""Inviscid Hess-Smith panel method (constant source + one vortex, Kutta at TE) for NACA 4-digit foils. Chord = 1, U = 1."""
import numpy as np


def naca4(code, n=200):
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    b = np.linspace(0, np.pi, n + 1);
    x = (1 - np.cos(b)) / 2
    yt = 5 * t * (0.2969 * np.sqrt(
        x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)  # closed (sharp) TE
    if m > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dy = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = dy = np.zeros_like(x)
    th = np.arctan(dy)
    xu, yu, xl, yl = x - yt * np.sin(th), yc + yt * np.cos(th), x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.r_[xu[::-1], xl[1:]], np.r_[yu[::-1], yl[1:]]  # CCW: TE -> upper -> LE -> lower -> TE


def solve(code, alpha_deg, n=200):
    X, Y = naca4(code, n);
    a = np.deg2rad(alpha_deg)
    xa, ya, xb, yb = X[:-1], Y[:-1], X[1:], Y[1:]
    L = np.hypot(xb - xa, yb - ya);
    tx, ty = (xb - xa) / L, (yb - ya) / L
    mx, my = -ty, tx;
    nx, ny = -mx, -my  # m inward, n outward
    xc, yc = (xa + xb) / 2, (ya + yb) / 2;
    N = len(L)
    dx, dy = xc[:, None] - xa[None], yc[:, None] - ya[None]
    xi, eta = dx * tx[None] + dy * ty[None], dx * mx[None] + dy * my[None]
    us = np.log((xi ** 2 + eta ** 2) / ((xi - L[None]) ** 2 + eta ** 2)) / (4 * np.pi)
    vs = (np.arctan2(eta, xi - L[None]) - np.arctan2(eta, xi)) / (2 * np.pi)
    Sx, Sy = us * tx[None] + vs * mx[None], us * ty[None] + vs * my[None]
    Vx, Vy = -vs * tx[None] + us * mx[None], -vs * ty[None] + us * my[None]
    An, At = Sx * nx[:, None] + Sy * ny[:, None], Sx * tx[:, None] + Sy * ty[:, None]
    Bn, Bt = (Vx * nx[:, None] + Vy * ny[:, None]).sum(1), (Vx * tx[:, None] + Vy * ty[:, None]).sum(1)
    i = np.arange(N);
    An[i, i], At[i, i] = 0.5, 0.0
    Bn = Bn - (Vx * nx[:, None] + Vy * ny[:, None])[i, i];
    Bt = Bt - (Vx * tx[:, None] + Vy * ty[:, None])[i, i] + 0.5  # self terms
    Vinf = np.array([np.cos(a), np.sin(a)])
    A = np.zeros((N + 1, N + 1));
    b = np.zeros(N + 1)
    A[:N, :N], A[:N, N], b[:N] = An, Bn, -(Vinf[0] * nx + Vinf[1] * ny)
    A[N, :N], A[N, N], b[N] = At[0] + At[-1], Bt[0] + Bt[-1], -(Vinf[0] * (tx[0] + tx[-1]) + Vinf[1] * (ty[0] + ty[-1]))
    s = np.linalg.solve(A, b)
    Vt = Vinf[0] * tx + Vinf[1] * ty + At @ s[:N] + Bt * s[N]
    Cp = 1 - Vt ** 2
    Cx, Cy = -np.sum(Cp * nx * L), -np.sum(Cp * ny * L)
    return dict(xc=xc, yc=yc, Cp=Cp, Cn=Cy, Ca=Cx, Cl=Cy * np.cos(a) - Cx * np.sin(a))


def cp_at(res, x, y):
    """Cp at the panel centre nearest each (x, y) [chord units]."""
    d = (res["xc"][None] - np.asarray(x)[:, None]) ** 2 + (res["yc"][None] - np.asarray(y)[:, None]) ** 2
    return res["Cp"][d.argmin(1)]


if __name__ == "__main__":
    for code, al in [("0012", 0), ("0012", 6), ("2412", 0), ("2412", 3)]:
        r = solve(code, al);
        print(code, al, "Cl=%.3f" % r["Cl"], "Cp_max=%.3f" % r["Cp"].max(), "Cp_min=%.3f" % r["Cp"].min())
