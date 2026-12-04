"""Dense XFOIL sweep -> data/xfoil_grid.csv. Run: python xfoil_grid.py [path/to/xfoil]"""
import sys, shutil, numpy as np, pandas as pd
import xfoil_run as X

def script(code, alpha, Re, ncrit, out):
    L = [f"NACA {code}", "PANE", "OPER", f"ITER {X.ITER}", f"VISC {Re:.0f}", "MACH 0", "VPAR", f"N {ncrit}", ""]
    # ramp from 0 in 0.5 deg steps so the BL solution converges progressively (also hits non-integer alphas)
    L.append(f"ASEQ 0 {alpha:g} {0.5 if alpha > 0 else -0.5:g}" if abs(alpha) > 0.01 else f"ALFA {alpha:g}")
    return "\n".join(L + [f"CPWR {out}", "", "QUIT", ""])
X.build_xfoil_script = script

ALPHAS = np.arange(-6, 8.01, 0.5)
RES = [50e3, 75e3, 100e3, 125e3, 150e3, 200e3]
if __name__ == "__main__":
    exe = sys.argv[1] if len(sys.argv) > 1 else (shutil.which("xfoil") or "xfoil")
    rows = []
    for foil in ("0012", "2412"):
        for Re in RES:
            for a in ALPHAS:
                r = X.run_xfoil(foil, float(a), Re, exe=exe)
                if r is None or not r["converged"]:
                    print(f"{foil} a={a:+.1f} Re={Re:.0f} FAILED/unconverged"); continue
                rows.append(pd.DataFrame(dict(foil=foil, alpha=a, Re=Re, surface=r["surface"], x=r["x"], Cp=r["Cp"], CL=r["CL"])))
    pd.concat(rows).to_csv("data/xfoil_grid.csv", index=False)
    print("wrote data/xfoil_grid.csv")