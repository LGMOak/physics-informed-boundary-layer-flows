"""Drive XFOIL (viscous, e^N transition) for every (foil, alpha, Re) in data/exp_cp.csv -> data/xfoil_cp.csv."""
import os, re, subprocess, shutil, sys
import numpy as np
import pandas as pd

NCRIT, ITER = 9.0, 500

def build_xfoil_script(code, alpha, Re, ncrit, out_file):
    lines = [
        f"NACA {code}",
        "PANE",
        "OPER",
        f"ITER {ITER}",
        f"VISC {Re:.0f}",
        "MACH 0",
        "VPAR",
        f"N {ncrit}",
        "",
    ]
    if abs(alpha) > 0.5:
        step = 1.0 if alpha > 0 else -1.0
        lines.append(f"ASEQ 0 {alpha:g} {step:g}")
    else:
        lines.append(f"ALFA {alpha:g}")

    lines += [
        f"CPWR {out_file}",
        "",
        "QUIT",
        "",
    ]
    return "\n".join(lines)

def run_xfoil(code, alpha, Re, exe="xfoil", ncrit=NCRIT, timeout=60):
    out = f"_cp_{code}_{alpha:+.2f}_{int(Re)}.txt"
    if os.path.exists(out):
        os.remove(out)

    script = build_xfoil_script(code, alpha, Re, ncrit, out)
    use_xvfb = (os.name != "nt") and (not os.environ.get("DISPLAY")) and (shutil.which("xvfb-run") is not None)
    cmd = ["xvfb-run", "-a", exe] if use_xvfb else [exe]

    try:
        proc = subprocess.run(cmd, input=script, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None

    if not os.path.exists(out):
        return None

    rows = []
    with open(out) as f:
        for line in f:
            parts = line.split()
            if len(parts) in (2, 3) and re.match(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$", parts[0]):
                rows.append([float(p.replace("D", "E")) for p in parts])
    os.remove(out)
    if not rows:
        return None

    arr = np.array(rows, float)
    x = arr[:, 0]
    y = arr[:, 1] if arr.shape[1] == 3 else np.full_like(x, np.nan)
    Cp = arr[:, -1]

    # XFOIL CPWR orders points from upper TE (x=1) -> LE (x=0) -> lower TE (x=1)
    i_le = int(np.argmin(x))
    surface = np.array(["upper"] * len(x), dtype=object)
    surface[i_le + 1:] = "lower"

    cl_matches = re.findall(r"CL =\s*(-?\d+\.\d+)", proc.stdout)
    tail = proc.stdout.split("ALFA")[-1] if "ALFA" in proc.stdout else proc.stdout[-500:]
    converged = ("Convergence failed" not in tail) and ("VISCAL:  Convergence failed" not in tail)

    return dict(
        x=x, y=y, Cp=Cp, surface=surface,
        converged=converged,
        CL=float(cl_matches[-1]) if cl_matches else np.nan,
    )

if __name__ == "__main__":
    exe = sys.argv[1] if len(sys.argv) > 1 else (shutil.which("xfoil") or "xfoil")
    d = pd.read_csv("data/exp_cp.csv", dtype={"foil": str})
    runs = d.groupby(["foil", "alpha", "rpm"], as_index=False).Re.first()

    rows = []
    for _, r in runs.iterrows():
        Re = round(r.Re, -3)
        res = run_xfoil(r.foil, r.alpha, Re, exe=exe)
        if res is None:
            print(f"{r.foil} a={r.alpha:+.0f} Re={Re:.0f}: FAILED")
            continue
        print(f"{r.foil} a={r.alpha:+.0f} Re={Re:.0f}: CL={res['CL']:.3f} converged={res['converged']}")
        rows.append(pd.DataFrame(dict(
            foil=r.foil, alpha=r.alpha, rpm=r.rpm, Re=Re,
            surface=res["surface"], x=res["x"], y=res["y"], Cp=res["Cp"],
            converged=res["converged"], CL=res["CL"]
        )))

    pd.concat(rows, ignore_index=True).to_csv("data/xfoil_cp.csv", index=False)
    print(f"Wrote data/xfoil_cp.csv ({len(rows)}/{len(runs)} runs)")