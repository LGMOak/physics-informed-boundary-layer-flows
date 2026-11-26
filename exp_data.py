"""Parse NACA_foil.ods + TAP_MAP_*.csv -> data/exp_cp.csv (one row per tap per run) and print QC.
Manometer convention (suction tunnel, reading = patm - p_tap in inH2O): Cp = 1 - h/h_q, h_q = freestream dynamic head."""
import re, numpy as np, pandas as pd
ODS = "experiment/NACA_foil.ods"
RHO, NU, CHORD, INH2O = 1.19, 1.55e-5, 0.090, 248.84   # Brisbane ~25C; chord from tap table (77.85mm/0.865)
SIGMA_H = 0.05                                            # inH2O, half a division (assumed 0.1 division)
SHEETS = {"NACA 0012": "0012", "NACA 2412": "2412"}
Q_MODE = "fit"                                            # "fit": h_q = k*rpm^2 pooled fit; "meas": per-run ambient where recorded

def num(v):
    try: return float(v)
    except (TypeError, ValueError): return np.nan

def parse_sheet(df, foil):
    rows, alpha, taps, wake = [], None, None, False
    for _, r in df.iterrows():
        a = str(r[0]); m = re.match(r"Alpha=(-?\d+(?:\.\d+)?)", a)
        if m:
            alpha, wake, taps = float(m.group(1)), str(r[1]).strip().lower() == "wake", None
            if not wake and pd.notna(num(r[2])): taps = [int(num(v)) for v in r[2:] if pd.notna(num(v))]
            continue
        if wake or alpha is None: continue
        if pd.isna(num(r[0])) and pd.isna(num(r[1])) and pd.notna(num(r[2])):   # tap-id row
            taps = [int(num(v)) for v in r[2:] if pd.notna(num(v))]; continue
        if taps is not None and pd.notna(num(r[0])):                              # data row
            vals = [num(v) for v in r[2:2 + len(taps)]]
            for t, h in zip(taps, vals):
                rows.append(dict(foil=foil, alpha=alpha, rpm=num(r[0]), tap=t, h=h, h_amb_meas=num(r[1])))
    return pd.DataFrame(rows)

def build(ods=ODS):
    sheets = pd.read_excel(ods, engine="odf", sheet_name=None, header=None)
    out = []
    for sh, foil in SHEETS.items():
        d = parse_sheet(sheets[sh], foil)
        d = d.groupby(["foil", "alpha", "rpm", "tap"], as_index=False).agg(h=("h", "mean"), h_amb_meas=("h_amb_meas", "first"),
                                                                           n_reads=("h", "size"))   # tap 6 duplicated in 0012 a=0
        tm = pd.read_csv(f"experiment/TAP_MAP_NACA{foil}.csv").rename(columns={"socket/tube": "tap", "x/c": "x_c", "x_mm_from_LE": "x_mm"})
        out.append(d.merge(tm[["tap", "surface", "x_c", "x_mm", "y_mm"]], on="tap"))
    d = pd.concat(out, ignore_index=True)
    # freestream dynamic head: pooled quadratic fit through the origin on all recorded ambient readings
    rec = d.dropna(subset=["h_amb_meas"]).drop_duplicates(["foil", "alpha", "rpm"])
    k = np.sum(rec.h_amb_meas * rec.rpm**2) / np.sum(rec.rpm**4)
    d["h_fit"] = k * d.rpm**2
    d["h_q"] = d.h_fit if Q_MODE == "fit" else d.h_amb_meas.fillna(d.h_fit)
    d["amb_outlier"] = (d.h_amb_meas - d.h_fit).abs() / d.h_fit > 0.25
    d["q_Pa"] = d.h_q * INH2O
    d["U"] = np.sqrt(2 * d.q_Pa / RHO)
    d["Re"] = d.U * CHORD / NU
    d["Cp"] = 1 - d.h / d.h_q
    d["sigma_Cp"] = np.sqrt((SIGMA_H / d.h_q) ** 2 + ((1 - d.Cp) * SIGMA_H / d.h_q) ** 2)
    return d, k, rec

if __name__ == "__main__":
    d, k, rec = build()
    d.to_csv("data/exp_cp.csv", index=False)
    print(f"h_q = {k:.3e} * rpm^2   ({len(d)} rows, {d.groupby(['foil','alpha','rpm']).ngroups} runs)")
    r = rec.assign(resid=(rec.h_amb_meas - k * rec.rpm**2) / (k * rec.rpm**2))
    print("\nAmbient reading vs fit (fractional residual):")
    print(r.pivot_table(index=["foil", "alpha"], columns="rpm", values="resid").round(2).to_string())
    print("\nRe per rpm:", d.groupby("rpm").Re.first().round(-2).to_dict())
    print("\nQC 1: LE tap (6) Cp at alpha=0 (expect ~1):")
    print(d[(d.tap == 6) & (d.alpha == 0)].pivot_table(index="foil", columns="rpm", values="Cp").round(2).to_string())
    f = d[(d.foil == "0012") & (d.alpha == 0)]
    up = f[f.surface == "upper"].set_index(["rpm", "x_c"]).Cp; lo = f[f.surface == "lower"].set_index(["rpm", "x_c"]).Cp
    print("\nQC 2: 0012 alpha=0 mirror symmetry, Cp_upper - Cp_lower (expect ~0):")
    print((up - lo).unstack("x_c").round(2).to_string())
    print(f"\nTypical sigma_Cp by rpm: {d.groupby('rpm').sigma_Cp.median().round(2).to_dict()}")