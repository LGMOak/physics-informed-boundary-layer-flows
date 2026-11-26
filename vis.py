import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
U="data/"
d=pd.read_csv(U+"exp_cp_compared.csv",dtype={"foil":str})
cn=pd.read_csv(U+"cn_summary.csv",dtype={"foil":str})
d=d[d.rpm==1000].copy(); d["err"]=d.Cp-d.Cp_xfoil
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})

# ---- Fig 1: which taps can be trusted (1000 rpm) ----
cases=[("2412",-3),("2412",0),("2412",3),("0012",0),("0012",2),("0012",6)]
cols=[("upper",x) for x in (0.012,0.089,0.278,0.57,0.865)]+[("lower",x) for x in (0.012,0.089,0.278,0.57,0.865)]
M=np.full((6,10),np.nan)
for i,(f,a) in enumerate(cases):
    g=d[(d.foil==f)&(d.alpha==a)]
    for j,(s,x) in enumerate(cols):
        r=g[(g.surface==s)&(abs(g.x_c-x)<0.01)]
        if len(r): M[i,j]=abs(r.err.iloc[0])
cmap=ListedColormap(["#4daf4a","#f2c14e","#d1495b"]); norm=BoundaryNorm([0,0.1,0.25,10],3)
fig,ax=plt.subplots(figsize=(9,3.8))
ax.imshow(M,cmap=cmap,norm=norm,aspect="auto")
for i in range(6):
    for j in range(10):
        if np.isfinite(M[i,j]): ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=9,color="k")
ax.set_xticks(range(10)); ax.set_xticklabels([f"{x:g}" for _,x in cols],fontsize=9)
ax.set_yticks(range(6)); ax.set_yticklabels([f"NACA {f}, α={a:g}°" for f,a in cases])
ax.axvline(4.5,color="w",lw=4); ax.axhline(2.5,color="w",lw=4)
ax.set_xlabel("tap position x/c"); ax.xaxis.set_label_position("bottom")
ax.text(2,-0.8,"UPPER surface taps",ha="center",fontweight="bold"); ax.text(7,-0.8,"LOWER surface taps",ha="center",fontweight="bold")
ax.set_title("|Cp experiment − Cp XFOIL| at 1000 rpm   (green < 0.1, amber 0.1–0.25, red > 0.25)",fontsize=10,pad=22)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("fig1_tap_trust_map.png",dpi=200); plt.close(fig)

# ---- Fig 2: parity + Cn ----
fig,ax=plt.subplots(1,3,figsize=(12,4))
for a_,f in zip(ax[:2],("2412","0012")):
    g=d[d.foil==f]; le=g.x_c<=0.1
    a_.plot([-3,1.1],[-3,1.1],"k-",lw=.8)
    a_.fill_between([-3,1.1],[-3.25,.85],[-2.75,1.35],color="0.9",zorder=0)
    a_.scatter(g.Cp_xfoil[~le],g.Cp[~le],c="C0",s=28,label="x/c > 0.1")
    a_.scatter(g.Cp_xfoil[le],g.Cp[le],c="C1",s=28,label="x/c ≤ 0.1 (leading edge)")
    rm=np.sqrt((g.err**2).mean()); a_.set_title(f"NACA {f}   RMSE = {rm:.2f}")
    a_.set_xlabel("Cp XFOIL"); a_.set_ylabel("Cp experiment"); a_.set_aspect("equal"); a_.set_xlim(-2.6,1.1); a_.set_ylim(-2.6,1.1)
ax[0].legend(fontsize=8,loc="upper left"); ax[0].text(.98,.04,"grey band = ±0.25",transform=ax[0].transAxes,ha="right",fontsize=8,color="0.4")
a_=ax[2]
for f,c in (("2412","C0"),("0012","C3")):
    g=cn[(cn.foil==f)&(cn.rpm>=600)]
    xf=g.groupby("alpha")["Cn_xf_trunc_0.865"].mean(); a_.plot(xf.index,xf.values,"-o",color=c,lw=1.5,ms=4,label=f"{f} XFOIL")
    m=g.groupby("alpha").Cn_exp_5tap.agg(["mean","min","max"])
    a_.errorbar(m.index+0.08,m["mean"],[m["mean"]-m["min"],m["max"]-m["mean"]],fmt="s",color=c,mfc="w",capsize=3,label=f"{f} experiment")
a_.axhline(0,color="k",lw=.5); a_.set_xlabel("α (deg)"); a_.set_ylabel("Cn over taps (x/c ≤ 0.865)")
a_.set_title("Integrated normal force"); a_.legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig2_agreement.png",dpi=200); plt.close(fig)
print(np.round(M,2))