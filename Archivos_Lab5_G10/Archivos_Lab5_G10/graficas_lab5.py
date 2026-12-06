import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
d = np.load("sim.npz"); r = json.load(open("resultados.json"))
t, vinp, vinm, ina, out = d["t"], d["vinp"], d["vinm"], d["ina"], d["out"]
C1, C2, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#999999",
    "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": TXT, "lines.linewidth": 1.2,
    "savefig.dpi": 200, "savefig.bbox": "tight"})
def sel(a, b): return (t >= a) & (t <= b)

# ---------- Fig. diagrama de bloques ----------
fig, ax = plt.subplots(figsize=(10, 2.6)); ax.axis("off"); ax.set_xlim(-2, 101); ax.set_ylim(0, 26)
blocks = [(0, "Señal de los\nelectrodos\n(Vcm + VECG + Vruido)", "#eef5fd"),
          (26, "Amplificador de\ninstrumentación\n(3 AO, Gd = 1010)", "#eef5fd"),
          (52, "Filtro pasa-bajos\nSallen-Key 2.º orden\n(R = 33 kΩ, fc ≈ 32,5 Hz)", "#eef5fd"),
          (78, "ECG acondicionado\n(medición de picos R\ny FC)", "#fff4ec")]
for x, txt, fc in blocks:
    ax.add_patch(FancyBboxPatch((x, 7), 21, 12, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#555555", lw=1))
    ax.text(x + 10.5, 13, txt, ha="center", va="center", fontsize=8.6, color=TXT)
for x0, x1, lab in [(21.6, 25.6, "inp\ninm"), (47.6, 51.6, "ina"), (73.6, 77.6, "out")]:
    ax.annotate("", xy=(x1, 13), xytext=(x0, 13), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4))
    ax.text((x0 + x1) / 2, 17.2 if "\n" not in lab else 18.2, lab, ha="center", fontsize=9, color=C1, weight="bold")
ax.text(10.5, 2.5, "Etapa A", ha="center", color=TXT2, fontsize=9); ax.text(36.5, 2.5, "Etapa B", ha="center", color=TXT2, fontsize=9)
ax.text(62.5, 2.5, "Etapa C", ha="center", color=TXT2, fontsize=9)
fig.savefig("fig01_diagrama_bloques.png"); plt.close(fig)

# ---------- Fig. esquemático ----------
fig, ax = plt.subplots(figsize=(13, 6.4)); ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-1, 63); ax.set_ylim(-1, 31)
K = "#222222"
def W(*pts): ax.plot([p[0] for p in pts], [p[1] for p in pts], color=K, lw=1.3, solid_capstyle="round")
def dot(x, y): ax.add_patch(Circle((x, y), 0.22, color=K, zorder=5))
def res(x0, y0, x1, y1, lab, off=(0, 0.9)):
    L = np.hypot(x1-x0, y1-y0); ux, uy = (x1-x0)/L, (y1-y0)/L; nx, ny = -uy, ux
    a, b = 0.5*L - 1.1, 0.5*L + 1.1; pts = [(x0, y0), (x0+ux*a, y0+uy*a)]
    for i in range(1, 7):
        s = a + (b-a)*i/7; sg = 0.45*(1 if i % 2 else -1)
        pts.append((x0+ux*s+nx*sg, y0+uy*s+ny*sg))
    pts += [(x0+ux*b, y0+uy*b), (x1, y1)]; W(*pts)
    ax.text((x0+x1)/2+off[0], (y0+y1)/2+off[1], lab, ha="center", va="center", fontsize=8.2, color=K)
def cap(x0, y0, x1, y1, lab, off=(0, 1.1)):
    L = np.hypot(x1-x0, y1-y0); ux, uy = (x1-x0)/L, (y1-y0)/L; nx, ny = -uy, ux
    m = 0.5*L; g = 0.25
    W((x0, y0), (x0+ux*(m-g), y0+uy*(m-g))); W((x0+ux*(m+g), y0+uy*(m+g)), (x1, y1))
    for s in (m-g, m+g):
        cx, cy = x0+ux*s, y0+uy*s; W((cx-nx*0.8, cy-ny*0.8), (cx+nx*0.8, cy+ny*0.8))
    ax.text((x0+x1)/2+off[0], (y0+y1)/2+off[1], lab, ha="center", va="center", fontsize=8.2, color=K)
def gnd(x, y):
    W((x, y), (x, y-0.6));
    for i, w in enumerate((0.7, 0.45, 0.2)): W((x-w, y-0.6-0.25*i), (x+w, y-0.6-0.25*i))
def vsrc(x, y0, y1, lab):
    yc = (y0+y1)/2; W((x, y0), (x, yc-1)); W((x, yc+1), (x, y1)); ax.add_patch(Circle((x, yc), 1, fill=False, ec=K, lw=1.3))
    ax.text(x, yc+0.35, "+", ha="center", va="center", fontsize=8); ax.text(x, yc-0.45, "−", ha="center", va="center", fontsize=8)
    ax.text(x-1.4, yc, lab, ha="right", va="center", fontsize=8)
def opamp(x, y, name, plus_top=True):  # x = left edge, y = center ; returns (in_top,in_bot,out)
    ax.add_patch(Polygon([(x, y+2), (x, y-2), (x+3.6, y)], closed=True, fill=False, ec=K, lw=1.3))
    ax.text(x+0.45, y+1.05, "+" if plus_top else "−", fontsize=9, va="center")
    ax.text(x+0.45, y-1.05, "−" if plus_top else "+", fontsize=9, va="center")
    ax.text(x+1.3, y+2.1, name, fontsize=7.5, color=TXT2)
    return (x, y+1.05), (x, y-1.05), (x+3.6, y)
def lab(x, y, s, ha="center", va="bottom"): ax.text(x, y, s, ha=ha, va=va, fontsize=8.5, color=C1, weight="bold")
# fuentes
vsrc(2, 4, 10, "Vcm\nSINE(0 1 60)"); vsrc(2, 12, 18, "VECG\nPWL file=\nECG_G10.txt"); vsrc(2, 20, 26, "Vruido\nSINE(0 0.1m 1k)")
gnd(2, 4); W((2, 10), (2, 12)); W((2, 18), (2, 20))
# U1 (superior), U2 (inferior)
u1p, u1m, u1o = opamp(12, 25, "U1", plus_top=True)
u2p, u2m, u2o = opamp(12, 5, "U2", plus_top=False)  # top input is − ; bottom is +
W((2, 26), (2, 27.5), (10, 27.5), (10, u1p[1]), u1p); lab(6, 27.6, "inp")
dot(2, 11); W((2, 11), (8, 11), (8, 2.5), (10, 2.5), (10, u2m[1]), u2m); lab(5, 11.1, "inm")
# realimentación etapa de entrada
nA = (10, 20.5); nB = (10, 9.5)
W(u1m, (10, u1m[1]), nA); W(u2p, (10, u2p[1]), nB)
res(nA[0], nA[1], nB[0], nB[1], "Rg\n200 Ω", off=(-1.7, 0))
dot(*nA); dot(*nB)
W(nA, (12, nA[1])); res(12, nA[1], 17.5, nA[1], "R1a 10 kΩ", off=(0, -0.95)); W((17.5, nA[1]), (17.5, 25)); dot(17.5, 25)
W(nB, (12, nB[1])); res(12, nB[1], 17.5, nB[1], "R1b 10 kΩ", off=(0, 0.95)); W((17.5, nB[1]), (17.5, 5)); dot(17.5, 5)
W(u1o, (19, 25)); W(u2o, (19, 5))
# etapa diferencial U3
u3a, u3b, u3o = opamp(30, 15, "U3", plus_top=True)
res(19, 25, 25, 25, "R2a 10 kΩ"); W((25, 25), (27, 25), (27, u3a[1]), u3a); dot(27, u3a[1])
res(27, u3a[1], 27, 9.0, "R3a\n100 kΩ", off=(-2.2, 1.5)); gnd(27, 9.0)
res(19, 5, 25, 5, "R2b 10 kΩ", off=(0, -0.95)); W((25, 5), (28.5, 5), (28.5, u3b[1]), u3b); dot(28.5, 5)
res(28.5, 5, 35, 5, "R3b 100 kΩ", off=(0, -0.95)); W((35, 5), (35, 15)); W(u3o, (36.5, 15)); dot(35, 15)
lab(36.6, 15.2, "ina")
# filtro Sallen-Key
res(36.5, 15, 42.5, 15, "R1 33 kΩ", off=(0, -0.95)); dot(42.5, 15)
res(42.5, 15, 48.5, 15, "R2 33 kΩ", off=(0, -0.95)); dot(48.5, 15)
cap(48.5, 15, 48.5, 9, "C2\n100 nF", off=(-2.6, 0)); gnd(48.5, 9)
u4p, u4m, u4o = opamp(50.5, 14, "U4", plus_top=True)
W((48.5, 15), (50.5, 15)); W((50.5, u4m[1]), (49.8, u4m[1]), (49.8, 10.5), (55.5, 10.5), (55.5, 14)); dot(55.5, 14)
W(u4o, (58, 14)); lab(58.3, 14.15, "out", ha="left", va="center")
W((42.5, 15), (42.5, 21)); cap(42.5, 21, 55.5, 21, "C1 220 nF"); W((55.5, 21), (55.5, 14))
ax.text(31, -0.8, "Todos los AO: UniversalOpAmp2 (Avol = 1Meg, GBW = 10Meg), alimentados con ±12 V (Vcc, Vee).   "
        "Directivas: .tran 0 6 0 20u   .options plotwinsize=0", ha="center", fontsize=8.3, color=TXT2)
fig.savefig("fig02_esquematico.png"); plt.close(fig)

# ---------- Etapa A ----------
m = sel(1, 3)
fig, axs = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
axs[0].plot(t[m], vinp[m], color=C1); axs[0].set_ylabel("V(inp) (V)"); axs[0].set_title("a) Un electrodo respecto de tierra: V(inp)")
axs[1].plot(t[m], (vinp-vinm)[m]*1e3, color=C1, lw=0.7); axs[1].set_ylabel("V(inp) − V(inm) (mV)")
axs[1].set_title("b) Señal diferencial: V(inp) − V(inm)"); axs[1].set_xlabel("Tiempo (s)")
fig.tight_layout(); fig.savefig("fig03_etapaA.png"); plt.close(fig)

# ---------- Etapa B: ina ----------
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
axs[0].plot(t[m], ina[m], color=C1, lw=0.7); axs[0].set_xlabel("Tiempo (s)"); axs[0].set_ylabel("V(ina) (V)")
axs[0].set_title("a) V(ina) entre 1 y 3 s")
z = sel(1.10, 1.17); axs[1].plot(t[z]*1e3, ina[z], color=C1, lw=0.9); axs[1].set_xlabel("Tiempo (ms)")
axs[1].set_title("b) Detalle del QRS (ruido de 1 kHz)")
axs[1].text(0.98, 0.97, f"Vmax_ina = {r['Vmax_ina']:.3f} V", transform=axs[1].transAxes, ha="right", va="top", fontsize=8.5, color=TXT)
fig.tight_layout(); fig.savefig("fig04_etapaB_ina.png"); plt.close(fig)

fr = d["fr"]
def spec(ax, y, color, label):
    k = (fr >= 1) & (fr <= 5000); ax.plot(fr[k], y[k], color=color, lw=0.8, label=label)
fig, ax = plt.subplots(figsize=(9, 3.8)); spec(ax, d["ina_spec"], C1, "V(ina)")
ax.set_xscale("log"); ax.set_ylim(-180, 10); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Magnitud (dB re 1 V)")
ax.set_title("Espectro de V(ina), intervalo 1–6 s")
ax.annotate(f"1 kHz: {r['ina_1k_dB']:.1f} dB", xy=(1000, r["ina_1k_dB"]), xytext=(250, -5), fontsize=9,
            arrowprops=dict(arrowstyle="-|>", color=TXT2), color=TXT)
ax.annotate("60 Hz: sin pico (cancelado)", xy=(60, d["ina_spec"][np.argmin(abs(fr-60))]), xytext=(2.2, -138), fontsize=8.5, color=TXT2,
            arrowprops=dict(arrowstyle="-", color=TXT2))
fig.tight_layout(); fig.savefig("fig05_espectro_ina.png"); plt.close(fig)

# ---------- Etapa C ----------
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
axs[0].plot(t[m], ina[m], color=C1, lw=0.6, label="V(ina)"); axs[0].plot(t[m], out[m], color=C2, lw=1.4, label="V(out)")
axs[0].set_xlabel("Tiempo (s)"); axs[0].set_ylabel("Voltaje (V)"); axs[0].set_title("a) V(ina) y V(out) entre 1 y 3 s"); axs[0].legend(frameon=False, loc="upper right", ncol=2)
z = sel(1.09, 1.20); axs[1].plot(t[z]*1e3, ina[z], color=C1, lw=0.8); axs[1].plot(t[z]*1e3, out[z], color=C2, lw=1.6)
axs[1].set_xlabel("Tiempo (ms)"); axs[1].set_title("b) Detalle del QRS")
axs[1].text(0.98, 0.97, f"Vmax_out = {r['Vmax_out']:.3f} V", transform=axs[1].transAxes, ha="right", va="top", fontsize=8.5, color=TXT)
fig.tight_layout(); fig.savefig("fig06_etapaC_ina_out.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.8)); spec(ax, d["ina_spec"], C1, "V(ina)"); spec(ax, d["out_spec"], C2, "V(out)")
ax.set_xscale("log"); ax.set_ylim(-200, 10); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Magnitud (dB re 1 V)")
ax.set_title("Espectros de V(ina) y V(out), intervalo 1–6 s"); ax.legend(frameon=False, loc="lower left")
ax.annotate(f"{r['ina_1k_dB']:.1f} dB", xy=(1000, r["ina_1k_dB"]), xytext=(1500, -10), fontsize=9, color=TXT, arrowprops=dict(arrowstyle="-", color=TXT2))
ax.annotate(f"{r['out_1k_dB']:.1f} dB", xy=(1000, r["out_1k_dB"]), xytext=(1500, -60), fontsize=9, color=TXT, arrowprops=dict(arrowstyle="-", color=TXT2))
ax.annotate("", xy=(800, r["out_1k_dB"]), xytext=(800, r["ina_1k_dB"]), arrowprops=dict(arrowstyle="<->", color=TXT))
ax.text(760, (r["ina_1k_dB"]+r["out_1k_dB"])/2, f"{r['aten_dB']:.1f} dB", ha="right", va="center", fontsize=9, color=TXT)
fig.tight_layout(); fig.savefig("fig07_espectros_ina_out.png"); plt.close(fig)

tR = d["tR"]; z = sel(1, 3.8)
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.plot(t[z], out[z], color=C2, lw=1.2)
for k, tr in enumerate(tR):
    v = np.interp(tr, t, out); ax.plot(tr, v, "o", ms=6, mfc="white", mec=TXT, mew=1.2)
    ax.text(tr, v+0.06, f"R{k+1}\n{tr:.4f} s", ha="center", fontsize=8, color=TXT)
ax.set_ylim(-0.4, 1.25); ax.set_xlabel("Tiempo (s)"); ax.set_ylabel("V(out) (V)"); ax.set_title("Instantes de los cinco picos R consecutivos en V(out)")
fig.tight_layout(); fig.savefig("fig08_picos_R.png"); plt.close(fig)

fsk, Hsk = d["fsk"], d["Hsk"]; HdB = 20*np.log10(abs(Hsk))
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.semilogx(fsk, HdB, color=C1, lw=1.6)
for fx, s in [(r["f3dB"], f"−3 dB: {r['f3dB']:.1f} Hz"), (150, f"150 Hz: {r['Hsk_150_dB']:.1f} dB"),
              (r["f40dB"], f"−40 dB: {r['f40dB']:.0f} Hz"), (1000, f"1 kHz: {r['Hsk_1k_dB']:.1f} dB")]:
    y = np.interp(np.log10(fx), np.log10(fsk), HdB); ax.plot(fx, y, "o", ms=5, mfc="white", mec=TXT)
    ax.text(fx*1.08, y+3, s, fontsize=8.5, color=TXT)
ax.set_ylim(-85, 8); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Ganancia (dB)")
ax.set_title("Respuesta en frecuencia del filtro Sallen-Key del grupo G10 (R = 33 kΩ)")
fig.tight_layout(); fig.savefig("fig09_respuesta_filtro.png"); plt.close(fig)
print("ok")
