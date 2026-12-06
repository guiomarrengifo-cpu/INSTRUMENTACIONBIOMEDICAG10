import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
r = json.load(open("resultados_lab4.json"))
C1c, C2c, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlecolor": TXT, "savefig.dpi": 200, "savefig.bbox": "tight"})
# datos medidos por el grupo en LTspice (Tabla 3)
meas = [(10, .9996, 1.0038), (17, .9997, .9873), (20, .9999, .9645), (30, .9999, .7978), (37, .9995, .6395),
        (50, .9998, .4026), (68, .9999, .2273), (100, .9999, .1061), (200, .9998, .0264), (500, .9999, .0042), (1000, .9998, .0011)]
ac = np.loadtxt("ac_G10.txt"); fac, Gac = ac[:, 0], ac[:, 1]
fc = r["fc"]

# --- Fig 1: diagrama de bloques
fig, ax = plt.subplots(figsize=(10, 2.4)); ax.axis("off"); ax.set_xlim(-2, 102); ax.set_ylim(0, 24)
for x, txt, fcol in [(0, "Fuente V1\nsenoidal 1 Vpp (tran)\no amplitud AC 1 V (ac)", "#eef5fd"),
                     (34, "Filtro activo pasa-bajos\nSallen-Key, ganancia unitaria\nR1 = R2 = 33 kΩ\nC1 = 220 nF, C2 = 100 nF", "#eef5fd"),
                     (74, "Medición\nVin,pp y Vout,pp → G, GdB\ncurva AC → fc", "#fff4ec")]:
    w = {0: 24, 34: 30, 74: 26}[x]
    ax.add_patch(FancyBboxPatch((x, 6), w, 12, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fcol, ec="#555555", lw=1))
    ax.text(x + w/2, 12, txt, ha="center", va="center", fontsize=8.4, color=TXT)
for x0, x1, lab in [(24.8, 33.2, "in"), (64.8, 73.2, "out")]:
    ax.annotate("", xy=(x1, 12), xytext=(x0, 12), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4))
    ax.text((x0+x1)/2, 13.3, lab, ha="center", fontsize=9.5, color=C1c, weight="bold")
fig.savefig("fig01_diagrama_bloques.png"); plt.close(fig)

# --- Fig 2: esquemático
fig, ax = plt.subplots(figsize=(9, 5)); ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-6, 36); ax.set_ylim(-3, 20)
K = "#222222"
def W(*p): ax.plot([q[0] for q in p], [q[1] for q in p], color=K, lw=1.3, solid_capstyle="round")
def dot(x, y): ax.add_patch(Circle((x, y), 0.22, color=K, zorder=5))
def res(x0, y0, x1, y1, lab, off=(0, 1.0)):
    L = np.hypot(x1-x0, y1-y0); ux, uy = (x1-x0)/L, (y1-y0)/L; nx, ny = -uy, ux; a, b = .5*L-1.1, .5*L+1.1
    pts = [(x0, y0), (x0+ux*a, y0+uy*a)]
    for i in range(1, 7):
        s = a+(b-a)*i/7; sg = .45*(1 if i % 2 else -1); pts.append((x0+ux*s+nx*sg, y0+uy*s+ny*sg))
    pts += [(x0+ux*b, y0+uy*b), (x1, y1)]; W(*pts); ax.text((x0+x1)/2+off[0], (y0+y1)/2+off[1], lab, ha="center", va="center", fontsize=8.8)
def cap(x0, y0, x1, y1, lab, off=(0, 1.2)):
    L = np.hypot(x1-x0, y1-y0); ux, uy = (x1-x0)/L, (y1-y0)/L; nx, ny = -uy, ux; m, g = .5*L, .25
    W((x0, y0), (x0+ux*(m-g), y0+uy*(m-g))); W((x0+ux*(m+g), y0+uy*(m+g)), (x1, y1))
    for s in (m-g, m+g):
        cx, cy = x0+ux*s, y0+uy*s; W((cx-nx*.8, cy-ny*.8), (cx+nx*.8, cy+ny*.8))
    ax.text((x0+x1)/2+off[0], (y0+y1)/2+off[1], lab, ha="center", va="center", fontsize=8.8)
def gnd(x, y):
    W((x, y), (x, y-.6))
    for i, w in enumerate((.7, .45, .2)): W((x-w, y-.6-.25*i), (x+w, y-.6-.25*i))
def lab(x, y, s, ha="center"): ax.text(x, y, s, ha=ha, va="bottom", fontsize=9.5, color=C1c, weight="bold")
W((0, 1), (0, 4)); ax.add_patch(Circle((0, 5), 1, fill=False, ec=K, lw=1.3)); ax.text(0, 5.35, "+", ha="center", va="center", fontsize=8)
ax.text(0, 4.55, "~", ha="center", va="center", fontsize=9); W((0, 6), (0, 8)); gnd(0, 1)
ax.text(-1.4, 5, "V1\nSINE(0 0.5 f)\nAC 1", ha="right", va="center", fontsize=8.3)
W((0, 8), (3, 8)); dot(3, 8); lab(3, 8.3, "in")
res(3, 8, 10, 8, "R1  33 kΩ", off=(0, -1.0)); dot(10, 8); res(10, 8, 17, 8, "R2  33 kΩ", off=(0, -1.0)); dot(17, 8)
cap(17, 8, 17, 2, "C2\n100 nF", off=(-2.2, 0)); gnd(17, 2)
ax.add_patch(Polygon([(19, 10), (19, 4), (24.4, 7)], closed=True, fill=False, ec=K, lw=1.3))
ax.text(19.5, 8.5, "+", fontsize=10, va="center"); ax.text(19.5, 5.5, "−", fontsize=10, va="center")
ax.text(20.3, 10.3, "U1 UniversalOpAmp2", fontsize=7.8, color=TXT2); ax.text(21.5, 3.0, "±12 V", fontsize=7.8, color=TXT2)
W((17, 8), (17.5, 8), (17.5, 8.5), (19, 8.5)); W((19, 5.5), (18.2, 5.5), (18.2, 1.2), (26.5, 1.2), (26.5, 7)); dot(26.5, 7)
W((24.4, 7), (30, 7)); lab(30.3, 6.6, "out", ha="left")
W((10, 8), (10, 14)); cap(10, 14, 26.5, 14, "C1  220 nF"); W((26.5, 14), (26.5, 7))
ax.text(15, -2.6, ".tran {max(0.2,20/f)} 0 0 {1/(100*f)}    .ac dec 100 1 10k    .options plotwinsize=0",
        ha="center", fontsize=8.3, color=TXT2)
fig.savefig("fig02_esquematico.png"); plt.close(fig)

# --- Fig 3: transitorio a 10 Hz y 2fc
fig, axs = plt.subplots(2, 1, figsize=(9, 5.6))
for ax, f, ttl in [(axs[0], 10, "a) f = 10 Hz (Tstop = 2 s)"), (axs[1], 68, "b) f = 68 Hz ≈ 2·fc (Tstop = 0,294 s)")]:
    d = np.loadtxt(f"tran_{f}Hz.txt"); t, vi, vo = d[:, 0], d[:, 1], d[:, 2]; T = t[-1]
    m = t >= T - 8/f
    ax.plot(t[m], vi[m], color=C1c, lw=1.3, label="V(in)"); ax.plot(t[m], vo[m], color=C2c, lw=1.6, label="V(out)")
    ax.axvspan(T - 5/f, T, color="#999999", alpha=0.12, lw=0); ax.text(T - 2.5/f, 0.58, "intervalo de medición (5 periodos)", ha="center", fontsize=8, color=TXT2)
    ax.set_ylim(-0.6, 0.68); ax.set_ylabel("Voltaje (V)"); ax.set_title(ttl)
axs[1].set_xlabel("Tiempo (s)")
fig.tight_layout(rect=(0, 0, 1, 0.95)); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, frameon=False)
fig.savefig("fig03_transitorio_10Hz_2fc.png"); plt.close(fig)

# --- Fig 4: Bode AC + puntos
fm = np.array([m[0] for m in meas]); Gm = 20*np.log10(np.array([1.0042,.9876,.9645,.7978,.6398,.4027,.2273,.1061,.02650,.004231,.001057]))
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.semilogx(fac, Gac, color=C1c, lw=1.8, label="Curva del análisis AC")
ax.plot(fm, Gm, "o", ms=7, mfc=C2c, mec="white", mew=1.4, label="Puntos medidos (análisis transitorio)")
ax.axhline(-3, color=TXT2, lw=0.9, ls="--"); ax.text(1.1, -6.5, "−3 dB", fontsize=8.5, color=TXT2)
ax.annotate(f"fc ≈ {fc:.1f} Hz".replace(".", ","), xy=(fc, -3), xytext=(80, 2.5), fontsize=9, arrowprops=dict(arrowstyle="-|>", color=TXT2))
ax.plot([200, 2000], [-31.54, -71.54], color=TXT2, lw=0.9, ls=":"); ax.text(2100, -72, "−40 dB/déc", fontsize=8.5, color=TXT2, va="center")
ax.set_xlim(1, 1e4); ax.set_ylim(-80, 8); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Ganancia (dB)")
ax.set_title("Respuesta en frecuencia del filtro Sallen-Key (G10, R = 33 kΩ)"); ax.legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig("fig04_bode_ac_puntos.png"); plt.close(fig)

# --- Fig 5: detalle de la interpolación
fa, fb = 30, 37; Ga, Gb = 20*np.log10(.7978), 20*np.log10(.6398)
fcm = 10**(np.log10(fa) + (-3 - Ga)/(Gb - Ga)*(np.log10(fb) - np.log10(fa)))
fig, ax = plt.subplots(figsize=(7.5, 3.6)); k = (fac > 20) & (fac < 55)
ax.semilogx(fac[k], Gac[k], color=C1c, lw=1.8, label="Curva AC")
ax.plot([fa, fb], [Ga, Gb], color=C2c, lw=1.2, ls="--", label="Interpolación logarítmica")
ax.plot([fa, fb], [Ga, Gb], "o", ms=7, mfc=C2c, mec="white", mew=1.4)
ax.axhline(-3, color=TXT2, lw=0.9, ls=":"); ax.plot(fcm, -3, "D", ms=7, mfc="white", mec=TXT)
ax.annotate(f"fc,med = {fcm:.2f} Hz".replace(".", ","), xy=(fcm, -3), xytext=(40, -1.4), fontsize=9, arrowprops=dict(arrowstyle="-|>", color=TXT2))
for f_, g_ in [(fa, Ga), (fb, Gb)]: ax.text(f_, g_ - 0.55, f"{f_} Hz\n{g_:.2f} dB".replace(".", ",").replace("-", "−"), ha="center", va="top", fontsize=8)
ax.set_xticks([20, 25, 30, 35, 40, 50]); ax.set_xticklabels(["20", "25", "30", "35", "40", "50"])
ax.set_ylim(-8, 0.5); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Ganancia (dB)"); ax.set_title("Determinación de la frecuencia de corte medida")
ax.legend(frameon=False, loc="lower left"); fig.tight_layout(); fig.savefig("fig05_interpolacion_fc.png"); plt.close(fig)

# --- Fig 6: bandas de bioseñales
fig, ax = plt.subplots(figsize=(9, 4))
for (a, b, y, s, col) in [(0.5, 40, 19, "ECG monitor (0,5–40 Hz)", "#d9e9fb"), (0.05, 150, 12.5, "ECG diagnóstico (0,05–150 Hz)", "#e3e3e3"),
                          (10, 500, 6, "EMG de superficie (10–500 Hz)", "#fde3d4")]:
    ax.fill_between([max(a, 1), b], y - 2.4, y + 2.4, color=col, lw=0); ax.text(max(a, 1)*1.15, y, s, ha="left", va="center", fontsize=8.3)
ax.semilogx(fac, Gac, color=C1c, lw=1.8)
for f_ in (40, 150, 500):
    g_ = r["ac"][str(f_)]; ax.plot(f_, g_, "o", ms=6, mfc="white", mec=TXT); ax.text(f_*1.12, g_ + 1.5, f"{f_} Hz: {g_:.1f} dB".replace(".", ",").replace("-", "−"), fontsize=8.5)
ax.set_yticks(range(-80, 1, 20)); ax.set_xlim(1, 1e4); ax.set_ylim(-80, 23); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Ganancia (dB)")
ax.set_title("Ganancia del filtro frente a las bandas de las bioseñales"); fig.tight_layout(); fig.savefig("fig06_bandas_bioseñales.png"); plt.close(fig)

# --- Fig 7: efecto de Q
fn = np.logspace(-1.3, 1.3, 600)
fig, ax = plt.subplots(figsize=(8, 3.8))
for Qx, s, col, ls in [(0.337, "Q = 0,34 (C1 y C2 invertidos)", "#888888", "--"), (0.7071, "Q = 0,707 (Butterworth)", C2c, "-"), (0.7416, "Q = 0,742 (circuito del grupo)", C1c, "-")]:
    Hn = 1/(1 - fn**2 + 1j*fn/Qx); ax.semilogx(fn, 20*np.log10(abs(Hn)), color=col, ls=ls, lw=1.7, label=s)
ax.axhline(-3, color=TXT2, lw=.8, ls=":"); ax.set_ylim(-40, 4); ax.set_xlabel("Frecuencia normalizada f / f₀"); ax.set_ylabel("Ganancia (dB)")
ax.set_title("Forma de la curva según el factor de calidad"); ax.legend(frameon=False, loc="lower left"); fig.tight_layout(); fig.savefig("fig07_efecto_Q.png"); plt.close(fig)
print("fcm", fcm)
