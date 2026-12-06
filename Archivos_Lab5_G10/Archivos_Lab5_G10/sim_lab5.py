"""Simulación equivalente de la cadena de acondicionamiento de ECG (Lab 5, G10).
Análisis nodal (MNA) en frecuencia con amplificadores operacionales de un polo
(modelo tipo UniversalOpAmp2: Avol=1Meg, GBW=10Meg) + reconstrucción temporal por FFT.
Uso: python sim_lab5.py ECG_G10.txt
"""
import sys, json
import numpy as np

ecg_file = sys.argv[1] if len(sys.argv) > 1 else "ECG_G10.txt"
# ---------------- parámetros ----------------
Rg, R1, R2, R3 = 200.0, 10e3, 10e3, 100e3          # amplificador de instrumentación
Rf, C1, C2 = 33e3, 220e-9, 100e-9                   # Sallen-Key del grupo G10
A0, GBW = 1e6, 10e6                                 # UniversalOpAmp2 (por defecto)
dt, Tsim, Tpad = 20e-6, 6.0, 2.0                    # .tran 0 6 0 20u ; relleno para convolución lineal

# ---------------- fuentes ----------------
N = int(round((Tsim + Tpad) / dt))
t = np.arange(N) * dt
d = np.loadtxt(ecg_file)
vecg = np.interp(t, d[:, 0], d[:, 1])               # PWL (mantiene el último valor)
vcm = 1.0 * np.sin(2 * np.pi * 60 * t)              # SINE(0 1 60)
vruido = 1e-4 * np.sin(2 * np.pi * 1000 * t)        # SINE(0 0.1m 1k)
for v in (vecg, vcm, vruido):
    v[t > Tsim] = 0.0                               # relleno nulo (solo para evitar aliasing circular)
vinm = vcm
vinp = vcm + vecg + vruido

# ---------------- MNA en frecuencia ----------------
f = np.fft.rfftfreq(N, dt)
s = 2j * np.pi * f
A = A0 / (1 + s * A0 / (2 * np.pi * GBW))           # polo dominante en GBW/A0
F = len(f)
# incógnitas: 0 n1,1 n2,2 o1,3 o2,4 p3,5 m3,6 ina,7 nA,8 nB,9 out ; entradas: inp, inm
M = np.zeros((F, 10, 10), complex); B = np.zeros((F, 10, 2), complex)
g1, gg, g2, g3, gf = 1/R1, 1/Rg, 1/R2, 1/R3, 1/Rf
M[:, 0, 0] = g1 + gg; M[:, 0, 2] = -g1; M[:, 0, 1] = -gg
M[:, 1, 1] = g1 + gg; M[:, 1, 3] = -g1; M[:, 1, 0] = -gg
M[:, 2, 2] = 1; M[:, 2, 0] = A; B[:, 2, 0] = A                    # o1 = A(inp-n1)
M[:, 3, 3] = 1; M[:, 3, 1] = A; B[:, 3, 1] = A                    # o2 = A(inm-n2)
M[:, 4, 4] = g2 + g3; M[:, 4, 2] = -g2                            # R3a a tierra
M[:, 5, 5] = g2 + g3; M[:, 5, 3] = -g2; M[:, 5, 6] = -g3          # R3b realimenta
M[:, 6, 6] = 1; M[:, 6, 4] = -A; M[:, 6, 5] = A                   # ina = A(p3-m3)
M[:, 7, 7] = 2*gf + s*C1; M[:, 7, 6] = -gf; M[:, 7, 8] = -gf; M[:, 7, 9] = -s*C1
M[:, 8, 8] = gf + s*C2; M[:, 8, 7] = -gf
M[:, 9, 9] = 1 + A; M[:, 9, 8] = -A                               # seguidor
H = np.linalg.solve(M, B)                                          # (F,10,2)
Hina_p, Hina_m = H[:, 6, 0], H[:, 6, 1]
Hout_p, Hout_m = H[:, 9, 0], H[:, 9, 1]

Xp, Xm = np.fft.rfft(vinp), np.fft.rfft(vinm)
ina = np.fft.irfft(Hina_p * Xp + Hina_m * Xm, N)
out = np.fft.irfft(Hout_p * Xp + Hout_m * Xm, N)

keep = t <= Tsim + 1e-12
t, vinp, vinm, ina, out, vecg = t[keep], vinp[keep], vinm[keep], ina[keep], out[keep], vecg[keep]
np.savetxt("sim_lab5_G10_datos.txt", np.c_[t, vinp, vinm, ina, out],
           header="t(s)\tV(inp)\tV(inm)\tV(ina)\tV(out)", fmt="%.7e", delimiter="\t")

# ---------------- mediciones (desde t = 1 s) ----------------
w = (t >= 1.0) & (t < 6.0)
vd = vinp - vinm
def fft_db(x):
    xs = x[w]; n = len(xs)
    X = np.fft.rfft(xs); fr = np.fft.rfftfreq(n, dt)
    amp = 2 * np.abs(X) / n
    k = np.argmin(abs(fr - 1000))
    return 20*np.log10(amp[k]), fr, 20*np.log10(np.maximum(amp, 1e-15))

# picos R en out
from scipy.signal import find_peaks
idx, _ = find_peaks(np.where(w, out, -9), height=0.3, distance=int(0.3/dt))
def refine(i, y):
    a, b, c = y[i-1], y[i], y[i+1]; p = 0.5*(a - c)/(a - 2*b + c)
    return t[i] + p*dt
tR = np.array([refine(i, out) for i in idx])[:5]
rr = np.diff(tR)
# picos R en la diferencial (por latido)
idd, _ = find_peaks(np.where(w, vd, -9), height=0.8e-3, distance=int(0.3/dt))

def H_at(Hp, Hm, fq):
    k = np.argmin(abs(f - fq)); return Hp[k], Hm[k]
hp, hm = H_at(Hina_p, Hina_m, 60); Gd60 = abs(hp - hm)/2*2  # placeholder
Gd = abs((Hina_p - Hina_m)/2)                     # ganancia diferencial (entrada antisimétrica)
Gcm = abs((Hina_p + Hina_m))                       # ganancia de modo común (misma señal en ambas)
k60 = np.argmin(abs(f-60)); k1k = np.argmin(abs(f-1000)); k10 = np.argmin(abs(f-10))
Hf = (Hout_p - Hout_m) / (Hina_p - Hina_m)         # filtro solo
fc = 1/(2*np.pi*Rf*np.sqrt(C1*C2)); Q = np.sqrt(C1*C2)*Rf/(C2*2*Rf)
fsk = np.logspace(0, 4, 2000); ss = 2j*np.pi*fsk
Hsk = 1/(1 + ss*C2*2*Rf + ss**2*Rf**2*C1*C2)
f3 = fsk[np.argmin(abs(20*np.log10(abs(Hsk)) + 3.0103))]
f40 = fsk[np.argmin(abs(20*np.log10(abs(Hsk)) + 40))]

ina_db, fr, ina_spec = fft_db(ina)
out_db, _, out_spec = fft_db(out)
inp_spec = fft_db(vinp)[2]
res = dict(
    Vpp_inp=float(vinp[w].max() - vinp[w].min()),
    pico_R_dif_mV=[float(vd[i]*1e3) for i in idd],
    pico_R_dif_max_mV=float(vd[w].max()*1e3),
    ecg_puro_max_mV=float(vecg[w].max()*1e3),
    Vmax_ina=float(ina[w].max()), Vmin_ina=float(ina[w].min()),
    ina_1k_dB=float(ina_db), out_1k_dB=float(out_db), aten_dB=float(ina_db - out_db),
    Vmax_out=float(out[w].max()),
    tR=tR.tolist(), RR=rr.tolist(), RRmean=float(rr.mean()), FC=float(60/rr.mean()),
    Gd_60=float(2*Gd[k60]/2*1), Gd_10=float(abs(Hina_p[k10]-Hina_m[k10])),
    Gd_1k=float(abs(Hina_p[k1k]-Hina_m[k1k])), Gcm_60=float(Gcm[k60]),
    CMRR_60_dB=float(20*np.log10(abs(Hina_p[k60]-Hina_m[k60])/2*2/ Gcm[k60])) if Gcm[k60] > 0 else None,
    ina_60Hz_dB=float(ina_spec[np.argmin(abs(fr-60))]), inp_60Hz_dB=float(inp_spec[np.argmin(abs(fr-60))]),
    fc_teo=float(fc), Q=float(Q), f3dB=float(f3), f40dB=float(f40),
    Hsk_1k_dB=float(20*np.log10(abs(1/(1 + 2j*np.pi*1000*C2*2*Rf + (2j*np.pi*1000)**2*Rf**2*C1*C2)))),
    Hf_1k_dB_sim=float(20*np.log10(abs(Hf[k1k]))), Hsk_150_dB=float(20*np.log10(abs(Hsk[np.argmin(abs(fsk-150))]))),
    ratio=float(out[w].max()/(1010*1e-3)),
)
json.dump(res, open("resultados.json", "w"), indent=1)
print(json.dumps(res, indent=1))
np.savez("sim.npz", t=t, vinp=vinp, vinm=vinm, ina=ina, out=out, vecg=vecg, fr=fr,
         ina_spec=ina_spec, out_spec=out_spec, inp_spec=inp_spec, fsk=fsk, Hsk=Hsk, tR=tR)
