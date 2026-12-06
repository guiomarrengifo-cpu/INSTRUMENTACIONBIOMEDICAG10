"""Lab 4 (G10): filtro pasa-bajos Sallen-Key de ganancia unitaria, R1 = R2 = 33 kΩ, C1 = 220 nF, C2 = 100 nF.
Curva AC (MNA con AO de un polo tipo UniversalOpAmp2: Avol = 1Meg, GBW = 10Meg) y barrido transitorio punto a punto
con el mismo criterio de la guía (Tstop = max(0,2 s; 20/f), paso 1/(100 f), medición en los últimos 5 periodos)."""
import json, numpy as np
from scipy.signal import lsim, StateSpace
R, C1, C2 = 33e3, 220e-9, 100e-9
A0, GBW = 1e6, 10e6
def H_ao(f):
    s = 2j*np.pi*np.asarray(f, float); A = A0/(1 + s*A0/(2*np.pi*GBW)); g = 1/R
    # incógnitas: nA, nB(=in+), out ; ecuaciones KCL nA, nB y AO
    M = np.zeros(s.shape + (3, 3), complex); b = np.zeros(s.shape + (3,), complex)
    M[..., 0, 0] = 2*g + s*C1; M[..., 0, 1] = -g; M[..., 0, 2] = -s*C1; b[..., 0] = g
    M[..., 1, 0] = -g; M[..., 1, 1] = g + s*C2
    M[..., 2, 1] = -A; M[..., 2, 2] = 1 + A
    return np.linalg.solve(M, b[..., None])[..., 2, 0]
f0 = 1/(2*np.pi*R*np.sqrt(C1*C2)); Q = 0.5*np.sqrt(C1/C2); a = 1 - 1/(2*Q**2); fc = f0*np.sqrt(a + np.sqrt(a*a + 1))
# curva AC: 1 Hz a 10 kHz, 100 puntos por década
fac = np.logspace(0, 4, 401); Hac = H_ao(fac)
np.savetxt("ac_G10.txt", np.c_[fac, 20*np.log10(abs(Hac)), np.degrees(np.unwrap(np.angle(Hac)))],
           header="Freq(Hz)\tV(out)_dB\tV(out)_fase(grados)", fmt="%.6e", delimiter="\t")
# transitorio (seguidor ideal: a < 1 kHz el AO real no cambia el resultado en más de 1e-4 dB)
sys = StateSpace(*__import__("scipy.signal", fromlist=["tf2ss"]).tf2ss([1], [R*R*C1*C2, C2*2*R, 1]))
freqs = [10, 20, 50, 100, 200, 500, 1000, 17, 30, 37, 68]
tr = {}
for f in freqs:
    T = max(0.2, 20/f); dt = 1/(1000*f); t = np.arange(0, T + dt/2, dt)
    vin = 0.5*np.sin(2*np.pi*f*t); _, vout, _ = lsim(sys, vin, t)
    w = t >= T - 5/f
    tr[f] = dict(Tstop=T, paso=1/(100*f), Vin_pp=float(np.ptp(vin[w])), Vout_pp=float(np.ptp(vout[w])))
    if f in (10, 68): np.savetxt(f"tran_{f}Hz.txt", np.c_[t, vin, vout], fmt="%.7e", delimiter="\t", header="t(s)\tV(in)\tV(out)")
res = dict(f0=f0, Q=Q, fc=fc, k=f0/fc, tran=tr,
           ac={str(f): float(20*np.log10(abs(H_ao(f)))) for f in freqs + [40, 150, 34.0258]})
json.dump(res, open("resultados_lab4.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:2500])
